// Text-only Muse Glimmer 1.5. Keep the published QAD codes throughout.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <mlx/mlx.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using namespace mlx::core;
using Weights = std::unordered_map<std::string, array>;
constexpr int hidden = 6656, vocab = 202048, window = 2048, width = 128,
              inner = 19968;
struct Linear {
  array w, scales, biases;
  array operator()(const array &x) const {
    return quantized_matmul(x, w, scales, biases, true, 64, 4);
  }
};

// One nibble per column, least significant first. mlx affine GEMV uses
// separate additive biases and 64-column groups. Never round codes again.
Linear pack(const array &bytes, const array &s, const array &offsets, int n,
            int k) {
  if (bytes.dtype() != uint8 || s.dtype() != float16 ||
      offsets.dtype() != float16 || bytes.shape() != Shape{n, k / 2} ||
      s.shape() != Shape{n, k / 256} || offsets.shape() != s.shape())
    throw std::runtime_error("bad fractional_q4 shape or dtype");
  return {view(bytes, uint32), repeat(s, 4, 1), repeat(s * offsets, 4, 1)};
}

Linear projection(const Weights &weights, const std::string &prefix, int k,
                  std::initializer_list<std::pair<const char *, int>> parts) {
  std::vector<array> w, s, b;
  for (auto [key, n] : parts) {
    auto name = prefix + key;
    auto p = pack(weights.at(name + ".weight_packed"),
                  weights.at(name + ".weight_scale"),
                  weights.at(name + ".weight_offset"), n, k);
    w.push_back(p.w);
    s.push_back(p.scales);
    b.push_back(p.biases);
  }
  Linear result{concatenate(w, 0), concatenate(s, 0), concatenate(b, 0)};
  eval(result.w, result.scales, result.biases);
  return result;
}

struct Cache {
  std::optional<array> keys, values;
  int length = 0, cursor = 0;
  void append(array &k, array &v, bool local) {
    int n = k.shape(2);
    // During decoding the order of local K/V pairs is immaterial.
    // Overwrite the oldest pair in place instead of shifting 2K rows.
    if (local && n == 1 && length == window) {
      auto write = [&](std::optional<array> &buf, array &incoming) {
        buf = slice_update(*buf, incoming, {0, 0, cursor, 0},
                           {1, 2, cursor + 1, width});
        incoming = slice(*buf, {0, 0, 0, 0}, {1, 2, window, width});
      };
      write(keys, k);
      write(values, v);
      cursor = (cursor + 1) % window;
      return;
    }
    int keep = local ? std::min(length, window - 1) : length;
    auto extend = [&](std::optional<array> &buf, array &incoming) {
      auto end = keep + n;
      if (!buf || end > buf->shape(2) || keep != length) {
        auto fresh =
            zeros({1, 2, ((end + 511) / 512) * 512, width}, incoming.dtype());
        if (keep) {
          auto old =
              slice(*buf, {0, 0, length - keep, 0}, {1, 2, length, width});
          fresh = slice_update(fresh, old, {0, 0, 0, 0}, {1, 2, keep, width});
        }
        buf = fresh;
      }
      buf = slice_update(*buf, incoming, {0, 0, keep, 0}, {1, 2, end, width});
      incoming = slice(*buf, {0, 0, 0, 0}, {1, 2, end, width});
    };
    extend(keys, k);
    extend(values, v);
    length = keep + n;
  }
};

struct Block {
  Linear fused, o, up, down;
  array pre, post, ffpre, ffpost;
  Block(const Weights &w, const std::string &p)
      : fused(projection(w, p + "self_attn.", hidden,
                         {{"q_proj", 4096},
                          {"k_proj", 256},
                          {"v_proj", 256},
                          {"gate_proj", 4096}})),
        o(projection(w, p + "self_attn.", 4096, {{"o_proj", hidden}})),
        up(projection(w, p + "mlp.", hidden,
                      {{"gate_proj", inner}, {"up_proj", inner}})),
        down(projection(w, p + "mlp.", inner, {{"down_proj", hidden}})),
        pre(norm(w, p + "input_layernorm")),
        post(norm(w, p + "post_attention_layernorm")),
        ffpre(norm(w, p + "pre_feedforward_layernorm")),
        ffpost(norm(w, p + "post_feedforward_layernorm")) {}
  static array norm(const Weights &w, const std::string &key) {
    auto a = w.at(key + ".weight");
    if (a.shape() != Shape{hidden})
      throw std::runtime_error("invalid norm");
    return astype(astype(a, float32) + 1.f, float16);
  }
  array forward(array x, Cache &cache, int offset, bool local) const {
    int n = x.shape(1);
    auto qkvg =
        split(fused(fast::rms_norm(x, pre, 1e-5f)), {4096, 4352, 4608}, -1);
    auto heads = [n](array a) {
      return transpose(reshape(a, {1, n, -1, width}), {0, 2, 1, 3});
    };
    auto q = fast::rms_norm(heads(qkvg[0]), std::nullopt, 1e-5f);
    auto k = fast::rms_norm(heads(qkvg[1]), std::nullopt, 1e-5f);
    auto v = heads(qkvg[2]);
    if (local) {
      q = fast::rope(q, width, false, 500000.f, 1.f, offset);
      k = fast::rope(k, width, false, 500000.f, 1.f, offset);
    }
    cache.append(k, v, local);
    std::optional<array> mask;
    if (local && k.shape(2) > window) {
      auto cols = arange(k.shape(2));
      auto rows = expand_dims(arange(k.shape(2) - n, k.shape(2)), 1);
      mask = logical_and(cols <= rows, cols > rows - window);
    }
    auto y = fast::scaled_dot_product_attention(
        q, k, v, 3.87f / std::sqrt(128.f),
        mask ? "array" : (n > 1 ? "causal" : ""), mask);
    y = reshape(transpose(y, {0, 2, 1, 3}), {1, n, 4096});
    x = x + fast::rms_norm(o(y * sigmoid(qkvg[3])), post, 1e-8f);
    auto gu = split(up(fast::rms_norm(x, ffpre, 1e-5f)), 2, -1);
    return x + fast::rms_norm(down((gu[0] * sigmoid(gu[0])) * gu[1]), ffpost,
                              1e-8f);
  }
};

struct Model {
  Linear embed, head;
  array norm;
  std::vector<Block> layers;
  std::vector<Cache> caches;
  int offset = 0;
  Model(const Weights &w)
      : embed(projection(w, "model.language_model.", hidden,
                         {{"embed_tokens", vocab}})),
        head(projection(w, "", hidden, {{"lm_head", vocab}})),
        norm(astype(w.at("model.language_model.norm.weight"), float16)) {
    for (int i = 0; i < 52; i++)
      layers.emplace_back(w, "model.language_model.layers." +
                                 std::to_string(i) + ".");
    eval(norm);
  }
  array forward(const uint32_t *ids, int n) {
    array indices(ids, {n}, uint32);
    auto gather = [&](const array &a) { return take(a, indices, 0); };
    auto x = dequantize(gather(embed.w), gather(embed.scales),
                        gather(embed.biases), 64, 4);
    x = fast::rms_norm(reshape(x, {1, n, hidden}), std::nullopt, 1e-5f);
    for (int i = 0; i < 52; i++)
      x = layers[i].forward(x, caches[i], offset, i % 4 != 3);
    offset += n;
    return slice(x, {0, n - 1, 0}, {1, n, hidden});
  }
  array logits(const uint32_t *ids, int n) {
    while (n > 512) {
      eval(forward(ids, 512));
      ids += 512;
      n -= 512;
    }
    auto x = fast::rms_norm(forward(ids, n), norm, 1e-5f);
    return 20.f * tanh(astype(reshape(head(x), {vocab}), float32) *
                       (0.19611613513818404f / 20.f));
  }
};
std::unique_ptr<Model> model;
} // namespace
extern "C" int glimmer_load(const char *path) {
  try {
    Weights w;
    for (int i = 1; i <= 3; i++) {
      auto file = std::string(path) + "/model-0000" + std::to_string(i) +
                  "-of-00004.safetensors";
      auto part = load_safetensors(file).first;
      w.merge(part);
      if (!part.empty())
        throw std::runtime_error("duplicate tensors");
    }
    model = std::make_unique<Model>(w);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "glimmer load: %s\n", e.what());
    return -1;
  }
}
extern "C" void glimmer_free() { model.reset(); }
extern "C" int glimmer_next(const uint32_t *ids, int n, bool reset, float temp,
                            int top_k, float top_p) {
  try {
    if (reset) {
      model->caches = std::vector<Cache>(52);
      model->offset = 0;
    }
    auto scores = model->logits(ids, n);
    if (temp == 0)
      return argmax(scores).item<int>();
    auto idx = slice(argpartition(-scores, top_k - 1), {0}, {top_k});
    auto values = take(scores, idx, 0) / temp;
    auto order = argsort(-values);
    auto sorted = take(values, order, 0);
    auto probs = softmax(sorted);
    auto masked =
        where((cumsum(probs) - probs) >= top_p, array(-INFINITY), sorted);
    auto pick = random::categorical(masked);
    return take(idx, take(order, pick, 0), 0).item<int>();
  } catch (const std::exception &e) {
    std::fprintf(stderr, "glimmer decode: %s\n", e.what());
    return -1;
  }
}
