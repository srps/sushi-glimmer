#include "vision.h"
#include "preprocess.h"
#include <cmath>
#include <stdexcept>

namespace glimmer {
using namespace mx;
namespace prep = executorch::examples::muse_glimmer_vision;
namespace {
array gelu_vision(const array &x) {
  auto a = astype(x, float32);
  return astype(0.5f * a * (1.f + erf(a / std::sqrt(2.f))), bfloat16);
}
array input_patches(const Pixels &image) {
  int h = image.height / 14, w = image.width / 14, n = h * w;
  std::vector<float> values(n * 1176);
  for (int t = 0; t < 2; t++) {
    auto &source = t && !image.second.empty() ? image.second : image.rgb;
    if (source.size() != size_t(n * 14 * 14 * 3))
      throw std::invalid_argument("Invalid vision frame");
    for (int i = 0; i < n; i++) {
      for (int c = 0; c < 3; c++) {
        for (int y = 0; y < 14; y++)
          for (int x = 0; x < 14; x++) {
            int row = (i / w) * 14 + y, col = (i % w) * 14 + x;
            values[i * 1176 + t * 588 + c * 196 + y * 14 + x] =
                source[(row * image.width + col) * 3 + c] / 127.5f - 1.f;
          }
      }
    }
  }
  return astype(array(values.begin(), {n, 1176}, float32), bfloat16);
}
} // namespace
Vision::Vision(const std::string &root) {
  auto raw = load_safetensors(root + "/model-00004-of-00004.safetensors").first;
  for (auto &[name, x] : raw) {
    if (!name.starts_with("model.vision_"))
      continue;
    auto key = name.substr(6);
    if (x.dtype() == float16 || x.dtype() == float32)
      x = astype(x, bfloat16);
    w.emplace(key, x);
  }
  auto table = astype(w.at("vision_tower.patch_embedder.position_embedding_table.weight"), float32);
  if (table.shape() != Shape{1024, 1536})
    throw std::invalid_argument("Invalid vision position table");
  eval(table);
  positions.assign(table.data<float>(), table.data<float>() + table.size());
}
array Vision::ln(const array &x, const std::string &key) const {
  return fast::layer_norm(x, w.at(key + ".weight"), w.at(key + ".bias"), 1e-5f);
}
array Vision::project(const array &x, const std::string &key) const {
  auto y = [&]() -> array {
    if (w.contains(key + ".weight_packed")) {
      return quantized_matmul(x, view(w.at(key + ".weight_packed"), uint32),
                              w.at(key + ".weight_scale"), w.at(key + ".weight_min"), true, 32, 4);
    }
    auto a = w.at(key + ".weight");
    if (w.contains(key + ".weight_scale")) {
      auto values = astype(reshape(a, {a.shape(0), -1, 32}), bfloat16);
      a = reshape(values * expand_dims(w.at(key + ".weight_scale"), -1), a.shape());
    }
    return matmul(x, transpose(a));
  }();
  auto bias = w.find(key + ".bias");
  return bias == w.end() ? y : y + bias->second;
}
array Vision::encode(const Pixels &image) const {
  int pool = image.second.empty() ? 1 : 2;
  if (image.height <= 0 || image.width <= 0 || image.height % (28 * pool) ||
      image.width % (28 * pool) || image.count() > (pool == 2 ? 256 : 4096))
    throw std::invalid_argument("Unsupported patch grid");
  int h = image.height / 14, w = image.width / 14, n = h * w;
  std::vector<float> interpolated, co, si;
  prep::detail::interpolate_pos_emb(positions, h, w, interpolated, true);
  prep::detail::make_2d_rope(h, w, co, si);
  auto c = astype(array(co.begin(), {n, 1, 48}, float32), bfloat16);
  auto s = astype(array(si.begin(), {n, 1, 48}, float32), bfloat16);
  auto pos = astype(array(interpolated.begin(), {n, 1536}, float32), bfloat16);
  auto t = ln(project(input_patches(image), "vision_tower.patch_embedder.patch_embedding") + pos,
              "vision_tower.ln_pre");
  std::vector<int64_t> perm;
  std::vector<int32_t> lens;
  prep::detail::sparse_perm_and_slens(h, w, perm, lens);
  auto idx = astype(array(perm.begin(), {n}, int64), int32);
  auto restore = argsort(idx);
  auto sdpa = [](const array &q, const array &k, const array &v) {
    return glimmer::sdpa(q, k, v, 1.f / std::sqrt(96.f));
  };
  for (int i = 0; i < 50; i++) {
    std::string p = "vision_tower.layers." + std::to_string(i) + ".";
    auto z = ln(t, p + "norm1");
    bool sparse = lens.size() > 1 && i % 4 != 3 && i != 49;
    auto part = [&](const std::string &name, bool rotary) {
      auto a = reshape(project(z, p + "attn." + name + "_proj"), {n, 16, 96});
      if (rotary) {
        auto halves = split(a, 2, -1);
        auto &u = halves[0];
        auto &v = halves[1];
        a = concatenate({u * c - v * s, v * c + u * s}, -1);
      }
      if (sparse)
        a = take(a, idx, 0);
      return expand_dims(transpose(a, {1, 0, 2}), 0);
    };
    auto q = part("q", true), k = part("k", true), v = part("v", false);
    if (sparse) {
      Arrays tiles;
      int start = 0;
      for (int l : lens) {
        tiles.push_back(
            sdpa(time_slice(q, start, l), time_slice(k, start, l), time_slice(v, start, l)));
        start += l;
      }
      z = take(cat(tiles, 2), restore, 2);
    } else
      z = sdpa(q, k, v);
    t = t + project(reshape(transpose(z, {0, 2, 1, 3}), {n, 1536}), p + "attn.proj");
    t = t + project(gelu_vision(project(ln(t, p + "norm2"), p + "mlp.fc1")), p + "mlp.fc2");
    if (i % 5 == 4)
      eval(t);
  }
  t = ln(t, "vision_tower.ln_post");
  int oh = h / (2 * pool), ow = w / (2 * pool);
  if (pool == 2)
    t = mean(reshape(t, {oh * 2, 2, ow * 2, 2, 1536}), std::vector<int>{1, 3});
  auto merged = reshape(transpose(reshape(t, {oh, 2, ow, 2, 1536}), {0, 2, 4, 1, 3}), {-1, 6144});
  auto adapted =
      gelu_vision(project(gelu_vision(project(merged, "vision_adapter.fc1")), "vision_adapter.fc2"));
  auto out = norm(project(adapted, "vision_projection"));
  if (out.shape() != Shape{image.count(), hidden})
    throw std::runtime_error("Invalid vision projection");
  eval(out);
  return out;
}
} // namespace glimmer
