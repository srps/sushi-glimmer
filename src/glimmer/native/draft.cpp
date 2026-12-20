#include "engine.h"
#include "dflash2_sampling.h"
#include "row_sampling.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace glimmer {
using namespace mx;
namespace {
constexpr int block_size = 16, selector_k = 16;
constexpr uint32_t mask_id = 201818;
// Assistant linears use the BF16-activation path of the export. Preserve all
// nibbles. Split a 256-column fractional group into two 128-column MLX affine groups.
struct Projection {
  array packed, scale, bias;
  array operator()(const array &x) const {
    return quantized_matmul(x, packed, scale, bias, true, 128, 4);
  }
};
Projection load_proj(const Weights &w, const std::string &key,
                     std::initializer_list<const char *> names = {""}) {
  Arrays packed, scale, bias;
  for (auto name : names) {
    auto p = key + name;
    auto a = w.at(p + ".weight_packed");
    auto s = w.at(p + ".weight_scale");
    auto o = w.at(p + ".weight_offset");
    if (a.dtype() != uint8 || s.dtype() != float16 || o.dtype() != float16 ||
        s.shape() != o.shape() || s.shape() != Shape{a.shape(0), a.shape(1) / 128})
      throw std::invalid_argument("invalid assistant projection: " + p);
    packed.push_back(view(a, uint32));
    // Reproduce the draft export's Q4_K -> signed INT4 -> MLX conversion.
    // The minimum was stored as binary16 before centering about signed zero.
    // Collapsing this to scale*offset changes ~1/3 of the BF16 biases.
    auto sf = astype(s, float32);
    auto affine = astype(s, bfloat16);
    auto minimum = astype(s * o, float32);
    auto centered = astype(where(sf != array(0.f), minimum / sf + 8.f, array(8.f)), bfloat16);
    auto additive = affine * (centered - array(8.f, bfloat16));
    scale.push_back(repeat(affine, 2, 1));
    bias.push_back(repeat(additive, 2, 1));
  }
  Projection ret{cat(packed), cat(scale), cat(bias)};
  eval(ret.packed, ret.scale, ret.bias);
  return ret;
}
struct Conv {
  array base, kernel;
  Conv(const Weights &w, const std::string &key)
      : base(w.at(key + ".base_kernel")), kernel(w.at(key + ".kernel_projection.weight")) {
    if (base.shape() != Shape{2, 2, hidden} || kernel.shape() != Shape{1664, hidden})
      throw std::invalid_argument("invalid DFlash2 convolution");
    eval(base, kernel);
  }
  array coefficients(const array &x) const { return matmul(x, transpose(kernel)); }
  array apply(const array &x, const array &coeff, bool finish) const {
    // A two-tap grouped convolution, FP32 accumulation, no dependency between
    // 16-row blocks. Taps share the per-group delta over 16 hidden channels.
    static auto fn = fast::metal_kernel("sushi_dflash2_conv", {"x", "base", "delta"}, {"out"}, R"(
   // The reference rounds both products before adding them. A fused
   // multiply-add can change a BF16 tie and the next draft proposal.
   #pragma clang fp contract(off)
   uint i=thread_position_in_grid.x;
   uint r=i/6656, c=i%6656;
   uint di=r*1664+SIDE*832+c/16;
   uint bi=SIDE*13312+c;
   float y=float(x[i])*(float(base[bi])+float(delta[di]));
   if ((r&15)!=0) y+=float(x[i-6656])*(float(base[bi+6656])+float(delta[di+416]));
   out[i]=bfloat(y);
  )");
    return fn({x, base, coeff}, {x.shape()}, {bfloat16}, {int(x.size()), 1, 1}, {256, 1, 1},
              {{"SIDE", int(finish)}}, std::nullopt, false, {})[0];
  }
};
struct Layer {
  // Match separate K and V output widths: one larger quantized_matmul
  // changes the reduction order on longer context projections.
  Projection q, kp, vp, o, up, down;
  array pre, post, qn, kn;
  Conv attn, mlp;
  Layer(const Weights &w, const std::string &p)
      : q(load_proj(w, p + "self_attn.q_proj")), kp(load_proj(w, p + "self_attn.k_proj")),
        vp(load_proj(w, p + "self_attn.v_proj")), o(load_proj(w, p + "self_attn.o_proj")),
        up(load_proj(w, p + "mlp.", {"gate_proj", "up_proj"})),
        down(load_proj(w, p + "mlp.down_proj")), pre(w.at(p + "input_layernorm.weight")),
        post(w.at(p + "post_attention_layernorm.weight")), qn(w.at(p + "self_attn.q_norm.weight")),
        kn(w.at(p + "self_attn.k_norm.weight")), attn(w, p + "attention_conv"),
        mlp(w, p + "mlp_conv") {
    eval(pre, post, qn, kn);
  }
  KV context_kv(const array &k, const array &v, const Rotary &rotary) const {
    return {rotary(norm(heads(k), kn), false), heads(v)};
  }
};
array attend_batch(const Layer &b, const array &h, const std::vector<const Decode *> &batch,
                   int index) {
  const int count = int(batch.size());
  auto pk = b.kp(h), pv = b.vp(h);
  auto queries = b.q(h);
  // Keep the shared projections, but never pad a shorter owner's KV.
  // An explicit padding mask changes the SDPA kernel and its rounding.
  // Only exact matches can share the bidirectional window operation.
  struct Part {
    int owner;
    array q, k, v;
  };
  std::map<int, std::vector<Part>> groups;
  for (int i = 0; i < count; i++) {
    auto &s = *batch[i]->state;
    auto &kv = s.draft[index];
    auto rotary = Rotary::at(s.pos, block_size);
    auto current = b.context_kv(rows(pk, i * block_size, block_size),
                                rows(pv, i * block_size, block_size), rotary);
    auto q = rotary(norm(heads(rows(queries, i * block_size, block_size)), b.qn), false);
    groups[kv[0].shape(2)].push_back(
        {i, q, concatenate({kv[0], current[0]}, 2), concatenate({kv[1], current[1]}, 2)});
  }
  std::vector<std::optional<array>> result(count);
  for (auto &[length, parts] : groups) {
    Arrays qs, ks, vs;
    for (auto &p : parts) {
      qs.push_back(p.q);
      ks.push_back(p.k);
      vs.push_back(p.v);
    }
    auto y = flatten_heads(fast::scaled_dot_product_attention(
        cat(qs), cat(ks), cat(vs), 1.f / std::sqrt(128.f), window, "", {}));
    for (int i = 0; i < int(parts.size()); ++i)
      result[parts[i].owner] = rows(y, i * block_size, block_size);
  }
  Arrays ordered;
  for (auto &r : result)
    ordered.push_back(r.value());
  return b.o(cat(ordered));
}
} // namespace
struct Draft::Impl {
  Projection fc;
  array final, hidden_norm, pred, succ, proj;
  std::vector<Layer> layers;
  explicit Impl(const Weights &w)
      : fc(load_proj(w, "fc")), final(w.at("norm.weight")), hidden_norm(w.at("hidden_norm.weight")),
        pred(w.at("candidate_selector.predecessor_codebook")),
        succ(w.at("candidate_selector.successor_codebook")),
        proj(w.at("candidate_selector.hidden_projection.weight")) {
    if (pred.shape() != Shape{vocab, 256} || pred.shape() != succ.shape() ||
        proj.shape() != Shape{256, hidden})
      throw std::invalid_argument("invalid DFlash2 codebooks");
    eval(final, hidden_norm, pred, succ, proj);
    layers.reserve(5);
    for (int i = 0; i < 5; i++)
      layers.emplace_back(w, "layers." + std::to_string(i) + ".");
  }
};
Draft::Draft(const std::string &path) : impl(std::make_unique<Impl>(load_safetensors(path).first)) {
}
Draft::~Draft() = default;

void Draft::context(const std::vector<State *> &owners) {
  Arrays parts;
  for (auto *s : owners)
    if (s->features)
      parts.push_back(rows(*s->features, 0, std::min(chunk, s->features->shape(0))));
  if (parts.empty())
    return;
  // Project only the newly committed target features, once for all owners.
  auto h = norm(impl->fc(cat(parts)), impl->hidden_norm);
  for (int i = 0; i < 5; i++) {
    auto &b = impl->layers[i];
    auto pk = b.kp(h), pv = b.vp(h);
    int start = 0;
    for (auto *s : owners) {
      if (!s->features)
        continue;
      int pending = s->features->shape(0);
      int n = std::min(chunk, pending);
      auto fresh =
          b.context_kv(rows(pk, start, n), rows(pv, start, n), Rotary::at(s->pos - pending, n));
      auto &old = s->draft[i];
      if (!old.empty()) {
        for (int k = 0; k < 2; k++) {
          int keep = std::min(old[k].shape(2), window - 1 - n);
          fresh[k] = concatenate({time_slice(old[k], old[k].shape(2) - keep, keep), fresh[k]}, 2);
        }
      }
      old = std::move(fresh);
      start += n;
    }
  }
  for (auto *s : owners) {
    if (s->features && s->features->shape(0) > chunk)
      s->features = rows(*s->features, chunk, s->features->shape(0) - chunk);
    else
      s->features.reset();
  }
}

std::vector<Tokens> Draft::propose(const Engine &model, const std::vector<Decode> &requests) {
  std::vector<Tokens> output;
  std::vector<const Decode *> batch;
  std::vector<int> owners;
  Tokens input, anchors;
  int steps = 0;
  for (int i = 0; i < int(requests.size()); i++) {
    const auto &req = requests[i];
    output.push_back({req.anchor});
    if (!req.proposals)
      continue;
    owners.push_back(i);
    batch.push_back(&req);
    anchors.push_back(req.anchor);
    input.push_back(req.anchor);
    input.insert(input.end(), block_size - 1, mask_id);
    steps = std::max(steps, req.proposals);
  }
  int count = int(owners.size());
  if (!count)
    return output;
  ++stats.draft_calls;
  if (count > 1)
    ++stats.fused_draft_calls;
  auto x = model.embed(input, false);
  for (int i = 0; i < 5; i++) {
    auto &b = impl->layers[i];
    auto h = norm(x, b.pre);
    auto delta = b.attn.coefficients(h);
    auto y = attend_batch(b, b.attn.apply(h, delta, false), batch, i);
    x = x + b.attn.apply(y, delta, true);
    h = norm(x, b.post);
    delta = b.mlp.coefficients(h);
    auto gu = split(b.up(b.mlp.apply(h, delta, false)), 2, -1);
    // Match the export's single-rounding SiLU before the BF16 product.
    auto g = astype(gu[0], float32);
    y = b.down(astype(g / (1.f + exp(-g)), bfloat16) * gu[1]);
    x = x + b.mlp.apply(y, delta, true);
  }
  Arrays positions;
  for (int i = 0; i < count; ++i)
    positions.push_back(rows(x, i * block_size + 1, steps));
  auto h = norm(cat(positions), impl->final);
  // The two graphs share lm_head weights. Only the target uses the
  // output multiplier and tanh soft cap. Scaling the assistant would
  // change the relative importance of its learned transition scores.
  auto logits = model.raw_logits(h);
  auto chosen =
      slice(argpartition(logits, vocab - selector_k, -1), {0, vocab - selector_k}, logits.shape());
  auto order = argsort(take_along_axis(logits, chosen, -1), -1);
  auto descending = take(order, arange(selector_k - 1, -1, -1, int32), -1);
  auto ids = take_along_axis(chosen, descending, -1);
  auto unary = take_along_axis(logits, ids, -1);
  auto paths = reshape(ids, {count, steps, selector_k});
  auto first = broadcast_to(reshape(ids_array(anchors), {count, 1, 1}), {count, 1, selector_k});
  auto previous =
      steps == 1 ? first
                 : concatenate({first, slice(paths, {0, 0, 0}, {count, steps - 1, selector_k})}, 1);
  auto predecessors = take(impl->pred, reshape(previous, {-1, selector_k}), 0);
  auto successors = take(impl->succ, ids, 0);
  auto features = expand_dims(matmul(h, transpose(impl->proj)), 1);
  auto pair = matmul(predecessors * features, transpose(successors, {0, 2, 1}));
  auto score = astype(pair, float32) + expand_dims(unary, 1);
  auto tokens = astype(ids, int64);
  eval(tokens, score);
  for (int i = 0; i < count; i++) {
    const auto &req = *batch[i];
    auto choices = tokens.data<int64_t>() + i * steps * selector_k;
    auto weights = score.data<float>() + i * steps * selector_k * selector_k;
    std::vector<uint64_t> path(req.proposals + 1, req.anchor);
    bool ok;
    if (req.policy.gumbel()) {
      ok = muse_glimmer::sample_dflash2_gumbel_path(choices, weights, req.proposals, selector_k,
                                                    vocab, req.policy.temperature, req.policy.seed,
                                                    req.state->pos + 1, path);
    } else {
      // Meta's MLX executor walks the greedy proposal path for filtered
      // sampling. Verification still uses the user's complete target policy.
      auto rng = sampling::draw_rng(req.policy.seed, req.state->pos, 1);
      std::vector<std::vector<float>> probs;
      muse_glimmer::SamplingWorkspace scratch;
      ok = muse_glimmer::sample_dflash2_path(rng, choices, weights, req.proposals, selector_k,
                                             vocab, 0, true, path, probs, scratch);
    }
    if (!ok)
      throw std::runtime_error("invalid DFlash2 transition");
    output[owners[i]] = Tokens(path.begin(), path.end());
  }
  return output;
}
} // namespace glimmer
