#include "engine.h"
#include "row_sampling.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

namespace glimmer {
using namespace mx;
Statistics stats;
namespace {
Weight projection(const Weights &w, const std::string &prefix,
                  std::initializer_list<const char *> names = {""}) {
  Arrays packed, s, o;
  for (auto key : names) {
    auto p = prefix + key;
    // Interleave the Q/K rows exactly once, including their per-group
    // coefficients. This order also defines the groups of 32 in compressed K.
    auto read = [&](const char *suffix) {
      auto a = w.at(p + suffix);
      if (p.ends_with("self_attn.q_proj") || p.ends_with("self_attn.k_proj")) {
        auto halves = reshape(a, {-1, 2, 64, a.shape(1)});
        return reshape(transpose(halves, {0, 2, 1, 3}), a.shape());
      }
      return a;
    };
    packed.push_back(read(".weight_packed"));
    s.push_back(read(".weight_scale"));
    o.push_back(read(".weight_offset"));
  }
  return Weight(cat(packed), cat(s), cat(o));
}
array gain(const Weights &w, const std::string &p, bool centered = true) {
  auto x = w.at(p + ".weight");
  if (x.shape() != Shape{hidden})
    throw std::invalid_argument("invalid Glimmer layer norm: " + p);
  // These gains have BF16 precision even when stored in a wider type.
  auto y = astype(astype(centered ? astype(x, float32) + 1.f : x, bfloat16), float32);
  eval(y);
  return y;
}
struct Block {
  Weight qkvg, out, up, down;
  array pre, post, ff, final;
  Block(const Weights &w, const std::string &p)
      : qkvg(projection(w, p + "self_attn.", {"q_proj", "k_proj", "v_proj", "gate_proj"})),
        out(projection(w, p + "self_attn.o_proj")),
        up(projection(w, p + "mlp.", {"gate_proj", "up_proj"})),
        down(projection(w, p + "mlp.down_proj")), pre(gain(w, p + "input_layernorm")),
        post(gain(w, p + "post_attention_layernorm")), ff(gain(w, p + "pre_feedforward_layernorm")),
        final(gain(w, p + "post_feedforward_layernorm")) {}
};

// The released target computes angles in FP32. Its inverse frequencies
// come from 1 / float(pow(double, double)), not powf or exp/log.
} // namespace
Rotary Rotary::at(int pos, int n) {
  static const array freq = []() {
    std::vector<float> f;
    for (int i = 0; i < 64; ++i)
      f.push_back(1.f / float(std::pow(500000.0, double(i) / 64.0)));
    return array(f.begin(), {64}, float32);
  }();
  auto angles = expand_dims(arange(pos, pos + n, float32), 1) * expand_dims(freq, 0);
  return {cos(angles), sin(angles)};
}
array Rotary::operator()(const array &x, bool interleaved) const {
  auto t = astype(x, float32);
  if (!interleaved) {
    auto h = split(t, 2, -1);
    return astype(concatenate({h[0] * c - h[1] * s, h[0] * s + h[1] * c}, -1), bfloat16);
  }
  auto a = slice(t, {0, 0, 0, 0}, t.shape(), {1, 1, 1, 2});
  auto b = slice(t, {0, 0, 0, 1}, t.shape(), {1, 1, 1, 2});
  return astype(reshape(stack({a * c - b * s, a * s + b * c}, -1), x.shape()), bfloat16);
}
namespace {
struct Segment {
  State *owner;
  int start, n;
  bool verify, produce_output;
};
// Full-attention KV starts at one chunk and doubles toward the context limit,
// as the reference CacheConfig does. Growing by a fixed chunk instead copies
// the whole history every 512 rows, which is quadratic in reply length.
int full_capacity(int old, int needed, int limit) {
  int rounded = (needed + chunk - 1) / chunk * chunk;
  return old >= rounded ? old : std::max(rounded, std::min(2 * old, limit));
}
// Only overwrite dead rows. The last 2047 committed local positions and up
// to 512 prefill rows plus a reserved 16-row draft block must fit even across a wrap.
void write_cache(KV &dest, const KV &src, int pos, bool local, int local_slots, int full_limit) {
  int n = src[0].shape(2), at = local ? pos % local_slots : pos;
  int slots = local ? local_slots
                    : full_capacity(dest.empty() ? 0 : dest[0].shape(2), pos + n, full_limit);
  if (dest.empty()) {
    if (pos)
      throw std::logic_error("KV prefix is missing");
    for (auto &x : src)
      dest.push_back(zeros({1, 2, slots, x.shape(3)}, x.dtype()));
  }
  if (dest.size() != src.size())
    throw std::logic_error("KV storage changed");
  for (size_t j = 0; j < src.size(); ++j) {
    auto &a = dest[j];
    int d = a.shape(3), old = a.shape(2);
    if (old < slots)
      a = concatenate({a, zeros({1, 2, slots - old, d}, a.dtype())}, 2);
    int first = std::min(n, slots - at);
    a = slice_update(a, time_slice(src[j], 0, first), {0, 0, at, 0}, {1, 2, at + first, d});
    if (n > first)
      a = slice_update(a, time_slice(src[j], first, n - first), {0, 0, 0, 0}, {1, 2, n - first, d});
  }
}
KV visible(const KV &kv, int begin, int n, KvFormat format) {
  if (kv.size() == 4)
    return decompress(kv, begin, n, format);
  int capacity = kv[0].shape(2), at = begin % capacity, first = std::min(n, capacity - at);
  KV result;
  for (auto &a : kv) {
    auto t = time_slice(a, at, first);
    if (first < n)
      t = concatenate({t, time_slice(a, 0, n - first)}, 2);
    result.push_back(t);
  }
  return result;
}
array attend(const Arrays &fused, const std::vector<Segment> &spans, int layer, KvFormat storage,
             int local_slots, int full_limit) {
  bool local = layer % 4 != 3;
  struct Part {
    int index;
    array q, k, v;
  };
  std::map<std::tuple<int, int, int>, std::vector<Part>> groups;
  std::vector<std::optional<array>> results(spans.size());
  for (int i = 0; i < int(spans.size()); ++i) {
    const auto &[owner, start, n, verify, produce_output] = spans[i];
    int pos = owner->pos;
    auto q = time_slice(fused[0], start, n);
    auto k = time_slice(fused[1], start, n);
    auto v = heads(rows(fused[2], start, n));
    auto &kv = owner->target[layer];
    auto format = local ? KvFormat::BF16 : storage;
    write_cache(kv, format == KvFormat::BF16 ? KV{k, v} : compress(k, v, format), pos, local,
                local_slots, full_limit);
    if (format != KvFormat::Q4_1)
      if (auto y = helion_attention(q, kv, pos, local ? window : 0)) {
        results[i] = flatten_heads(*y);
        continue;
      }
    // The fallback uses chronological visible rows. Each owner remains a
    // separate batch dimension even when the same SDPA dispatch serves many.
    int begin = local ? std::max(0, pos - window + 1) : 0;
    int count = pos + n - begin;
    auto read = visible(kv, begin, count, format);
    // Match MLXSequenceCache::attend_staged. When a packed program cannot
    // consume this shape, a floating program can still use the decoded rows.
    if (kv.size() == 4) {
      if (auto y = helion_attention(q, read, pos, 0)) {
        results[i] = flatten_heads(*y);
        ++dispatch.decoded;
        continue;
      }
    }
    const int limit = sdpa_group_limit(n, count, m5() && has_nax());
    groups[{n, count, i / limit}].push_back({i, q, read[0], read[1]});
  }
  for (auto &[shape, parts] : groups) {
    auto [n, count, group] = shape;
    std::optional<array> mask;
    if (local && count > window) {
      auto col = arange(count);
      auto row = expand_dims(arange(count - n, count), 1);
      mask = logical_and(col <= row, col > row - window);
    }
    Arrays qs, ks, vs;
    for (auto &p : parts) {
      qs.push_back(p.q);
      ks.push_back(p.k);
      vs.push_back(p.v);
    }
    auto y = flatten_heads(glimmer::sdpa(cat(qs), cat(ks), cat(vs), 1.f / std::sqrt(128.f),
                                         mask                ? ""
                                         : (!local || n > 1) ? "causal"
                                                             : "",
                                         mask));
    ++dispatch.sdpa;
    if (parts.size() > 1)
      ++stats.fused_sdpa;
    for (int i = 0; i < int(parts.size()); i++)
      results[parts[i].index] = rows(y, i * n, n);
  }
  Arrays outputs;
  for (auto &a : results)
    outputs.push_back(a.value());
  return cat(outputs);
}
} // namespace
struct Target {
  Weight embedding, head;
  array final;
  std::vector<Block> layers;
  explicit Target(const Weights &w)
      : embedding(projection(w, "model.language_model.embed_tokens")),
        head(projection(w, "lm_head")), final(gain(w, "model.language_model.norm", false)) {
    if (head.codes.shape() != Shape{vocab, hidden / 8} ||
        embedding.codes.shape() != head.codes.shape())
      throw std::invalid_argument("invalid Glimmer vocab");
    layers.reserve(52);
    for (int i = 0; i < 52; i++)
      layers.emplace_back(w, "model.language_model.layers." + std::to_string(i) + ".");
  }
};

Engine::Engine(const std::string &root, const EngineOptions &options)
    : storage(options.storage), full_limit((options.context + 16 + chunk - 1) / chunk * chunk) {
  Weights w;
  for (int i = 1; i <= 3; i++) {
    auto shard =
        load_safetensors(root + "/model-0000" + std::to_string(i) + "-of-00004.safetensors").first;
    w.merge(shard);
    if (!shard.empty())
      throw std::runtime_error("duplicate tensors in Glimmer checkpoint");
  }
  target = std::make_unique<Target>(w);
  w.clear();
  if (options.dflash)
    draft = std::make_unique<Draft>(
        (options.assistant_path.empty() ? root + "-assistant" : options.assistant_path) +
        "/model.safetensors");
}
Engine::~Engine() = default;

array Engine::embed(const Tokens &ids, bool normalize) const {
  if (ids.empty() || *std::max_element(ids.begin(), ids.end()) >= vocab)
    throw std::invalid_argument("invalid Glimmer token");
  auto &w = target->embedding;
  // Gather only the selected rows. One packed UInt32 contains eight
  // low-nibble-first QAD codes. Keep the fractional offset before rounding.
  static auto lookup =
      fast::metal_kernel("sushi_glimmer_lookup", {"ids", "codes", "scales", "offsets"}, {"out"}, R"(
   uint i=thread_position_in_grid.x;
   uint j=ids[i/832]*832+(i%832);
   uint word=codes[j];
   float scale=scales[j/32], offset=offsets[j/32];
   for(uint t=0;t<8;++t)out[8*i+t]=bfloat((float((word>>(4*t))&15)+offset)*scale);
 )");
  int n = int(ids.size());
  auto x = lookup({ids_array(ids), w.codes, w.scale, w.offset}, {{n, hidden}}, {bfloat16},
                  {832 * n, 1, 1}, {128, 1, 1}, {}, std::nullopt, false, {})[0];
  return normalize ? norm(x) : x;
}

array Engine::raw_logits(const array &x) const {
  return astype(target->head(x), float32);
}
array Engine::logits(const array &x) const {
  auto raw = raw_logits(x);
  return 20.f * tanh(raw * 0.19611613513818404f / 20.f);
}

bool Sampling::gumbel() const {
  return temperature > 0 && !muse_glimmer::uses_top_k(top_k, vocab) &&
         !muse_glimmer::uses_top_p(top_p);
}
uint32_t Sampling::draw(const float *values, int position) const {
  static thread_local muse_glimmer::SamplingWorkspace workspace;
  if (gumbel()) {
    if (!sampling::samplable_row(values, vocab))
      throw std::runtime_error("nonfinite target row");
    return muse_glimmer::gumbel_argmax(values, vocab, temperature, seed, position);
  }
  auto result = sampling::sample_logits_row(values, vocab, *this, seed, position, false, workspace);
  if (!result)
    throw std::runtime_error("invalid target row");
  return *result;
}
uint32_t State::first(const Sampling &policy) const {
  if (!scores)
    throw std::logic_error("empty prefix");
  return policy.draw(scores->data<float>(), pos);
}
size_t State::bytes() const {
  size_t size = 0;
  for (auto *cache : {&target, &draft})
    for (auto &kv : *cache)
      for (auto &a : kv)
        size += a.nbytes();
  if (features)
    size += features->nbytes();
  if (scores)
    size += scores->nbytes();
  return size;
}
void Engine::prefill(State &s, const Tokens &ids, int concurrency) {
  std::vector<Decode> empty;
  for (int i = 0; i < int(ids.size());) {
    int n = plan_prefill({int(ids.size()) - i}, 0, concurrency).front();
    std::vector<Prefill> part{
        {&s, Tokens(ids.begin() + i, ids.begin() + i + n), {}, i + n == int(ids.size())}};
    run(part, empty);
    i += n;
  }
}
void Engine::run(std::vector<Prefill> &prompts, std::vector<Decode> &decodes) {
  if (prompts.empty() && decodes.empty())
    return;
  std::vector<Segment> spans;
  Arrays cosines, sines;
  std::vector<State *> owners;
  std::set<State *> seen;
  int total = 0;
  auto add = [&](State *s, int n, bool verify, bool produce_output) {
    if (!s || !seen.insert(s).second || n <= 0 || n > chunk || s->pos < 0 || s->pos + n > 1048576)
      throw std::invalid_argument("bad sequence segment");
    spans.push_back({s, total, n, verify, produce_output});
    auto rotation = Rotary::at(s->pos, n);
    cosines.push_back(rotation.c);
    sines.push_back(rotation.s);
    owners.push_back(s);
    total += n;
  };
  for (auto &p : prompts)
    add(p.state, int(p.ids.size()), false, p.produce_output);
  for (auto &d : decodes) {
    if (d.max_emit < 1 || d.proposals < 0 || d.proposals > 15 || (d.proposals && !draft) ||
        !d.state || !d.state->scores)
      throw std::invalid_argument("bad speculative request");
    add(d.state, 1 + d.proposals, true, true);
    d.output.clear();
  }
  if (total > chunk)
    throw std::invalid_argument("Glimmer batch exceeds 512 rows");
  if (draft) {
    // A mixed step appends its normal anchor to the pending target taps.
    // Consuming the previous taps before the anchor would change the row
    // count of the assistant's context projection and its BF16 rounding.
    for (auto *s : owners)
      while (s->features && s->features->shape(0) > chunk)
        draft->context({s});
    std::vector<State *> context;
    std::vector<int> pending;
    for (auto &d : decodes) {
      auto *s = d.state;
      pending.push_back(d.proposals && s->features ? s->features->shape(0) : 0);
      if (d.proposals)
        context.push_back(s);
    }
    auto ends = verification_ends(pending);
    if (ends.size() > 1) {
      // Each sub-batch fits, so the call below cannot split again. The
      // preceding checks apply across the whole set, including owner uniqueness.
      std::vector<Prefill> empty;
      int begin = 0;
      for (int end : ends) {
        std::vector<Decode> part(decodes.begin() + begin, decodes.begin() + end);
        run(begin == 0 ? prompts : empty, part);
        for (int j = begin; j < end; ++j)
          decodes[j].output = std::move(part[j - begin].output);
        begin = end;
      }
      return;
    }
    if (!context.empty())
      draft->context(context);
  }
  auto candidates = draft ? draft->propose(*this, decodes) : std::vector<Tokens>{};
  if (!draft)
    for (auto &d : decodes)
      candidates.push_back({d.anchor});
  Arrays embeddings;
  for (auto &p : prompts) {
    if (p.embedded) {
      if (p.embedded->shape() != Shape{int(p.ids.size()), hidden})
        throw std::invalid_argument("invalid input embeddings");
      embeddings.push_back(astype(*p.embedded, bfloat16));
    } else
      embeddings.push_back(embed(p.ids));
  }
  Tokens flat;
  for (auto &ids : candidates)
    flat.insert(flat.end(), ids.begin(), ids.end());
  if (!flat.empty())
    embeddings.push_back(embed(flat));
  auto x = cat(embeddings);
  ++stats.steps;
  if (!decodes.empty() && !prompts.empty())
    ++stats.mixed_steps;
  stats.rows += total;
  if (owners.size() > 1) {
    ++stats.fused_steps;
    stats.fused_rows += total;
    stats.max_batch.store(std::max<uint64_t>(stats.max_batch, owners.size()));
  } else if (!stats.max_batch)
    stats.max_batch = 1;
  Arrays taps;
  auto c = cat(cosines), sine = cat(sines);
  // The expensive projections are each dispatched once for all owners.
  // Only KV insertion, absolute positions and attention visibility split here.
  for (int i = 0; i < 52; ++i) {
    auto &b = target->layers[i];
    auto packed = b.qkvg(fused_norm(x, b.pre));
    auto qkv = fused_qk(packed, c, sine, i % 4 != 3);
    auto projections = split(packed, {4352, 4608}, -1);
    qkv.push_back(projections[1]);
    auto y = attend(qkv, spans, i, storage, ring + (draft ? 16 : 0), full_limit);
    x = fused_norm(b.out(y * sigmoid(projections[2])), b.post, x);
    auto h = fused_swiglu(b.up(fused_norm(x, b.ff)));
    x = fused_norm(b.down(h), b.final, x);
    if (draft && (i == 1 || i == 13 || i == 25 || i == 37 || i == 49))
      taps.push_back(x);
  }
  Arrays selected;
  for (auto &[s, start, n, verify, produce_output] : spans)
    if (produce_output)
      selected.push_back(verify ? rows(x, start, n) : rows(x, start + n - 1, 1));
  // Partial prefill contributes KV and DFlash features only. Including
  // intermediate prompt tails here changes the output head's kernel shape.
  auto scores = selected.empty() ? zeros({0, vocab}, float32)
                                 : logits(fused_norm(cat(selected), target->final));
  Arrays work{scores};
  if (draft)
    work.push_back(cat(taps, -1));
  for (auto *s : owners)
    for (auto *cache : {&s->target, &s->draft})
      for (auto &entry : *cache)
        work.insert(work.end(), entry.begin(), entry.end());
  eval(work);
  int logit = 0, index = 0;
  for (auto &[s, start, n, verify, produce_output] : spans) {
    int committed = n;
    if (verify) {
      auto &d = decodes[index];
      for (int j = 0; j < n; ++j) {
        auto id = d.policy.draw(scores.data<float>() + (logit + j) * vocab, s->pos + j + 1);
        d.output.push_back(id);
        // The correction or bonus remains the next uncommitted anchor.
        if (j + 1 == n || j + 1 >= d.max_emit || (!d.ignore_eos && is_eos(id)) ||
            id != candidates[index][j + 1])
          break;
      }
      committed = int(d.output.size());
      stats.accepted += committed - 1;
      stats.proposed += n - 1;
      ++index;
    }
    if (produce_output) {
      s->scores = rows(scores, logit + (verify ? committed - 1 : 0), 1);
      logit += verify ? n : 1;
    } else
      s->scores.reset();
    if (draft) {
      auto fresh = rows(work[1], start, committed);
      s->features = s->features ? concatenate({*s->features, fresh}, 0) : fresh;
    }
    s->pos += committed;
  }
  Arrays tails;
  for (auto *s : owners) {
    if (s->scores)
      tails.push_back(*s->scores);
    if (s->features)
      tails.push_back(*s->features);
  }
  if (!tails.empty())
    eval(tails);
}
} // namespace glimmer
