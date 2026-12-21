#pragma once

#include "kernels.h"
#include "schedule.h"
#include <mlx/version.h>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>

namespace glimmer {
using Tokens = std::vector<uint32_t>;
using Weights = std::unordered_map<std::string, array>;
constexpr int vocab = 202048, hidden = 6656, window = 2048, ring = window + chunk - 1;
constexpr int default_context = 131072;
struct Sampling {
  double temperature = 1, top_p = 1;
  int top_k = 0;
  uint64_t seed = 0;
  bool gumbel() const;
  uint32_t draw(const float *logits, int position) const;
};

// Cache tensors support copy-on-write snapshots. Only pos is authoritative:
// a rejected suffix can remain in the backing buffers but is never read.
struct State {
  int pos = 0;
  std::vector<KV> target = std::vector<KV>(52), draft = std::vector<KV>(5);
  std::optional<array> features, scores;
  size_t bytes() const;
  uint32_t first(const Sampling &policy) const;
};
struct Prefill {
  State *state;
  Tokens ids;
  std::optional<array> embedded;
  bool produce_output = true;
};
inline bool is_eos(uint32_t id) {
  return id == 200001 || id == 200008;
}
struct Decode {
  State *state;
  Sampling policy;
  uint32_t anchor;
  int proposals;
  Tokens output;
  int max_emit = 16;
  bool ignore_eos = false;
};
struct Statistics {
  std::atomic<uint64_t> steps{0}, rows{0}, fused_steps{0}, mixed_steps{0}, fused_rows{0}, max_batch{0},
      fused_sdpa{0}, draft_calls{0}, fused_draft_calls{0}, proposed{0}, accepted{0};
};
extern Statistics stats;
struct EngineOptions {
  KvFormat storage = KvFormat::BF16;
  bool dflash = true;
  std::string assistant_path;
  int context = default_context;
};
struct Draft;
struct Target;
struct Engine {
  Engine(const std::string &root, const EngineOptions &options = {});
  ~Engine();
  Engine(const Engine &) = delete;
  Engine &operator=(const Engine &) = delete;
  array embed(const Tokens &ids, bool normalize = true) const;
  array raw_logits(const array &x) const;
  array logits(const array &x) const;
  void run(std::vector<Prefill> &prefill, std::vector<Decode> &decode);
  void prefill(State &s, const Tokens &ids, int concurrency = 4);
  bool has_draft() const { return bool(draft); }

private:
  KvFormat storage;
  int full_limit; // context plus one draft block, in whole chunks
  std::unique_ptr<Target> target;
  std::unique_ptr<Draft> draft;
};
struct Draft {
  explicit Draft(const std::string &path);
  ~Draft();
  void context(const std::vector<State *> &owners);
  std::vector<Tokens> propose(const Engine &model, const std::vector<Decode> &rows);

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};

inline array sdpa(const array &q, const array &k, const array &v, float scale,
                  const std::string &mode = "", std::optional<array> mask = {}) {
#if MLX_VERSION_NUMERIC >= 33000
  return mx::fast::scaled_dot_product_attention(q, k, v, scale, -1, mode, mask);
#else
  return mx::fast::scaled_dot_product_attention(q, k, v, scale, mode, mask);
#endif
}
inline array cat(const Arrays &values, int axis = 0) {
  return values.size() == 1 ? values[0] : mx::concatenate(values, axis);
}
inline array rows(const array &a, int start, int n) {
  if (!start && n == a.shape(0))
    return a;
  return mx::slice(a, {start, 0}, {start + n, a.shape(1)});
}
inline array time_slice(const array &a, int start, int count) {
  return mx::slice(a, {0, 0, start, 0}, {a.shape(0), a.shape(1), start + count, a.shape(3)});
}
inline array heads(const array &a) {
  return mx::transpose(mx::reshape(a, {1, a.shape(0), -1, 128}), {0, 2, 1, 3});
}
inline array flatten_heads(const array &a) {
  return mx::reshape(mx::transpose(a, {0, 2, 1, 3}), {-1, 4096});
}
// Both graphs use the same frequencies, but the target lays the
// components out in pairs and the assistant retains NEOX split halves.
struct Rotary {
  array c, s;
  static Rotary at(int pos, int n);
  array operator()(const array &x, bool interleaved = true) const;
};
inline array norm(const array &x, const std::optional<array> &weight = {}, float eps = 1e-5f) {
  // The 1.5 target uses FP32 gains and a single rounding, whereas MLX's
  // BF16 RMSNorm rounds before multiplying by the gain.
  if (weight && weight->dtype() == mx::float32)
    return mx::astype(mx::fast::rms_norm(mx::astype(x, mx::float32), weight, eps), mx::bfloat16);
  return mx::fast::rms_norm(x, weight, eps);
}
inline array ids_array(const Tokens &ids) {
  return array(ids.begin(), {int(ids.size())}, mx::uint32);
}
} // namespace glimmer
