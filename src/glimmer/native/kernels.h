#pragma once
#include <mlx/mlx.h>
#include <array>
#include <vector>
#include <optional>
#include <atomic>
#include <string_view>

namespace glimmer {
namespace mx = mlx::core;
using mx::array;
using mx::Shape;
using Arrays = std::vector<array>;
struct Dispatch {
  std::atomic<uint64_t> linear{0}, fallback{0}, attention{0}, sdpa{0}, compressed{0}, decoded{0};
  bool helion = true, attention_enabled = true;
};
extern Dispatch dispatch;
std::string_view gpu_name();
bool has_nax();
size_t available_cache_chains();
inline bool m5() {
  return gpu_name() == "Apple M5 Max";
}
array fused_norm(const array &x, const array &gain, const std::optional<array> &residual = {});
Arrays fused_qk(const array &projected, const array &c, const array &s, bool rotary);
array fused_swiglu(const array &gu);
struct Weight {
  array codes, scale, offset;
  array group_scale, group_offset;
  bool nax;
  int divisor = 1;
  std::optional<array> affine_scale, affine_bias;
  Weight(array packed, array scale, array offset, bool use_nax = has_nax());
  array operator()(const array &x) const;
  array reference(const array &x) const;
};
using KV = std::vector<array>;
enum class KvFormat { BF16, Q4, Q4_1 };
inline const char *storage_name(KvFormat f) {
  return f == KvFormat::Q4 ? "q4_gs32_zpf16" : f == KvFormat::Q4_1 ? "q4_1" : "bf16";
}
KV compress(const array &k, const array &v, KvFormat format = KvFormat::Q4);
KV decompress(const KV &kv, int start, int n, KvFormat format = KvFormat::Q4);
std::optional<array> helion_attention(const array &q, const KV &kv, int pos, int window);
} // namespace glimmer
