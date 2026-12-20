#include "engine.h"
#include <iostream>
#include <stdexcept>
using namespace glimmer;
using namespace mlx::core;

static void eq(const array &a, const array &b, const char *part) {
  if (a.shape() != b.shape() || a.dtype() != b.dtype())
    throw std::runtime_error(part);
  auto mismatch = sum(astype(a != b, int32)).item<int>();
  if (mismatch)
    std::cerr << part << " mismatch " << mismatch << "/" << a.size() << std::endl;
  if (mismatch)
    throw std::runtime_error(part);
}
// A grouped invocation must round exactly like independent attention.
// In MLX 0.33, BF16 8x321 is the first M5 Max shape that splits differently
// across two lanes. 8x161 is the corresponding four-lane boundary.
static void check_sdpa(int width, int keys, int count) {
  auto q = astype(random::normal({count, 32, width, 128}), bfloat16);
  auto k = astype(random::normal({count, 2, keys, 128}), bfloat16);
  auto v = astype(random::normal({count, 2, keys, 128}), bfloat16);
  auto run = [&](int batch) {
    Arrays pieces;
    for (int i = 0; i < count; i += batch) {
      auto sub = [&](const array &t) {
        return slice(t, {i, 0, 0, 0}, {std::min(i + batch, count), t.shape(1), t.shape(2), 128});
      };
      pieces.push_back(glimmer::sdpa(sub(q), sub(k), sub(v), 1.f / std::sqrt(128.f), "causal"));
    }
    return cat(pieces);
  };
  eq(run(1), run(sdpa_group_limit(width, keys, m5() && has_nax())), "grouped attention");
}
int main() {
  try {
    random::seed(42);
    for (int k : {112, 128, 160, 161, 168, 192, 224, 320, 321, 512, 768, 1024, 2048}) {
      for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 16, 64})
        check_sdpa(n, k, 4);
    }
    std::cout << "PASS grouped SDPA across 130 attention shapes" << std::endl;
    random::seed(42);
    for (int n : {1, 2, 7, 8, 16, 24, 32, 65, 512}) {
      auto x = astype(random::normal({n, 8704}), bfloat16);
      auto rot = Rotary::at(98321, n);
      auto qkv = split(x, {4096, 4352, 4608}, -1);
      auto q = astype(astype(norm(heads(qkv[0])), float32) * 3.87f, bfloat16);
      auto k = norm(heads(qkv[1]));
      for (bool local : {true, false}) {
        auto fused = fused_qk(x, rot.c, rot.s, local);
        eq(fused[0], local ? rot(q) : q, "Q");
        eq(fused[1], local ? rot(k) : k, "K");
      }
      auto h = astype(random::normal({n, hidden}), bfloat16);
      auto gain = astype(astype(random::normal({hidden}), bfloat16), float32);
      auto skip = astype(random::normal({n, hidden}), bfloat16);
      eq(fused_norm(h, gain), norm(h, gain), "pre norm");
      eq(fused_norm(h, gain, skip), skip + norm(h, gain, 1e-8f), "post norm");
      auto gu = astype(random::normal({n, 39936}) * 2.f, bfloat16);
      auto parts = split(gu, 2, -1);
      auto g = astype(parts[0], float32);
      eq(fused_swiglu(gu), astype(g * sigmoid(g) * astype(parts[1], float32), bfloat16), "SwiGLU");
      std::cout << "PASS rows=" << n << std::endl;
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
