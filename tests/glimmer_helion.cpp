// Numerical checks of every linear specialization and attention against SDPA.
#include "kernels.h"
#include "MLXCacheKernels.h"
#include <iostream>
#include <cmath>
using namespace glimmer;
using namespace mx;
void check(const array &got, const array &expected, float max_relative) {
  auto a = astype(got, float32), b = astype(expected, float32);
  auto diff = (sqrt(sum(square(a - b)) / sum(square(b)))).item<float>();
  std::cout << " relative-rms=" << diff << std::endl;
  if (!(diff <= max_relative))
    throw std::runtime_error("outside numeric tolerance");
}
int main(int argc, char **argv) {
  random::seed(42);
  std::cout << gpu_name() << " NAX " << has_nax() << std::endl;
  for (bool nax : {true, false}) {
    if (!has_nax() && nax)
      continue;
    auto previous = dispatch.linear.load(), other = dispatch.fallback.load();
    int count = 0;
    for (auto [n, k] :
         {std::pair{8704, 6656}, {6656, 4096}, {39936, 6656}, {6656, 19968}, {202048, 6656}}) {
      auto codes = astype(random::randint(0, 256, {n, k / 2}), uint8);
      auto s = astype(random::uniform(array(.0001f), array(.003f), {n, k / 256}), float16);
      auto o = astype(random::uniform(array(-9.f), array(-6.f), {n, k / 256}), float16);
      Weight w(codes, s, o, nax);
      auto sizes = nax ? std::vector<int>{8, 1, 2, 3, 4, 5, 6, 7, 16, 17, 65}
                       : std::vector<int>{1, 2, 3, 4, 8, 16, 32, 64, 70, 128, 256, 508, 512, 7, 17};
      for (int m : sizes) {
        std::cout << "nax=" << nax << " N=" << n << " K=" << k << " M=" << m << std::flush;
        auto x = astype(random::normal({m, k}), bfloat16);
        auto y = w(x);
        eval(y);
        check(y, w.reference(x), 0.006f);
        ++count;
      }
      if (argc > 1)
        break;
    }
    std::cout << "linear tests " << count << " pinned " << dispatch.linear.load() - previous
              << " fallback " << dispatch.fallback.load() - other << std::endl;
    if (argc == 1 && dispatch.linear - previous != (nax ? 41 : 49))
      throw std::runtime_error("missing linear pipeline");
  }
  const bool m4 =
      gpu_name() == "Apple M4" || gpu_name() == "Apple M4 Pro" || gpu_name() == "Apple M4 Max";
  size_t expected = m5() ? 25 : m4 ? 15 : 0;
  if (available_cache_chains() != expected)
    throw std::runtime_error("wrong chip registry");
  size_t chains = 0, registered = 0;
  for (auto &set : executorch::backends::mlx::cache_kernel_sets())
    for (auto &c : set.chains) {
      ++registered;
      if (!((set.chip == "Apple M5 Max" && m5()) || (set.chip == "Apple M4 Max" && m4)))
        continue;
      int m = c.rows_lo, start = std::max(153, c.start_lo), w = c.window;
      start = std::min(start, c.start_hi);
      if (w && c.start_hi > 3000)
        start = std::max(3000, c.start_lo);
      int n = w ? c.slots_lo : std::clamp(start + m + 3, c.slots_lo, c.slots_hi);
      std::cout << "attention " << set.chip << " " << w << " q4=" << int(c.kv_storage) << " m=" << m
                << " pos=" << start << std::flush;
      auto q = astype(random::normal({1, 32, m, 128}) * 3.f, bfloat16);
      auto k = astype(random::normal({1, 2, n, 128}), bfloat16);
      auto v = astype(random::normal({1, 2, n, 128}), bfloat16);
      auto kv = c.kv_storage ? compress(k, v) : KV{k, v};
      auto actual = helion_attention(q, kv, start, w);
      if (!actual)
        throw std::runtime_error("chain not used");
      if (c.kv_storage) {
        auto a = decompress(kv, 0, n);
        k = a[0];
        v = a[1];
      }
      int begin = w ? std::max(0, start - w + 1) : 0;
      auto cols = arange(begin, start + m);
      auto rows = expand_dims(arange(start, start + m), 1);
      auto index = remainder(cols, array(n));
      auto mask = cols <= rows;
      if (w)
        mask = logical_and(mask, cols > rows - w);
      auto ref = fast::scaled_dot_product_attention(q, take(k, index, 2), take(v, index, 2),
                                                    1 / std::sqrt(128.f), -1, "array", mask);
      check(*actual, ref, .035f);
      ++chains;
    }
  if (registered != 40 || chains != expected || dispatch.attention != chains)
    return 1;
  std::cout << "PASS " << chains << " active Helion cache chains, " << registered - chains
            << " excluded by device" << std::endl;
}
