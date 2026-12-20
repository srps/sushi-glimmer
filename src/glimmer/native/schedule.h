#pragma once
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace glimmer {
constexpr int chunk = 512;
// MLX 0.33 chooses split-K tiles from the batch dimension as well as the
// number of queries. The exported program attends to one owner at a time.
// Batch equal shapes only if that leaves every 32-key tile intact. For the
// M5 Max target, 320 workgroups / (2 KV heads * n query groups) are available.
// A two-owner eight-row verification can share 320 keys, but not 321.
inline int sdpa_group_limit(int n, int keys, bool m5_max_nax) {
  if (n > 8 || keys < 128)
    return 32; // full attention or a short sequence, no split-K
  if (!m5_max_nax || n <= 2)
    return 1; // unknown device budget or vector kernel
  int tiles = (keys + 31) / 32;
  return std::max(1, 160 / (n * tiles));
}

// The draft export has room for 512 committed feature rows and 32 owners.
// Preserve execution order and never split a single owner's speculative block.
inline std::vector<int> verification_ends(const std::vector<int> &pending) {
  std::vector<int> ends;
  int rows = 0;
  for (int i = 0; i < int(pending.size()); ++i) {
    if (pending[i] < 0 || pending[i] > chunk)
      throw std::invalid_argument("draft feature count");
    if (rows + pending[i] > chunk || i - (ends.empty() ? 0 : ends.back()) == 32) {
      ends.push_back(i);
      rows = 0;
    }
    rows += pending[i];
  }
  if (!pending.empty())
    ends.push_back(int(pending.size()));
  return ends;
}

// Same logical split as Runner::make_tasks_ and DecodeFirstScheduler: a
// complete prefill chunk must fit even with a saturated decode batch. After
// one pass a short last chunk can fill the remaining physical rows. For a
// single owner and concurrency 4, 512 stays together, 513 becomes 508 + 5.
// The distinction changes the reduction path of several quantized linears.
inline std::vector<int> plan_prefill(const std::vector<int> &pending, int decodes,
                                     int concurrency) {
  if (concurrency < 1 || concurrency > 32 || decodes < 0 ||
      pending.size() + decodes > size_t(concurrency))
    throw std::invalid_argument("invalid batch size");
  std::vector<int> result(pending.size(), 0);
  int budget = chunk - decodes;
  bool progress;
  do {
    progress = false;
    for (size_t i = 0; i < pending.size(); ++i) {
      int next = std::min(chunk - concurrency, pending[i] - result[i]);
      if (next <= 0 || next > budget)
        continue;
      result[i] += next;
      budget -= next;
      progress = true;
    }
  } while (progress && budget);
  return result;
}
} // namespace glimmer
