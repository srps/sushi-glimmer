#pragma once
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace glimmer {
constexpr int chunk = 512;
// Same logical split as Runner::make_tasks_ and DecodeFirstScheduler: a
// complete prefill chunk must fit even with a saturated decode batch. After
// one pass a short last chunk can fill the remaining physical rows. For a
// single owner and concurrency 4, 512 stays together, 513 becomes 508 + 5.
// The distinction changes the reduction path of several quantized linears.
inline std::vector<int> plan_prefill(const std::vector<int> &pending, int decodes, int concurrency) {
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
