#include "schedule.h"
#include <numeric>
#include <iostream>
#include <random>

int main() {
  using glimmer::plan_prefill;
  using Row = std::vector<int>;
  auto equal = [](Row actual, Row expected) {
    if (actual != expected)
      throw std::runtime_error("wrong prefill plan");
  };
  equal(plan_prefill({512}, 0, 4), {512});
  equal(plan_prefill({513}, 0, 4), {508});
  equal(plan_prefill({513}, 0, 1), {511});
  equal(plan_prefill({513}, 0, 32), {480});
  equal(plan_prefill({512}, 1, 4), {508});
  equal(plan_prefill({510}, 2, 4), {510});
  equal(plan_prefill({168, 168, 168, 168}, 0, 4), {168, 168, 168, 0});
  equal(plan_prefill({168}, 3, 4), {168});
  equal(plan_prefill({400, 200, 111}, 1, 4), {400, 0, 111});
  equal(plan_prefill({700, 300, 3}, 1, 4), {508, 0, 3});
  equal(plan_prefill({509, 3}, 0, 4), {509, 3});
  std::mt19937 rng(42);
  for (int i = 0; i < 10000; ++i) {
    int n = 1 + int(rng() % 32), live = int(rng() % n);
    Row pending(n - live);
    for (auto &size : pending)
      size = 1 + int(rng() % 2048);
    auto plan = plan_prefill(pending, live, n);
    int total = std::accumulate(plan.begin(), plan.end(), live);
    if (plan.size() != pending.size() || !plan.front() || total > 512)
      throw std::runtime_error("prefill fairness or budget");
    for (size_t j = 0; j < plan.size(); ++j) {
      if (plan[j] && plan[j] != pending[j] && plan[j] != 512 - n)
        throw std::runtime_error("split a chunk");
      if (plan[j] > pending[j] || (!plan[j] && std::min(512 - n, pending[j]) + total <= 512))
        throw std::runtime_error("unfilled budget");
    }
  }
  std::cout << "PASS prefill boundary cases and 10000 scheduler plans\n";
}
