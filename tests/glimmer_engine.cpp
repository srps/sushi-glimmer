#include "engine.h"
#include <iostream>
#include <stdexcept>
#include <string>
#include <cmath>
using namespace glimmer;
void require(bool check, const std::string &what) {
  if (!check)
    throw std::runtime_error(what);
}
float compare(const array &a, const array &b, float tol) {
  auto diff = mx::mean(mx::square(a - b)) / mx::mean(mx::square(b));
  float rms = std::sqrt(diff.item<float>());
  std::cout << " relative-rms " << rms << std::endl;
  require(rms <= tol, "logit mismatch");
  return rms;
}
// Check every layer, not just a short generated prefix. Equal-shaped
// batches must not expose a neighbor's prompt, cache, or rejection path.
void identical(const State &a, const State &b, bool allow_draft_rounding = false) {
  require(a.pos == b.pos, "different committed length");
  std::vector<array> equal;
  auto check = [&](const array &x, const array &y) {
    require(x.shape() == y.shape() && x.dtype() == y.dtype(), "shape or dtype changed");
    equal.push_back(mx::array_equal(x, y));
  };
  check(*a.scores, *b.scores);
  check(*a.features, *b.features);
  auto caches = [&](const auto &x, const auto &y) {
    for (int i = 0; i < x.size(); ++i) {
      require(x[i].size() == y[i].size(), "cache plane count");
      for (int j = 0; j < x[i].size(); ++j)
        check(x[i][j], y[i][j]);
    }
  };
  caches(a.target, b.target);
  if (!allow_draft_rounding)
    caches(a.draft, b.draft);
  else {
    // When another owner rejects at a different position, the next FC
    // changes row count. Check normalized drift across all draft layers.
    Arrays errs, power;
    for (int i = 0; i < a.draft.size(); i++)
      for (int j = 0; j < a.draft[i].size(); j++) {
        auto u = mx::astype(a.draft[i][j], mx::float32), v = mx::astype(b.draft[i][j], mx::float32);
        errs.push_back(mx::sum(mx::square(u - v)));
        power.push_back(mx::sum(mx::square(u)));
      }
    auto rms = std::sqrt((mx::sum(mx::stack(errs)) / mx::sum(mx::stack(power))).item<float>());
    std::cout << "variable-length draft relative RMS " << rms << std::endl;
    require(rms < 0.005f, "draft drift under different FC shapes");
  }
  auto test = mx::stack(equal);
  if (!mx::all(test).item<bool>()) {
    for (int i = 0; i < equal.size(); ++i)
      if (!equal[i].item<bool>())
        std::cerr << " failed plane " << i;
    std::cerr << " position " << a.pos << std::endl;
    throw std::runtime_error("cross-request contamination");
  }
}
void isolation(Engine &model, const Tokens &fixed, const Tokens &neighbor, int neighbor_limit) {
  Sampling greedy{0, 1, 0, 42}, sample{1, .95, 64, 7};
  auto different = neighbor;
  for (size_t i = 1; i < different.size(); ++i)
    different[i] = i + 851;
  State a, b, x, y;
  std::vector<Prefill> pre{{&a, neighbor}, {&x, fixed}};
  std::vector<Decode> step;
  model.run(pre, step);
  pre = {{&b, different}, {&y, fixed}};
  model.run(pre, step);
  pre.clear();
  identical(x, y);
  require(!mx::array_equal(*a.scores, *b.scores).item<bool>(), "negative control");
  State saved = x;
  auto anchor = x.first(sample);
  auto left = a.first(greedy), right = b.first(greedy);
  for (int i = 0; i < 5; i++) {
    const int max_emit = i == 0 ? 1 : 8;
    step = {{&a, greedy, left, 7, {}, neighbor_limit}, {&x, sample, anchor, 7, {}, max_emit}};
    model.run(pre, step);
    auto expected = step[1].output;
    left = step[0].output.back();
    step = {{&b, greedy, right, 7, {}, neighbor_limit}, {&y, sample, anchor, 7, {}, max_emit}};
    model.run(pre, step);
    right = step[0].output.back();
    require(step[1].output == expected && expected.size() <= max_emit, "draws changed");
    anchor = expected.back();
    std::cout << "checking round " << i << " neighbor positions " << a.pos << " / " << b.pos
              << " owner " << x.pos << std::endl;
    identical(x, y, neighbor_limit > 1);
  }
  // Snapshots must survive mutations, including the uncommitted suffix.
  State replay, control;
  pre = {{&control, neighbor}, {&replay, fixed}};
  step.clear();
  model.run(pre, step);
  identical(saved, replay);
  pre.clear();
  step = {{&saved, sample, 42, 7}, {&saved, sample, 41, 7}};
  bool rejected = false;
  try {
    model.run(pre, step);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "duplicate owner accepted");
  std::cout << "PASS isolated prefill, sampling, rollback, snapshot and all cache planes"
            << std::endl;
}
// Model the worst case at the end of two long prefills. A single verification
// cannot consume all the saved feature rows. Each subgroup must see the same
// uncommitted anchor and have exactly the same result as its own verification.
static void draft_boundaries(Engine &model) {
  State a, b;
  Tokens prompt(513, 1735);
  prompt[0] = 200000;
  Sampling greedy{0, 1, 0, 42};
  model.prefill(a, prompt);
  require(a.pos == 513 && a.features && a.features->shape(0) == 513, "partial prompt taps");
  prompt.resize(512);
  prompt[23] = 12345;
  model.prefill(b, prompt);
  State left = a, right = b;
  std::vector<Prefill> empty;
  std::vector<Decode> both{{&a, greedy, a.first(greedy), 7}, {&b, greedy, b.first(greedy), 7}};
  auto calls = stats.draft_calls.load();
  model.run(empty, both);
  require(stats.draft_calls == calls + 2, "draft context budget");
  require(a.draft[0][0].shape(2) == 513 && b.draft[0][0].shape(2) == 512, "lost draft context");
  for (int i = 0; i < 2; ++i) {
    auto &s = i ? right : left;
    std::vector<Decode> single{{&s, greedy, s.first(greedy), 7}};
    model.run(empty, single);
    require(single[0].output == both[i].output, "verification split changed tokens");
    identical(i ? b : a, s);
  }
  auto before = a.features->shape(0);
  State c;
  std::vector<Prefill> mixed{{&c, {200000, 123, 456}}};
  std::vector<Decode> step{{&a, greedy, both[0].output.back(), 0}};
  model.run(mixed, step);
  require(a.features->shape(0) == before + 1, "mixed step consumed draft features early");
  std::cout << "PASS partial prefill, verification split and deferred mixed anchor" << std::endl;
}
int main(int argc, char **argv) {
  try {
    if (argc < 3)
      return 2;
    bool standalone = argc > 3 && std::string(argv[3]) == "--target";
    bool long_test = argc > 3 && std::string(argv[3]) == "--long";
    Engine model(argv[1], {argc > 4 && std::string(argv[4]) == "q4" ? KvFormat::Q4 : KvFormat::BF16,
                           !standalone});
    std::cout << "loaded" << std::endl;
    Sampling greedy{0, 1, 0, 42};
    Tokens a{200000, 200022, 1556, 200023, 954, 7963, 323, 11698, 373};
    Tokens b{200000, 200022, 1556, 200023, 11746,  1750,   290,   1660,
             4826,   7186,   4428, 26,     200008, 200022, 140680};
    if (long_test)
      a.insert(a.begin() + 4, 3020, 1735);
    State x, y;
    model.prefill(x, a);
    std::cout << "position " << x.pos << " France " << x.first(greedy) << std::endl;
    mx::save(std::string(argv[2]) + "/target.npy", *x.scores);
    mx::save(std::string(argv[2]) + "/embedded.npy", mx::astype(model.embed(a), mx::float32));
    if (standalone)
      return 0;
    State cold = x;
    model.prefill(y, b);
    State solo = y;
    uint32_t first = x.first(greedy), second = y.first(greedy);
    std::cout << "prime " << second << std::endl;
    State independent, other;
    std::vector<Prefill> prefix;
    std::vector<Decode> d;
    if (!long_test) {
      prefix = {{&independent, a}, {&other, b}};
      model.run(prefix, d);
      prefix.clear();
      compare(*independent.scores, *x.scores, .09f);
      compare(*other.scores, *y.scores, .09f);
      require(first == independent.first(greedy) && second == other.first(greedy),
              "batch isolation");
    }
    Tokens generated;
    for (int i = 0; i < 5; ++i) {
      d = {{&x, greedy, first, 7}, {&y, greedy, second, 7}};
      model.run(prefix, d);
      std::cout << "round " << i << " positions " << x.pos << " " << y.pos << " outputs";
      for (auto &step : d) {
        std::cout << " /";
        for (auto t : step.output)
          std::cout << " " << t;
      }
      std::cout << std::endl;
      first = d[0].output.back();
      second = d[1].output.back();
      generated.insert(generated.end(), d[1].output.begin(), d[1].output.end());
      require(y.pos == b.size() + generated.size(), "uncommitted suffix");
    }
    std::cout << "accepted " << stats.accepted << "/" << stats.proposed << std::endl;
    auto t = solo.first(greedy);
    int same = 0;
    for (auto expected : generated) {
      model.prefill(solo, {t});
      t = solo.first(greedy);
      if (expected != t) {
        std::cout << "different greedy token at " << same << " target " << t << " draft-verified "
                  << expected << std::endl;
        break;
      }
      if (++same == 20)
        break;
    }
    std::cout << "solo matches " << same << std::endl;
    // Different projection row counts and attention dispatches can
    // change greedy continuations. Exact isolation is checked separately.
    require(!generated.empty() && same >= 2, "early divergence from one-row decode");
    if (!long_test) {
      State mixed;
      prefix = {{&mixed, b}};
      d = {{&cold, greedy, cold.first(greedy), 7}};
      model.run(prefix, d);
      compare(*mixed.scores, *other.scores, .09f);
      require(mixed.first(greedy) == other.first(greedy), "mixed batch");
      require(cold.pos == a.size() + d[0].output.size(), "COW/rollback");
    }
    std::cout << "linear " << dispatch.linear << " fallback " << dispatch.fallback << " attention "
              << dispatch.attention << " sdpa " << dispatch.sdpa << " fused " << stats.fused_steps
              << " sdpa " << stats.fused_sdpa << " draft " << stats.fused_draft_calls << std::endl;
    require(stats.fused_draft_calls == 5 && stats.fused_steps >= 5, "not batching");
    if (!long_test) {
      isolation(model, b, a, 1);
      isolation(model, b, a, 2);
      draft_boundaries(model);
    }
    std::cout << "PASS" << std::endl;
  } catch (const std::exception &e) {
    std::cerr << "FAILED " << e.what() << std::endl;
    return 1;
  }
}
