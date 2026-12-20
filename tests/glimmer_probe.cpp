// Run token-level tests without the HTTP frontend. Input is JSONL from
// glimmer_verify.py. Output contains only mismatch counts, never text.
#include "engine.h"
#include "json.hpp"
#include <iostream>

using namespace glimmer;
using Json = nlohmann::ordered_json;
int main(int argc, char **argv) {
  if (argc < 2)
    return 2;
  try {
    KvFormat storage = KvFormat::BF16;
    bool plain = false, disable = false;
    for (int i = 2; i < argc; i++) {
      auto arg = std::string(argv[i]);
      if (arg == "--q4")
        storage = KvFormat::Q4;
      else if (arg == "--q4-1")
        storage = KvFormat::Q4_1;
      else if (arg == "--no-dflash")
        plain = true;
      else if (arg == "--no-helion")
        disable = true;
      else
        return 2;
    }
    dispatch.helion = dispatch.attention_enabled = !disable;
    Engine engine(argv[1], {storage, !plain});
    std::string line;
    while (std::getline(std::cin, line)) {
      auto row = Json::parse(line);
      auto ids = row.at("ids").get<Tokens>(), expected = row.at("expected").get<Tokens>();
      const auto &cfg = row.at("policy");
      Sampling p{cfg.at("temperature").get<double>(), cfg.at("top_p").get<double>(),
                 cfg.at("top_k").get<int>(), cfg.at("seed").get<uint64_t>()};
      State s;
      engine.prefill(s, ids, row.value("concurrency", 4));
      Tokens actual{s.first(p)};
      uint64_t before = stats.accepted;
      int rounds = 0;
      int limit = row.at("limit").get<int>();
      while (actual.size() < limit && !is_eos(actual.back())) {
        std::vector<Prefill> empty;
        std::vector<Decode> steps{
            {&s, p, actual.back(), plain ? 0 : 7, {}, int(limit - actual.size())}};
        engine.run(empty, steps);
        ++rounds;
        actual.insert(actual.end(), steps.front().output.begin(), steps.front().output.end());
      }
      if (is_eos(actual.back()))
        actual.pop_back();
      size_t equal = 0;
      while (equal < expected.size() && equal < actual.size() && actual[equal] == expected[equal])
        ++equal;
      std::cout << Json{{"case", row.at("case")},
                        {"prompt", ids.size()},
                        {"expected", expected.size()},
                        {"same_prefix", equal},
                        {"actual", actual.size()},
                        {"exact", actual == expected},
                        {"accepted", stats.accepted - before},
                        {"rounds", rounds}}
                       .dump()
                << std::endl;
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
