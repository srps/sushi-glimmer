#include "engine.h"
#include "json.hpp"
#include <iostream>
using namespace glimmer;
int main(int argc, char **argv) {
  Engine model(argv[1], {getenv("FLOAT_CACHE") ? KvFormat::BF16 : KvFormat::Q4, true});
  std::string line;
  State state[4];
  int tick = 0;
  while (std::getline(std::cin, line)) {
    auto segments = nlohmann::json::parse(line).get<std::vector<Tokens>>();
    std::vector<Prefill> pp;
    std::vector<Decode> dd;
    // Keep the first eight steps as fixed, teacher-forced segments.
    // Subsequent steps pass the trailing anchors through the live decode path.
    for (int i = 0; i < 4; i++) {
      if (tick >= 8 && segments[i].size() == 1)
        dd.push_back({&state[i], {0, 1, 0, 42}, segments[i][0], 0, {}});
      else {
        if (!dd.empty())
          throw std::runtime_error("prompt after decode");
        pp.push_back({&state[i], segments[i]});
      }
    }
    model.run(pp, dd);
    Arrays logits, taps;
    for (int i = 0; i < 4; ++i) {
      auto &s = state[i];
      int n = int(segments[i].size());
      logits.push_back(*s.scores);
      taps.push_back(rows(*s.features, s.features->shape(0) - n, n));
    }
    std::string dir = std::string(argv[2]) + "/" + std::to_string(tick++);
    mx::save(dir + "-sushi-scores.npy", cat(logits));
    mx::save(dir + "-sushi-features.npy", mx::astype(cat(taps), mx::float32));
  }
  std::cout << "ticks " << tick << " mixed " << stats.mixed_steps.load() << " fused "
            << stats.fused_steps.load() << " grouped " << stats.fused_sdpa.load() << " compressed "
            << dispatch.compressed.load() << std::endl;
  return stats.mixed_steps.load() == 0;
}
