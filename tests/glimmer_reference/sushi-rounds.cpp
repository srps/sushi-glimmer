#include "engine.h"
#include "rounds.h"
using namespace glimmer;

struct Native {
  Engine model;
  Draft preview;
  State state[4];
  Sampling policy{0, 1, 0, 42};
  Native(std::string dir) : model(dir), preview(dir + "-assistant/model.safetensors") {}
  void prefill(const Lanes &ids, const Parts &input, Parts &output) {
    std::vector<Prefill> p;
    std::vector<Decode> d;
    for (size_t i = 0; i < ids.size(); ++i) {
      auto &s = state[ids[i]];
      if (input[i].size() == 1)
        d.push_back({&s, policy, input[i].front(), 0, {}});
      else
        p.push_back({&s, input[i]});
    }
    model.run(p, d);
    for (int j : ids)
      output.push_back({state[j].first(policy)});
  }
  void verify(const Lanes &ids, const Parts &input, Parts &block, Parts &output) {
    std::vector<Prefill> p;
    std::vector<Decode> d;
    std::vector<State> copy;
    copy.reserve(ids.size());
    std::vector<State *> owners;
    std::vector<Decode> rows;
    for (size_t i = 0; i < ids.size(); ++i) {
      auto &s = state[ids[i]];
      d.push_back({&s, policy, input[i].front(), 7, {}});
      copy.push_back(s);
      owners.push_back(&copy.back());
      rows.push_back({owners.back(), policy, input[i].front(), 7, {}});
    }
    // Get the proposed blocks for the assertions on a copy of the cache.
    // The actual engine still has to propose, verify and commit its own.
    preview.context(owners);
    block = preview.propose(model, rows);
    model.run(p, d);
    for (auto &e : d)
      output.push_back(e.output);
  }
};
int main(int argc, char **argv) {
  Native engine(argv[1]);
  JSON request;
  std::cin >> request;
  run_schedule(engine, request);
}
