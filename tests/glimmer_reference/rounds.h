// A fixed schedule. Prompt ids come from the released Hugging Face renderer.
// Match the 512-row budget, the first sampled anchor and a 7-proposal round.
#include "json.hpp"
#include <algorithm>
#include <vector>
#include <iostream>
using JSON = nlohmann::json;
using Ids = std::vector<uint32_t>;
using Lanes = std::vector<int>;
using Parts = std::vector<Ids>;

template <class Runner> void run_schedule(Runner &model, JSON request) {
  auto prompts = request.at("prompts").get<Parts>();
  const int count = prompts.size(), limit = request.at("limit");
  Lanes order = request.at("order").get<Lanes>();
  auto arrivals = request.at("arrivals").get<Lanes>();
  auto sorted = order;
  std::sort(sorted.begin(), sorted.end());
  if (count < 1 || count > 4 || int(sorted.size()) != count || int(arrivals.size()) != count ||
      !std::is_sorted(arrivals.begin(), arrivals.end()) || arrivals.front() != 0)
    throw std::runtime_error("invalid schedule");
  for (int i = 0; i < count; ++i)
    if (sorted[i] != i)
      throw std::runtime_error("invalid owner");
  Parts answers(count);
  auto verify = [&](const Lanes &ids) {
    Parts input;
    for (int j : ids)
      input.push_back({answers[j].back()});
    Parts block, output;
    model.verify(ids, input, block, output);
    std::cout
        << JSON{{"stage", "verify"}, {"owners", ids}, {"blocks", block}, {"emitted", output}}.dump()
        << std::endl;
    int i = 0;
    for (int j : ids) {
      if (output.at(i).empty())
        throw std::runtime_error("Empty prediction");
      answers[j].insert(answers[j].end(), output[i].begin(), output[i].end());
      ++i;
    }
  };
  for (int tick = 0; tick < limit; ++tick) {
    Lanes active;
    for (int i = 0; i < count && arrivals[i] <= tick; ++i) {
      int j = order[i];
      if (answers[j].size() < limit)
        active.push_back(j);
    }
    if (active.empty())
      break;
    if (std::find(arrivals.begin(), arrivals.end(), tick) != arrivals.end()) {
      Parts input, output;
      for (int j : active)
        input.push_back(answers[j].empty() ? prompts[j] : Ids{answers[j].back()});
      model.prefill(active, input, output);
      std::cout << JSON{{"stage", "prefill"}, {"owners", active}, {"emitted", output}}.dump()
                << std::endl;
      int i = 0;
      for (int j : active)
        answers[j].push_back(output.at(i++).at(0));
    }
    verify(active);
  }
  for (auto &v : answers) {
    if (v.size() < limit)
      throw std::runtime_error("incomplete");
    v.resize(limit);
  }
  std::cout << JSON{{"stage", "end"}, {"ids", answers}}.dump() << std::endl;
}
