// Save the last prefill and first cached decode logits for an independent check.
#include "../src/glimmer/model.cpp"
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 3 || glimmer_load(argv[1])) return 1;
  std::vector<uint32_t> ids;
  uint32_t id;
  while (std::cin >> id) ids.push_back(id);
  if (ids.size() < 2) return 2;
  model->caches.resize(52);
  auto prompt = model->logits(ids.data(), ids.size() - 1);
  eval(prompt);
  auto step = model->logits(&ids.back(), 1);
  auto output = stack({prompt, step});
  eval(output);
  save(argv[2], output);
}
