#include "graph.h"
int main(int argc, char **argv) {
  try {
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0)
      return 2;
    auto size = lseek(fd, 0, SEEK_END);
    auto data = (const char *)mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (data == MAP_FAILED)
      return 3;
    if (cache_kernel_sets().empty())
      throw std::runtime_error("Missing cache registry");
    std::ifstream is("index.json");
    auto index = Json::parse(is);
    cache::CacheGeometry g;
    using K = cache::LayerPolicy::Kind;
    for (int i = 0; i < 52; i++)
      g.layers.push_back({{i % 4 == 3 ? K::Flat : K::Ring, i % 4 == 3 ? 0 : 2048}, 2, 128});
    cache::CacheConfig cfg;
    cfg.capacity = 131072;
    cfg.max_write = 528;
    cfg.kv_dtype = 15;
    if (!getenv("FLOAT_CACHE"))
      cfg.layer_storage = cache::full_attention_storage(g, cache::KVStorage::Q4_GS32_ZPF16);
    MLXBatchedCache cache(g, cfg);
    Graph embed(data, 2857472, index, nullptr);
    Graph target(data, 2858752, index, &cache);

    std::string line;
    int state[4] = {0}, sid[4];
    for (auto &s : sid)
      s = cache.seq_new().value();
    int tick = 0;
    while (std::getline(std::cin, line)) {
      auto rows = Json::parse(line).get<std::vector<std::vector<int64_t>>>();
      std::vector<int64_t> ids, pos, select;
      std::vector<int32_t> owners;
      for (int i = 0; i < rows.size(); i++) {
        for (auto token : rows[i]) {
          ids.push_back(token);
          pos.push_back(state[i]++);
          owners.push_back(sid[i]);
        }
        select.push_back(ids.size() - 1);
      }
      if (!cache.declare_step(owners))
        throw std::runtime_error("declare_step");
      auto n = int(ids.size());
      auto x = embed.run({array(ids.begin(), {1, n}, int64)})[0];
      auto output = target.run(
          {x, array(pos.begin(), {n}, int64), array(select.begin(), {int(select.size())}, int64)});
      std::string dir = std::string(argv[2]) + "/" + std::to_string(tick++);
      save(dir + "-meta-scores.npy", output[0]);
      save(dir + "-meta-features.npy", astype(output[1], float32));
      std::cout << "Saved " << dir << " n=" << n << std::endl;
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
