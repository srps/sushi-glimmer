#include "graph.h"
#include "rounds.h"

// Drive the released embedding, target and DFlash2 graphs. This oracle
// shares the fixed arrival list with the native probe, but all state,
// proposal selection, greedy draws and cache rewinds are independent.
struct Released {
  MLXBatchedCache &cache;
  MLXBatchedCache &drafts;
  Graph &embed;
  Graph &target;
  Graph &draft;
  int sid[4], did[4], pos[4] = {0};
  std::optional<array> hidden[4];
  Released(MLXBatchedCache &c, MLXBatchedCache &dc, Graph &e, Graph &t, Graph &d)
      : cache(c), drafts(dc), embed(e), target(t), draft(d) {
    for (int i = 0; i < 4; ++i) {
      sid[i] = cache.seq_new().value();
      did[i] = drafts.seq_new().value();
    }
  }
  void forward(const Lanes &owners, const Parts &inputs, Parts &output, bool verify) {
    std::vector<int64_t> ids, positions, select;
    std::vector<int32_t> seq;
    for (size_t i = 0; i < owners.size(); i++) {
      int j = owners[i];
      int at = pos[j];
      for (auto id : inputs[i]) {
        seq.push_back(sid[j]);
        positions.push_back(at++);
        ids.push_back(id);
        if (verify)
          select.push_back(ids.size() - 1);
      }
      if (!verify)
        select.push_back(ids.size() - 1);
    }
    if (!cache.declare_step(seq))
      throw std::runtime_error("bad target step");
    int n = ids.size();
    auto x = embed.run({array(ids.begin(), {1, n}, int64)})[0];
    auto out = target.run({x, array(positions.begin(), {n}, int64),
                           array(select.begin(), {int(select.size())}, int64)});
    const float *scores = out.at(0).data<float>();

    int offset = 0, row = 0;
    for (size_t i = 0; i < owners.size(); i++) {
      int j = owners[i], width = inputs[i].size();
      Ids answer;
      for (int k = 0; k < (verify ? width : 1); k++) {
        const float *p = scores + (row + k) * 202048;
        auto t = uint32_t(std::max_element(p, p + 202048) - p);
        answer.push_back(t);
        if (k + 1 == width || t != inputs[i][k + 1])
          break;
      }
      row += verify ? width : 1;
      int commit = verify ? answer.size() : width;
      pos[j] += commit;
      if (commit != width && !cache.rewind(sid[j], pos[j]))
        throw std::runtime_error("rewind failed");
      auto part = slice(out.at(1), {0, offset, 0}, {1, offset + commit, out.at(1).shape(2)});
      if (hidden[j])
        part = concatenate({*hidden[j], part}, 1);
      hidden[j] = contiguous(part);
      eval(*hidden[j]);
      output.push_back(answer);
      offset += width;
    }
  }
  void prefill(const Lanes &owners, const Parts &inputs, Parts &output) {
    forward(owners, inputs, output, false);
  }
  void verify(const Lanes &owners, const Parts &input, Parts &block, Parts &output) {
    int b = owners.size();
    std::vector<int64_t> tokens(b * 16, 201818), positions, order;
    std::vector<int32_t> seq;
    std::vector<array> taps;
    std::vector<int> counts;
    for (int i = 0; i < b; i++) {
      int j = owners[i], count = hidden[j]->shape(1);
      counts.push_back(count);
      auto anchor = input[i].front();
      tokens[i * 16] = anchor;
      seq.insert(seq.end(), count + 16, did[j]);
      taps.push_back(*hidden[j]);
      hidden[j].reset();
      for (int p = pos[j] - count; p < pos[j]; p++)
        positions.push_back(p);
    }
    int c = positions.size(), offset = 0;
    for (int i = 0; i < b; i++) {
      for (int k = 0; k < counts[i]; k++)
        order.push_back(offset++);
      for (int k = 0; k < 16; k++) {
        positions.push_back(pos[owners[i]] + k);
        order.push_back(c + 16 * i + k);
      }
    }
    if (!drafts.declare_step(seq))
      throw std::runtime_error("draft step");
    auto result = draft.run({array(tokens.begin(), {b, 16}, int64), concatenate(taps, 1),
                             array(positions.begin(), {c + b * 16}, int64),
                             array(order.begin(), {c + b * 16}, int64), arange(1, 8, int64)});
    for (int i = 0; i < b; i++) {
      Ids ids = input[i];
      int prev = 0;
      auto top = result[0].data<int64_t>() + 7 * 16 * i;
      auto scores = result[1].data<float>() + 7 * 256 * i;
      for (int k = 0; k < 7; k++) {
        auto row = scores + 256 * k + 16 * prev;
        prev = int(std::max_element(row, row + 16) - row);
        ids.push_back(top[k * 16 + prev]);
      }
      block.push_back(ids);
    }
    forward(owners, block, output, true);
  }
};
int main(int argc, char **argv) {
  int fd = open(argv[1], O_RDONLY);
  if (fd < 0)
    return 2;
  auto size = lseek(fd, 0, SEEK_END);
  auto data = (const char *)mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (data == MAP_FAILED || cache_kernel_sets().empty())
    return 3;
  std::ifstream is("index.json");
  auto index = Json::parse(is);
  using K = cache::LayerPolicy::Kind;
  cache::CacheGeometry g, dg;
  for (int i = 0; i < 52; i++)
    g.layers.push_back({{i % 4 == 3 ? K::Flat : K::Ring, i % 4 == 3 ? 0 : 2048}, 2, 128});
  for (int i = 0; i < 5; i++)
    dg.layers.push_back({{K::Ring, 2048}, 8, 128});
  dg.dflash_block_size = 16;
  cache::CacheConfig cfg;
  cfg.capacity = 131072;
  cfg.max_write = 528;
  cfg.kv_dtype = 15;
  MLXBatchedCache cache(g, cfg);
  cfg.max_write = 1024;
  MLXBatchedCache drafts(dg, cfg);
  Graph embed(data, 2857472, index, nullptr);
  Graph target(data, 2858752, index, &cache);
  Graph draft(data, 190080, index, &drafts);
  Released model(cache, drafts, embed, target, draft);
  JSON req;
  std::cin >> req;
  run_schedule(model, req);
}
