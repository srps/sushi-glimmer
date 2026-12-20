#pragma once
#include "MLXInterpreter.h"
#include "MLXBatchedCache.h"
#include "json.hpp"
#include <cstring>
#include <fstream>
#include <iostream>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
using namespace executorch::backends::mlx;
using namespace mlx::core;
using Json = nlohmann::json;
using Arrays = std::vector<array>;
struct Graph {
  MLXProgram p;
  ConstantData weights;
  MutableBufferData mut;
  ExecutionState st;
  Interpreter cpu;
  Graph(const char *data, int a, Json &offsets, MLXBatchedCache *c) {
    // prepare.py checks the complete PTE digest before these offsets are used.
    uint64_t length;
    std::memcpy(&length, data + a + 8, sizeof(length));
    p = loader::load_program(reinterpret_cast<const uint8_t *>(data + a), length);
    std::unordered_map<uint32_t, std::string> names;
    for (auto &n : p.named_slots)
      names[n.slot.idx] = n.name;
    std::cerr << "graph a=" << a << " inputs=" << p.input_map.size()
              << " nconst=" << p.num_constant_tensors << " outputs=" << p.output_map.size()
              << std::endl;
    for (int i = 0; i < p.num_constant_tensors; ++i) {
      auto key = names.at(i);
      auto &meta = *p.tensor_meta[i];
      auto shape = to_shape(meta.shape);
      auto type = resolve_dtype(meta.scalar_type);
      auto x = offsets.at(key);
      auto value = array((void *)(data + x.at(0).get<size_t>()), shape, type, [](void *) {});
      if (value.nbytes() != x.at(1).get<size_t>())
        throw std::runtime_error(key);
      weights.add(std::move(value));
    }
    eval(weights.tensors);
    st.bind(p, weights, mut);
    if (c) {
      st.cache = c;
      ops::bind_cache_kernels(st, c, cache_kernel_sets(), "Apple M5 Max");
    }
    if (p.init_chain_idx >= 0) {
      st.is_init_chain = true;
      cpu.run_chain(p, p.init_chain_idx, st, {});
      st.is_init_chain = false;
    }
  }
  Arrays run(Arrays xs) {
    st.reset();
    for (int i = 0; i < p.input_map.size(); i++) {
      auto slot = p.input_map.at(i);
      st.set_tensor(Tid{slot.idx}, xs.at(i));
    }
    cpu.run(p, st, {});
    Arrays ys;
    for (auto &slot : p.output_map)
      ys.push_back(st.const_tensor_ref(Tid{slot.idx}));
    eval(ys);
    return ys;
  }
};
