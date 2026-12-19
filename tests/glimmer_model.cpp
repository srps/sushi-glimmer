// Run on Apple Silicon with the same libmlx as Sushi.
#include "../src/glimmer/model.cpp"
#include <cassert>
#include <iostream>

int main(int argc, char **argv) {
  random::seed(42);
  constexpr int rows = 256, cols = 512;
  auto bytes =
      astype(reshape(arange(rows * cols / 2), {rows, cols / 2}), uint8);
  auto s =
      astype(reshape(arange(1, rows * 2 + 1), {rows, 2}) / 1024.f, float16);
  auto offsets = full({rows, 2}, -7.25f, float16);
  auto projection = pack(bytes, s, offsets, rows, cols);
  // Independent scalar formula, using both low and high nibbles across groups.
  auto dense = astype(
      dequantize(projection.w, projection.scales, projection.biases, 64, 4),
      float32);
  eval(dense);
  for (int i = 0; i < rows * cols; i++) {
    const int code = (i / 2 >> (4 * (i % 2))) & 15;
    const float expected = (code - 7.25f) * (i / 256 + 1) / 1024.f;
    assert(std::abs(dense.data<float>()[i] - expected) < 0.005f);
  }
  auto x = ones({1, 1, cols}, float16);
  assert(allclose(astype(projection(x), float32), sum(dense, 1), 0.002f, 0.2f)
             .item<bool>());
  bool rejected = false;
  try {
    pack(bytes, s, offsets, rows, cols * 2);
  } catch (const std::runtime_error &) {
    rejected = true;
  }
  assert(rejected);
  for (bool local : {true, false}) {
    Cache c;
    int offset = 0;
    for (int n : {512, 512, 512, 512, 1, 1, 1}) {
      auto k = broadcast_to(reshape(arange(offset, offset + n), {1, 1, n, 1}),
                            {1, 2, n, width});
      auto v = k + 3;
      c.append(k, v, local);
      offset += n;
      auto sample =
          sort(reshape(slice(k, {0, 0, 0, 0}, {1, 1, k.shape(2), 1}), {-1}));
      assert(
          array_equal(sample,
                      arange(local ? std::max(0, offset - window) : 0, offset))
              .item<bool>());
      assert(array_equal(v, k + 3).item<bool>());
    }
  }
  auto q = ones({1, 32, 2, 128}, float16);
  auto k = ones({1, 2, 2049, 128}, float16);
  auto cols_ = arange(2049);
  auto rows_ = expand_dims(arange(2047, 2049), 1);
  auto mask = logical_and(cols_ <= rows_, cols_ > rows_ - 2048);
  auto attn = fast::scaled_dot_product_attention(q, k, k, 0.1f, "array", mask);
  assert(allclose(attn, q, 0.01f).item<bool>());
  if (argc == 2) {
    auto w = load_safetensors(argv[1]).first;
    for (int layer : {50, 51}) {
      Block b(w, "model.language_model.layers." + std::to_string(layer) + ".");
      auto input = astype(random::normal({1, 32, hidden}), float16);
      Cache full, step;
      bool local = layer % 4 != 3;
      auto y = b.forward(input, full, 0, local);
      auto p =
          b.forward(slice(input, {0, 0, 0}, {1, 31, hidden}), step, 0, local);
      eval(p);
      auto z =
          b.forward(slice(input, {0, 31, 0}, {1, 32, hidden}), step, 31, local);
      auto ref = slice(y, {0, 31, 0}, {1, 32, hidden});
      auto diff =
          mean(abs(astype(ref, float32) - astype(z, float32))).item<float>();
      std::cout << "Layer " << layer
                << " decode vs prefill mean absolute error " << diff
                << std::endl;
      assert(diff < 0.02f);
    }
  }
  std::cout << "PASS packed INT4, GPU projection, cache rollover, masked GQA\n";
}
