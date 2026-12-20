#pragma once
// Minimal value types used by the pinned AVFoundation decoder. No serialized
// graph runtime or ExecuTorch tensor ABI is needed by this adapter.
#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>
#include "preprocess.h"

namespace executorch::runtime {
enum class Error { Ok, InvalidExternalData, AccessFailed, OutOfResources, InvalidArgument };
template <class T> struct Result {
  std::optional<T> value;
  Error error;
  Result(Error e) : error(e) {}
  Result(T data) : value(std::move(data)), error(Error::Ok) {}
};
} // namespace executorch::runtime
#define ET_CHECK_OK_OR_RETURN_ERROR(expr)                                                              \
  do {                                                                                                 \
    auto e = (expr);                                                                                   \
    if (e != ::executorch::runtime::Error::Ok)                                                         \
      return e;                                                                                        \
  } while (false)
#define ET_ASSIGN_OR_RETURN(name, expr)                                                                \
  auto name##_value = (expr);                                                                          \
  if (!name##_value.value)                                                                             \
    return name##_value.error;                                                                         \
  auto name = *name##_value.value

namespace executorch::extension::llm {
struct MuseGlimmerRGBImage {
  std::vector<uint8_t> rgb;
  int32_t width = 0, height = 0;
  std::vector<uint8_t> second_frame;
};
struct MuseGlimmerImageLimits {
  size_t max_encoded_bytes = 20 * 1024 * 1024;
  int32_t max_image_dimension = 32768;
  int64_t max_image_pixels = 96 * 1024 * 1024;
};
struct MuseGlimmerImageGrid {
  int32_t height = 0, width = 0;
  int64_t soft_tokens = 0;
};
inline runtime::Result<MuseGlimmerImageGrid> muse_glimmer_image_grid(int w, int h, int64_t limit,
                                                                     bool video) {
  if (w <= 0 || h <= 0 || limit <= 0)
    return runtime::Error::InvalidArgument;
  MuseGlimmerImageGrid g;
  int cell = video ? 56 : 28;
  examples::muse_glimmer_vision::compute_grid_size(w, h, g.height, g.width, limit, cell);
  g.soft_tokens = int64_t(g.height / cell) * (g.width / cell);
  if (g.soft_tokens <= 0 || g.soft_tokens > limit)
    return runtime::Error::InvalidArgument;
  return g;
}
} // namespace executorch::extension::llm
