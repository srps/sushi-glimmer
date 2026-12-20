#pragma once
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>
namespace glimmer {
struct Pixels {
  std::vector<uint8_t> rgb, second;
  int width, height;
  double timestamp;
  int count() const {
    return (width / (second.empty() ? 28 : 56)) * (height / (second.empty() ? 28 : 56));
  }
};
std::vector<Pixels> decode_media(const std::string &uri, bool video,
                                 const std::atomic<bool> &cancelled);
} // namespace glimmer
