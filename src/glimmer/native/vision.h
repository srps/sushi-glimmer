#pragma once
#include "engine.h"
#include "media.h"

namespace glimmer {
class Vision {
  Weights w;
  std::vector<float> positions;
  array project(const array &x, const std::string &key) const;
  array ln(const array &x, const std::string &key) const;

public:
  explicit Vision(const std::string &root);
  array encode(const Pixels &image) const;
};
} // namespace glimmer
