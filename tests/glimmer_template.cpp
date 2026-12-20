#include "protocol.h"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  auto cases = glimmer::Json::parse(std::ifstream(argv[1]));
  int failures = 0;
  for (auto &c : cases) {
    auto next = glimmer::render(c.at("body"), false).text;
    auto expected = c.at("rendered").get<std::string>();
    if (next != expected) {
      auto mismatch = std::mismatch(next.begin(), next.end(), expected.begin(), expected.end());
      std::cout << "FAIL " << c.at("name") << " byte " << mismatch.first - next.begin() << " "
                << glimmer::Json(next.substr(mismatch.first - next.begin(), 70)) << " vs "
                << glimmer::Json(expected.substr(mismatch.second - expected.begin(), 70)) << std::endl;
      ++failures;
    } else
      std::cout << "PASS " << c.at("name") << " bytes=" << next.size() << std::endl;
  }
  return failures ? 1 : 0;
}
