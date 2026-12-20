#include "media.h"
#include "vision.h"
#include <iostream>
#include <fstream>
int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  try {
    glimmer::Vision model(argv[1]);
    std::atomic<bool> stop{false};
    std::ifstream file(argv[2]);
    std::string input;
    while (std::getline(file, input)) {
      bool video = input.starts_with("data:video/");
      auto data = glimmer::decode_media(input, video, stop);
      std::cout << "Decoded " << data.size() << " pairs" << std::endl;
      for (auto &im : data) {
        auto result = model.encode(im);
        std::cout << "Grid " << im.width << "x" << im.height << " -> " << result.shape(0) << " tokens"
                  << std::endl;
        mlx::core::save(std::string(argv[3]) + (video ? "/video.npy" : "/image.npy"),
                        mlx::core::astype(result, mlx::core::float32));
      }
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
