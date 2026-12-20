#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#include "media.h"
#include "muse_glimmer_video.h"
#include <memory>
#include <stdexcept>

namespace glimmer {
using namespace executorch::extension::llm;
namespace vision = executorch::examples::muse_glimmer_vision;
namespace {
template <typename T, auto Free> struct Ref {
  T value;
  ~Ref() {
    if (value)
      Free(value);
  }
  operator T() const { return value; }
};
Pixels image(NSData *data) {
  Ref<CGImageSourceRef, CFRelease> source{
      CGImageSourceCreateWithData((__bridge CFDataRef)data, nullptr)};
  if (!source.value || !CGImageSourceGetCount(source))
    throw std::invalid_argument("Expected a supported image");
  NSDictionary *metadata = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(source, 0, nullptr));
  int w = [metadata[(__bridge NSString *)kCGImagePropertyPixelWidth] intValue];
  int h = [metadata[(__bridge NSString *)kCGImagePropertyPixelHeight] intValue];
  if (w < 1 || h < 1 || w > 32768 || h > 32768 || int64_t(w) * h > 16777216)
    throw std::invalid_argument("Image exceeds pixel limit");
  NSDictionary *opts = @{
    (__bridge NSString *)kCGImageSourceCreateThumbnailFromImageAlways : @YES,
    (__bridge NSString *)kCGImageSourceCreateThumbnailWithTransform : @YES,
    (__bridge NSString *)kCGImageSourceThumbnailMaxPixelSize : @(std::max(w, h))
  };
  Ref<CGImageRef, CGImageRelease> im{
      CGImageSourceCreateThumbnailAtIndex(source, 0, (__bridge CFDictionaryRef)opts)};
  if (!im.value)
    throw std::invalid_argument("Image could not be decoded");
  w = int(CGImageGetWidth(im));
  h = int(CGImageGetHeight(im));
  if (!w || !h || int64_t(w) * h > 16777216)
    throw std::invalid_argument("Invalid image dimensions");
  std::vector<uint8_t> rgba(w * h * 4);
  Ref<CGColorSpaceRef, CGColorSpaceRelease> cs{CGColorSpaceCreateWithName(kCGColorSpaceSRGB)};
  Ref<CGContextRef, CGContextRelease> ctx{CGBitmapContextCreate(
      rgba.data(), w, h, 8, w * 4, cs,
      uint32_t(kCGImageAlphaPremultipliedLast) | uint32_t(kCGBitmapByteOrder32Big))};
  if (!ctx.value)
    throw std::invalid_argument("Image bitmap unavailable");
  CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), im);
  std::vector<uint8_t> rgb(w * h * 3);
  for (int i = 0; i < w * h; i++) {
    int a = rgba[i * 4 + 3];
    for (int c = 0; c < 3; c++)
      rgb[i * 3 + c] = a ? std::min(255, (int(rgba[i * 4 + c]) * 255 + a / 2) / a) : 0;
  }
  auto g = muse_glimmer_image_grid(w, h, 4096, false);
  if (!g.value)
    throw std::invalid_argument("Invalid vision grid");
  int width = g.value->width, height = g.value->height;
  if (w != width || h != height)
    rgb = vision::resize_rgb_lanczos(rgb.data(), w, h, width, height);
  return {std::move(rgb), {}, width, height, 0};
}
} // namespace
std::vector<Pixels> decode_media(const std::string &uri, bool video,
                                 const std::atomic<bool> &cancelled) {
  @autoreleasepool {
    auto mark = uri.find(";base64,");
    if (mark == std::string::npos || mark > 96 ||
        !uri.starts_with(video ? "data:video/mp4;" : "data:image/") || uri.size() > 28 * 1024 * 1024)
      throw std::invalid_argument("Expected an inline base64 image or MP4");
    NSData *text = [NSData dataWithBytes:uri.data() + mark + 8 length:uri.size() - mark - 8];
    NSData *data = [[NSData alloc] initWithBase64EncodedData:text options:0];
    if (!data || data.length == 0 || data.length > 20 * 1024 * 1024)
      throw std::invalid_argument("Invalid base64 or media size");
    std::vector<Pixels> result;
    if (!video) {
      result.push_back(image(data));
      return result;
    }
    auto *p = static_cast<const uint8_t *>(data.bytes);
    MuseGlimmerImageLimits limits;
    auto payload = decode_muse_glimmer_video(std::vector<uint8_t>(p, p + data.length), limits, 256,
                                             16777216, [&] { return cancelled.load(); });
    if (!payload.value || payload.value->empty())
      throw std::invalid_argument("Invalid MP4 or video decode limit exceeded");
    for (auto &pair : *payload.value) {
      auto &f = pair.frames;
      result.push_back(
          {std::move(f.rgb), std::move(f.second_frame), f.width, f.height, pair.timestamp});
    }
    return result;
  }
}
} // namespace glimmer
