#pragma once
#include "engine.h"
#include "json.hpp"
#include "media.h"
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace glimmer {
using Json = nlohmann::ordered_json;
using std::string;
using std::string_view;
constexpr auto model_id = "glimmer_1_5";
struct Config {
  string path;
  EngineOptions engine;
  int concurrency = 4, context = default_context, proposals = 7, default_limit = 16384, prefixes = 8;
  bool every = true, vision = true;
  int batch_delay_us = 1000;
  size_t cache_bytes = size_t(8) << 30;
};
struct Codec {
  using Sink = void (*)(void *, const uint32_t *, size_t);
  using Encode = bool (*)(const void *, const char *, size_t, void *, Sink);
  using Decode = size_t (*)(const void *, uint32_t, char *, size_t);
  const void *tok;
  Encode encode;
  Decode decode;
  Tokens tokenize(string_view text) const;
  string piece(uint32_t token) const;
};
struct Media {
  size_t start;
  Pixels pixels;
};
struct Prompt {
  string text;
  std::vector<std::pair<bool, string>> uris;
  Json tools = Json::object();
};
struct Request {
  string id, session;
  Sampling policy;
  Tokens ids;
  std::vector<Media> media;
  Json tools;
  std::vector<string> stops;
  int limit = 0;
  bool stream = false, usage = false, reasoning = true, ignore_eos = false;
};
struct Usage {
  int prompt = 0, cached = 0, completion = 0, reasoning = 0, rounds = 0;
  Json json() const;
};
struct ApiError : std::runtime_error {
  int status;
  string code;
  ApiError(string message, int status = 400, string code = "invalid_value")
      : std::runtime_error(message), status(status), code(std::move(code)) {}
};
Prompt render(const Json &body, bool qualify = true);
Request parse_request(const Config &config, const Codec &codec, const Json &body, string_view sid,
                      const std::atomic<bool> &cancelled);
void validate_session(string_view id);
string request_id();
Json error_body(const string &message, const string &code);
struct Stream {
  explicit Stream(const Request &req) : req(req) {}
  // The scheduler pushes token IDs. The native parser emits only stable
  // UTF-8 deltas, retaining partial stop strings and tool payloads.
  using Emit = std::function<void(const Json &)>;
  bool feed(uint32_t token, string bytes, const Emit &emit);
  void finish(const Emit &emit);
  Json message() const;
  const Request &req;
  string reason = "length";
  int reasoning_tokens = 0;

private:
  bool header = true, started = false, stopped = false;
  string recipient, pending, space, answer, thought, call, utf8;
  Json calls = Json::array();
  void stable(string text, const Emit &emit);
  void flush(const Emit &emit, bool final);
  void close_part(const Emit &emit, bool complete);
};
} // namespace glimmer
