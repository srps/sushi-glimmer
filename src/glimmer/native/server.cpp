// Sushi owns HTTP, the tokenizer and connection lifetimes. This library owns
// a single Metal lane. Neither client I/O nor prompt parsing holds that lane.
#include "protocol.h"
#include "vision.h"
#include <mlx/memory.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <ctime>
#include <deque>
#include <future>
#include <list>
#include <memory>
#include <mutex>
#include <set>
#include <thread>

namespace glimmer {
namespace {
using Clock = std::chrono::steady_clock;
using Sender = bool (*)(void *, int, const char *, size_t);
string dump(const Json &value) {
  return value.dump(-1, ' ', false, Json::error_handler_t::replace);
}
struct Event {
  int status;
  string body;
};
struct Channel {
  std::atomic<bool> cancelled{false};
  std::mutex mutex;
  std::condition_variable cv;
  std::deque<Event> events;
  bool ended = false, streaming = false;
  void push(int status, string body, bool end = false) {
    {
      std::lock_guard lock(mutex);
      if (ended || cancelled)
        return;
      events.push_back({status, std::move(body)});
      ended = end;
    }
    cv.notify_one();
  }
  void failure(int status, const string &message, const string &code) {
    auto body = dump(error_body(message, code));
    if (streaming)
      push(0, "data: " + body + "\n\ndata: [DONE]\n\n", true);
    else
      push(status, std::move(body), true);
  }
  void receive(void *client, Sender send) {
    for (;;) {
      Event item;
      bool done;
      {
        std::unique_lock lock(mutex);
        if (!cv.wait_for(lock, std::chrono::milliseconds(200),
                         [&] { return !events.empty() || ended; })) {
          lock.unlock();
          if (!send(client, -1, "", 0)) {
            cancelled = true;
            return;
          }
          continue;
        }
        if (events.empty())
          return;
        item = std::move(events.front());
        events.pop_front();
        done = ended && events.empty();
      }
      if (!send(client, item.status, item.body.data(), item.body.size())) {
        cancelled = true;
        return;
      }
      if (done)
        return;
    }
  }
};
struct Task {
  Request req;
  std::shared_ptr<Channel> channel;
  string control;
};
struct Snapshot {
  string session;
  Tokens tokens;
  State state;
  bool prompt;
  size_t cost;
};
class Cache {
  std::list<Snapshot> entries;
  const Config &config;
  size_t used = 0;
  void trim() {
    int prompts = 0, named = 0;
    for (auto it = entries.begin(); it != entries.end();) {
      bool evict = it->session.empty() ? ++prompts > config.prefixes : ++named > 2 * config.concurrency;
      if (evict) {
        used -= it->cost;
        it = entries.erase(it);
      } else
        ++it;
    }
    while (used > config.cache_bytes && !entries.empty()) {
      used -= entries.back().cost;
      entries.pop_back();
    }
  }

public:
  explicit Cache(const Config &cfg) : config(cfg) {}
  size_t bytes() const { return used; }
  void clear() {
    entries.clear();
    used = 0;
  }
  bool remove(const string &id) {
    bool found = false;
    for (auto it = entries.begin(); it != entries.end();) {
      if (it->session == id) {
        found = true;
        used -= it->cost;
        it = entries.erase(it);
      } else
        ++it;
    }
    return found;
  }
  bool restore(const Request &r, State &s) {
    if (!r.media.empty())
      return false;
    auto best = entries.end();
    bool known = false;
    for (auto it = entries.begin(); it != entries.end(); ++it) {
      if (!it->session.empty()) {
        if (it->session != r.session)
          continue;
        known = true;
      }
      if (it->tokens.size() > r.ids.size() ||
          (best != entries.end() && it->tokens.size() <= best->tokens.size()))
        continue;
      if (std::equal(it->tokens.begin(), it->tokens.end(), r.ids.begin()))
        best = it;
    }
    if (best != entries.end()) {
      s = best->state;
      entries.splice(entries.begin(), entries, best);
    }
    return known;
  }
  void put(const string &session, const Tokens &ids, const State &state, bool prompt) {
    if ((session.empty() && !config.prefixes) || ids.size() != size_t(state.pos) ||
        state.bytes() > config.cache_bytes)
      return;
    for (auto it = entries.begin(); it != entries.end();) {
      if (it->session == session && (session.empty() ? it->tokens == ids : it->prompt == prompt)) {
        used -= it->cost;
        it = entries.erase(it);
      } else
        ++it;
    }
    entries.push_front({session, ids, state, prompt, state.bytes()});
    used += entries.front().cost;
    trim();
  }
};

struct Slot {
  std::shared_ptr<Task> task;
  Request &req;
  Channel &channel;
  Stream stream;
  Usage usage;
  State state;
  Tokens generated;
  std::vector<std::pair<int, array>> features;
  Clock::time_point started = Clock::now(), first;
  bool prior = false, done = false;
  uint64_t turn = 0;
  explicit Slot(std::shared_ptr<Task> t)
      : task(std::move(t)), req(task->req), channel(*task->channel), stream(req) {
    usage.prompt = int(req.ids.size());
  }
  Json envelope(bool partial) const {
    return Json{{"id", req.id},
                {"created", std::time(nullptr)},
                {"model", model_id},
                {"object", partial ? "chat.completion.chunk" : "chat.completion"}};
  }
  void emit(const Json &delta, const Json &reason = nullptr) {
    auto chunk = envelope(true);
    chunk["choices"] = Json::array({Json{{"index", 0}, {"delta", delta}, {"finish_reason", reason}}});
    channel.push(channel.streaming ? 0 : 1, "data: " + dump(chunk) + "\n\n");
    channel.streaming = true;
  }
  void start(Cache &cache, const Config &config) {
    if (req.media.empty()) {
      if (config.every || !prior)
        cache.put("", req.ids, state, true);
      if (!req.session.empty())
        cache.put(req.session, req.ids, state, true);
    }
    first = Clock::now();
    if (req.stream)
      emit(Json{{"role", "assistant"}});
  }
  void consume(const Tokens &tokens, const Codec &codec) {
    for (uint32_t t : tokens) {
      // The native Muse worker excludes terminal EOS/EOT from usage.
      if (req.ignore_eos || !is_eos(t))
        ++usage.completion;
      generated.push_back(t);
      if (stream.feed(t, codec.piece(t), [&](const Json &j) { emit(j); }) ||
          usage.completion >= req.limit) {
        done = true;
        break;
      }
    }
  }
  void finish(Cache &cache) {
    stream.finish([&](const Json &j) { emit(j); });
    usage.reasoning = stream.reasoning_tokens;
    if (!req.session.empty() && req.media.empty() && !generated.empty() &&
        size_t(state.pos) == req.ids.size() + generated.size() - 1) {
      Tokens committed = req.ids;
      committed.insert(committed.end(), generated.begin(), generated.end() - 1);
      cache.put(req.session, committed, state, false);
    }
    auto times = [](auto a, auto b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    std::fprintf(
        stderr,
        "glimmer id=%s prompt=%d cached=%d completion=%d rounds=%d prefill_ms=%.2f decode_ms=%.2f\n",
        req.id.c_str(), usage.prompt, usage.cached, usage.completion, usage.rounds,
        times(started, first), times(first, Clock::now()));
    if (req.stream) {
      emit(Json::object(), stream.reason);
      if (req.usage) {
        auto chunk = envelope(true);
        chunk["choices"] = Json::array();
        chunk["usage"] = usage.json();
        channel.push(0, "data: " + dump(chunk) + "\n\n");
      }
      channel.push(0, "data: [DONE]\n\n", true);
    } else {
      auto result = envelope(false);
      result["choices"] = Json::array(
          {Json{{"index", 0}, {"message", stream.message()}, {"finish_reason", stream.reason}}});
      result["usage"] = usage.json();
      channel.push(200, dump(result), true);
    }
  }
  Prefill prompt(Engine &model, int budget) {
    int start = state.pos;
    int n = std::min(usage.prompt - start, budget);
    Tokens ids(req.ids.begin() + start, req.ids.begin() + start + n);
    std::optional<array> embedded;
    for (auto &[pos, encoded] : features) {
      int lo = std::max(pos, start), hi = std::min(pos + encoded.shape(0), start + n);
      if (hi <= lo)
        continue;
      if (!embedded)
        embedded = model.embed(ids);
      embedded = mx::slice_update(*embedded, rows(encoded, lo - pos, hi - lo), {lo - start, 0},
                                  {hi - start, hidden});
    }
    return {&state, std::move(ids), embedded, start + n == usage.prompt};
  }
};

Config options(const char *path, const char *args) {
  Config cfg;
  cfg.path = path;
  auto argv = Json::parse(args).get<std::vector<string>>();
  for (size_t i = 0; i < argv.size(); ++i) {
    const string &key = argv[i];
    auto value = [&]() -> string {
      if (++i == argv.size())
        throw std::invalid_argument("Missing argument for " + key);
      return argv[i];
    };
    auto number = [&](int lo, int hi) {
      auto s = value();
      size_t n;
      int v = std::stoi(s, &n);
      if (n != s.size() || v < lo || v > hi)
        throw std::invalid_argument("Out of range: " + key);
      return v;
    };
    if (key == "--model" || key == "--port" || key == "--host")
      value();
    else if (key == "--no-vision" || key == "--vision")
      cfg.vision = key == "--vision";
    else if (key == "--dflash" || key == "--no-dflash")
      cfg.engine.dflash = key == "--dflash";
    else if (key == "--assistant")
      cfg.engine.assistant_path = value();
    else if (key == "--dflash-n-draft") {
      cfg.proposals = number(0, 15);
      if (!cfg.proposals)
        cfg.proposals = 15;
    } else if (key == "--no-helion" || key == "--helion")
      dispatch.helion = dispatch.attention_enabled = key == "--helion";
    else if (key == "--no-helion-attention" || key == "--helion-attention")
      dispatch.attention_enabled = key == "--helion-attention";
    else if (key == "--no-device-optimized-linears" || key == "--device-optimized-linears")
      dispatch.helion = key == "--device-optimized-linears";
    else if (key == "--kv-storage") {
      auto type = value();
      if (type == "q4_gs32_zpf16")
        cfg.engine.storage = KvFormat::Q4;
      else if (type == "q4_1")
        cfg.engine.storage = KvFormat::Q4_1;
      else if (type == "bf16" || type == "fp32")
        cfg.engine.storage = KvFormat::BF16;
      else
        throw std::invalid_argument("Use bf16, q4_gs32_zpf16 or q4_1 for Metal KV storage");
    } else if (key == "--context")
      cfg.context = number(1, 1048576);
    else if (key == "--concurrency")
      cfg.concurrency = number(1, 32);
    else if (key == "--batch-delay-us")
      cfg.batch_delay_us = number(0, 100000);
    else if (key == "--default-max-tokens")
      cfg.default_limit = number(0, 1048576);
    else if (key == "--prefix-cache-entries")
      cfg.prefixes = number(0, 1024);
    else if (key == "--cache-mib")
      cfg.cache_bytes = size_t(number(0, 65536)) << 20;
    else if (key == "--prefix-checkpoint-prompt-end") {
      auto v = value();
      if (v != "initial" && v != "every")
        throw std::invalid_argument("Expected initial or every");
      cfg.every = v == "every";
    } else
      throw std::invalid_argument("Unknown Glimmer option " + key);
  }
  if (!cfg.engine.dflash)
    cfg.proposals = 0;
  return cfg;
}
class Service {
  std::thread lane;
  std::mutex mutex;
  std::condition_variable cv;
  std::deque<std::shared_ptr<Task>> waiting;
  std::set<string> busy;
  bool stop = false;
  std::unique_ptr<Engine> model;
  std::unique_ptr<Vision> vision;
  std::vector<std::unique_ptr<Slot>> active;
  uint64_t next_turn = 0;
  std::atomic<uint64_t> count{0}, completed{0}, cancelled{0}, failures{0}, peak{0}, allocated{0},
      cached{0}, media_count{0};

public:
  Config config;
  Codec codec;
  Cache cache;
  Service(Config c, Codec codec) : config(std::move(c)), codec(codec), cache(config) {
    std::promise<void> ready;
    auto result = ready.get_future();
    lane = std::thread([this, &ready] {
      try {
        mx::set_cache_limit(size_t(2) << 30);
        model = std::make_unique<Engine>(config.path, config.engine);
        allocated = mx::get_active_memory();
        peak = mx::get_peak_memory();
        std::fprintf(stderr,
                     "Native Glimmer M5 Max=%d optimized_linears=%d helion_attention=%d cache=%s "
                     "draft=%d concurrency=%d\n",
                     m5(), dispatch.helion, dispatch.attention_enabled,
                     storage_name(config.engine.storage), config.proposals, config.concurrency);
        ready.set_value();
      } catch (...) {
        ready.set_exception(std::current_exception());
        return;
      }
      run();
      active.clear();
      cache.clear();
      vision.reset();
      model.reset();
    });
    try {
      result.get();
    } catch (...) {
      lane.join();
      throw;
    }
  }
  ~Service() {
    {
      std::lock_guard lock(mutex);
      stop = true;
    }
    cv.notify_all();
    lane.join();
  }
  Json metrics() {
    std::lock_guard lock(mutex);
    return Json{{"model", model_id},
                {"native", true},
                {"m5_max", m5()},
                {"gpu", gpu_name()},
                {"nax", has_nax()},
                {"available_cache_chains", available_cache_chains()},
                {"concurrency", config.concurrency},
                {"active", count.load()},
                {"queued", waiting.size()},
                {"completed", completed.load()},
                {"cancelled", cancelled.load()},
                {"errors", failures.load()},
                {"dflash_n_draft", config.proposals},
                {"vision", config.vision},
                {"media_encoded", media_count.load()},
                {"kv_storage", storage_name(config.engine.storage)},
                {"active_bytes", allocated.load()},
                {"peak_bytes", peak.load()},
                {"cache_bytes", cached.load()},
                {"target_calls", stats.steps.load()},
                {"target_rows", stats.rows.load()},
                {"fused_calls", stats.fused_steps.load()},
                {"fused_rows", stats.fused_rows.load()},
                {"mixed_calls", stats.mixed_steps.load()},
                {"mlx_version", mx::version()},
                {"max_batch", stats.max_batch.load()},
                {"draft_calls", stats.draft_calls.load()},
                {"fused_draft_calls", stats.fused_draft_calls.load()},
                {"proposed", stats.proposed.load()},
                {"accepted", stats.accepted.load()},
                {"helion_linear", dispatch.linear.load()},
                {"fallback_linear", dispatch.fallback.load()},
                {"helion_attention", dispatch.attention.load()},
                {"q4_attention", dispatch.compressed.load()},
                {"helion_decoded", dispatch.decoded.load()},
                {"sdpa", dispatch.sdpa.load()},
                {"fused_sdpa", stats.fused_sdpa.load()}};
  }
  void submit(const std::shared_ptr<Task> &task) {
    {
      std::lock_guard lock(mutex);
      if (stop || waiting.size() >= 64)
        throw ApiError("Server is busy", 503, "server_busy");
      auto &sid = task->req.session;
      if (!sid.empty() && !busy.insert(sid).second)
        throw ApiError("Session already in use", 409, "session_busy");
      waiting.push_back(task);
    }
    cv.notify_one();
  }

private:
  void release(const string &session) {
    if (session.empty())
      return;
    std::lock_guard lock(mutex);
    busy.erase(session);
  }
  void failed(Slot &s, const std::exception &error) {
    const auto *api = dynamic_cast<const ApiError *>(&error);
    ++failures;
    release(s.req.session);
    s.channel.failure(api ? api->status : 500, error.what(), api ? api->code : "inference_error");
    s.done = true;
  }
  void admit(const std::shared_ptr<Task> &t) {
    if (t->channel->cancelled) {
      ++cancelled;
      release(t->req.session);
      return;
    }
    if (!t->control.empty()) {
      auto &sid = t->req.session;
      cache.remove(sid);
      release(sid);
      t->channel->push(200, dump(Json{{t->control, true}, {"session_id", sid}}), true);
      return;
    }
    auto s = std::make_unique<Slot>(t);
    try {
      s->prior = cache.restore(s->req, s->state);
      s->usage.cached = s->state.pos;
      if (!s->req.media.empty()) {
        if (!vision)
          vision = std::make_unique<Vision>(config.path);
        for (auto &im : s->req.media) {
          if (t->channel->cancelled)
            break;
          s->features.emplace_back(int(im.start), vision->encode(im.pixels));
          ++media_count;
          im.pixels = {};
        }
      }
      s->turn = ++next_turn;
      active.push_back(std::move(s));
      count = active.size();
    } catch (const std::exception &e) {
      failed(*s, e);
    }
  }

  // Deferred chunks keep their place. A serviced prompt moves to the back.
  // Allocate full prompt chunks after reserving one input anchor per decode.
  std::vector<Prefill> prompts() {
    std::vector<Slot *> pending;
    int decodes = 0;
    for (auto &ptr : active) {
      auto &s = *ptr;
      if (s.channel.cancelled) {
        s.done = true;
        continue;
      }
      if (!s.generated.empty())
        ++decodes;
      else if (s.state.pos < s.usage.prompt)
        pending.push_back(&s);
    }
    std::vector<Prefill> prefill;
    if (pending.empty())
      return prefill;
    std::sort(pending.begin(), pending.end(), [](auto a, auto b) { return a->turn < b->turn; });
    std::vector<int> sizes;
    for (auto s : pending)
      sizes.push_back(s->usage.prompt - s->state.pos);
    auto plan = plan_prefill(sizes, decodes, config.concurrency);
    for (size_t i = 0; i < plan.size(); ++i) {
      if (!plan[i])
        continue;
      prefill.push_back(pending[i]->prompt(*model, plan[i]));
      pending[i]->turn = ++next_turn;
    }
    return prefill;
  }

  void advance(std::vector<Prefill> prefill) {
    std::vector<Decode> decode;
    for (auto &ptr : active) {
      auto &s = *ptr;
      if (s.done || s.generated.empty())
        continue;
      // On a mixed step the ordinary anchor shares the prefill forward.
      // All resulting anchors can then share one DFlash verification. Keep
      // its width fixed even on the final round to preserve model rounding.
      int proposals = prefill.empty() && s.state.pos <= 1048576 - 16 ? config.proposals : 0;
      decode.push_back({&s.state,
                        s.req.policy,
                        s.generated.back(),
                        proposals,
                        {},
                        s.req.limit - s.usage.completion,
                        s.req.ignore_eos});
    }
    if (!prefill.empty() || !decode.empty())
      model->run(prefill, decode);
    int di = 0;
    for (auto &ptr : active) {
      auto &s = *ptr;
      if (!s.done)
        try {
          if (s.generated.empty()) {
            if (s.state.pos < s.usage.prompt)
              continue;
            s.features.clear();
            s.start(cache, config);
            s.consume({s.state.first(s.req.policy)}, codec);
          } else {
            ++s.usage.rounds;
            s.consume(decode.at(di++).output, codec);
          }
          if (s.channel.cancelled)
            s.done = true;
        } catch (const std::exception &e) {
          failed(s, e);
          continue;
        }
      if (s.done) {
        release(s.req.session);
        if (s.channel.cancelled) {
          ++cancelled;
          continue;
        }
        try {
          s.finish(cache);
          ++completed;
        } catch (const std::exception &e) {
          ++failures;
          s.channel.failure(500, e.what(), "inference_error");
        }
      }
    }
    std::erase_if(active, [](auto &s) { return s->done; });
  }
  void tick() {
    auto prefill = prompts();
    bool verify = !prefill.empty() && config.proposals;
    advance(std::move(prefill));
    if (verify) {
      // As in the MLX executor, draft only for completed prompt tails and
      // active decode owners. Do not wait for the other prompts to finish.
      for (auto &s : active)
        if (s->channel.cancelled)
          s->done = true;
      advance({});
    }
  }
  void run() {
    for (;;) {
      std::vector<std::shared_ptr<Task>> admitted;
      {
        std::unique_lock lock(mutex);
        if (active.empty()) {
          cv.wait(lock, [&] { return stop || !waiting.empty(); });
          if (!stop && config.batch_delay_us && config.concurrency > 1 && !waiting.empty() &&
              waiting.front()->control.empty())
            cv.wait_for(lock, std::chrono::microseconds(config.batch_delay_us),
                        [&] { return stop || waiting.size() >= size_t(config.concurrency); });
        }
        if (stop) {
          for (auto &t : waiting)
            t->channel->failure(503, "Stopping", "server_busy");
          for (auto &s : active)
            s->channel.failure(503, "Stopping", "server_busy");
          return;
        }
        while (!waiting.empty() && admitted.size() + active.size() < size_t(config.concurrency)) {
          admitted.push_back(waiting.front());
          waiting.pop_front();
        }
      }
      for (auto &task : admitted)
        admit(task);
      try {
        tick();
      } catch (const std::exception &e) {
        std::fprintf(stderr, "Glimmer target error: %s\n", e.what());
        for (auto &s : active)
          if (!s->done)
            failed(*s, e);
        active.clear();
      }
      count = active.size();
      peak = mx::get_peak_memory();
      allocated = mx::get_active_memory();
      cached = cache.bytes();
    }
  }
};
std::unique_ptr<Service> service;
} // namespace
extern "C" bool sushi_glimmer_init(const char *path, const char *argv, const void *tok,
                                   Codec::Encode encode, Codec::Decode decode) {
  try {
    service = std::make_unique<Service>(options(path, argv), Codec{tok, encode, decode});
    return true;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "Glimmer initialization failed: %s\n", e.what());
    return false;
  }
}
extern "C" void sushi_glimmer_close() {
  service.reset();
}
extern "C" void sushi_glimmer_handle(const char *method, size_t ml, const char *target, size_t tl,
                                     const char *body, size_t length, const char *session, size_t sl,
                                     void *client, Sender send) {
  auto reply = [&](int status, const Json &j) {
    auto data = dump(j);
    send(client, status, data.data(), data.size());
  };
  try {
    string_view verb(method, ml), path(target, tl), sid(session, sl);
    path = path.substr(0, path.find('?'));
    if (verb == "GET" && path == "/health")
      return reply(200, Json{{"status", "ok"}});
    if (verb == "GET" && path == "/metrics")
      return reply(200, service->metrics());
    if (verb == "GET" && path == "/v1/models") {
      auto model = Json{{"id", model_id},
                        {"object", "model"},
                        {"created", std::time(nullptr)},
                        {"owned_by", "meta-models"},
                        {"context_length", service->config.context}};
      return reply(200, Json{{"object", "list"}, {"data", Json::array({model})}});
    }
    auto t = std::make_shared<Task>();
    auto c = std::make_shared<Channel>();
    t->channel = c;
    if (verb == "POST" && path == "/v1/chat/completions") {
      if (length > (32ull << 20))
        throw ApiError("Request too large", 413, "request_too_large");
      auto data = Json::parse(body, body + length);
      t->req = parse_request(service->config, service->codec, data, sid, c->cancelled);
    } else if (path.starts_with("/v1/sessions/") &&
               (verb == "DELETE" || (verb == "POST" && path.ends_with("/reset")))) {
      auto name = path.substr(string_view("/v1/sessions/").size());
      if (verb == "POST")
        name.remove_suffix(6);
      validate_session(name);
      t->req.session = name;
      t->control = verb == "POST" ? "reset" : "closed";
    } else
      throw ApiError("Unknown endpoint", 404, "not_found");
    service->submit(t);
    t.reset();
    c->receive(client, send);
  } catch (const ApiError &e) {
    reply(e.status, error_body(e.what(), e.code));
  } catch (const Json::exception &e) {
    reply(422, error_body(e.what(), "invalid_value"));
  } catch (const std::invalid_argument &e) {
    reply(400, error_body(e.what(), "invalid_value"));
  } catch (const std::exception &e) {
    reply(500, error_body(e.what(), "inference_error"));
  }
}
} // namespace glimmer
