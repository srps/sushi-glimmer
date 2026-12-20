#include "protocol.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace glimmer {
namespace training {
#include "prompt.inc"
}
namespace {
string replace_all(string x, string_view pattern, string_view replacement) {
  size_t at = 0;
  while ((at = x.find(pattern, at)) != string::npos) {
    x.replace(at, pattern.size(), replacement);
    at += replacement.size();
  }
  return x;
}
string escape(string s) {
  s = replace_all(std::move(s), "<|", "< |");
  s = replace_all(std::move(s), "<image>", "< image>");
  return replace_all(std::move(s), "<video>", "< video>");
}
string header(string s) {
  s = escape(std::move(s));
  for (char &c : s)
    if (c == '\r' || c == '\n')
      c = ' ';
  return s;
}
string attr(const string &s) {
  auto x = replace_all(header(s), "&", "&amp;");
  x = replace_all(x, "\"", "&quot;");
  x = replace_all(x, "'", "&#39;");
  return replace_all(replace_all(x, "<", "&lt;"), ">", "&gt;");
}
string get(const Json &j, const char *key, string fallback = "") {
  if (!j.contains(key) || j.at(key).is_null())
    return fallback;
  return j.at(key).get<string>();
}
bool flag(const Json &j, const char *key, bool fallback = false) {
  return !j.contains(key) || j.at(key).is_null() ? fallback : j.at(key).get<bool>();
}
int number(const Json &j, const char *key, int fallback, int lo, int hi) {
  if (!j.contains(key) || j.at(key).is_null())
    return fallback;
  auto &v = j.at(key);
  if (!v.is_number_integer() || v < lo || v > hi)
    throw ApiError(string("Invalid ") + key);
  return v.get<int>();
}
// Transformers' tojson retains insertion order and the Python separators.
string json_text(const Json &j) {
  if (!j.is_structured())
    return j.dump();
  bool object = j.is_object();
  string s = object ? "{" : "[";
  bool first = true;
  for (auto it = j.begin(); it != j.end(); ++it) {
    if (!first)
      s += ", ";
    first = false;
    if (object)
      s += Json(it.key()).dump() + ": ";
    s += json_text(*it);
  }
  return s + (object ? "}" : "]");
}
string today() {
  auto n = std::time(nullptr);
  std::tm t;
  localtime_r(&n, &t);
  char buf[16];
  std::strftime(buf, sizeof(buf), "%Y-%m-%d", &t);
  return buf;
}
string format_name(const string &name, bool qualify) {
  if (name.empty() || name.size() > 256 ||
      name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-") !=
          string::npos ||
      name.starts_with(".") || name.ends_with(".") || name.find("..") != string::npos)
    throw ApiError("Invalid function name");
  if (name.find('.') != string::npos)
    return name;
  if (qualify)
    return name + "." + name;
  if (name == "user" || name == "self" || name == "commentary")
    throw ApiError("Reserved function name");
  return name;
}
string content(const Json &msg, Prompt &p) {
  if (!msg.contains("content") || msg["content"].is_null())
    return "";
  const auto &value = msg["content"];
  if (value.is_string())
    return escape(value.get<string>());
  if (!value.is_array())
    throw ApiError("Expected text or an array of content parts");
  string result;
  for (auto &part : value) {
    auto type = get(part, "type");
    if (type == "text" || type == "input_text" || type == "output_text") {
      result += escape(part.at("text").get<string>());
      continue;
    }
    bool video = type == "video" || type == "video_url" || type == "input_video";
    if (!video && type != "image" && type != "input_image" && type != "image_url")
      throw ApiError("Unsupported content part");
    auto key = video ? "video_url" : "image_url";
    auto &data = part.contains(key) ? part.at(key) : part.at(type);
    auto url = data.is_string() ? data.get<string>() : get(data, "url");
    if (url.empty())
      throw ApiError("Expected inline media");
    p.uris.emplace_back(video, std::move(url));
    result += video ? "<|video|>" : "<|patch|>";
  }
  return result;
}
const Json &fn(const Json &tool) {
  return tool.contains("function") ? tool.at("function") : tool;
}
string defs(const Json &tools, Prompt &prompt, std::set<string> &recipients, bool qualify,
            bool names_only) {
  string meta, fns;
  bool loose = false;
  auto add = [&](const string &name, const Json &function, bool defer, const string &api_name) {
    if (prompt.tools.contains(name))
      throw ApiError("Duplicate function name");
    string description = get(function, "description");
    Json params = function.value("parameters", Json::object());
    if (params.is_null() || params.empty())
      params = Json{{"type", "object"}, {"properties", Json::object()}};
    if (!params.is_object())
      throw ApiError("Expected function parameters to be an object");
    if (!params.contains("additionalProperties"))
      params["additionalProperties"] = false;
    prompt.tools[name] = Json{{"name", api_name}, {"parameters", params}};
    if (defer)
      description =
          (names_only ? "" : description + " ") + "[deferred: use tool_search to load full schema]";
    Json line{{"name", name}, {"description", description}};
    if (defer)
      line["defer_loading"] = true;
    else
      line["parameters"] = params;
    fns += "\n" + escape(json_text(line));
  };
  for (auto &tool : tools) {
    if (get(tool, "type", "function") == "namespace") {
      auto name = format_name(get(tool, "name"), false);
      auto desc = get(tool, "description");
      bool deferred = flag(tool, "defer_loading");
      if (deferred)
        desc = names_only ? "[deferred: use tool_search to load descriptions and schemas]"
                          : (desc.empty() ? "" : desc + " ") +
                                "[deferred: use tool_search to discover functions]";
      Json line{{"name", name}, {"description", desc}};
      if (deferred)
        line["has_deferred_functions"] = true;
      meta += "\n" + escape(json_text(line));
      recipients.insert(name + ".*");
      auto members = tool.value("tools", Json::array());
      bool t = false, f = false;
      for (auto &member : members) {
        if (flag(fn(member), "defer_loading", true))
          t = true;
        else
          f = true;
      }
      for (auto &member : members) {
        auto &function = fn(member);
        bool eager = t && f && !flag(function, "defer_loading", true);
        if (!deferred || eager || names_only) {
          string wire = format_name(name + "." + get(function, "name"), false);
          add(wire, function, deferred ? !eager : flag(function, "defer_loading"), wire);
        }
      }
    } else {
      if (get(tool, "type", "function") != "function")
        throw ApiError("Expected a function tool");
      auto &function = fn(tool);
      auto raw = get(function, "name");
      auto name = format_name(raw, qualify);
      if (!loose) {
        meta += "\n{\"name\": \"\", \"description\": \"\"}";
        recipients.insert("[func_name] (e.g., " + name + ")");
        loose = true;
      }
      add(name, function, flag(function, "defer_loading"), raw);
    }
  }
  return string(training::intro) + "// Tool metadata" + meta + "\n// Function schemas" + fns + "\n\n" +
         training::examples;
}
string tool_call(const string &name, const Json &function) {
  auto args = function.at("arguments");
  if (args.is_string())
    args = Json::parse(args.get<string>());
  if (!args.is_object())
    throw ApiError("Expected object tool arguments");
  string t = "<atem:function_calls>\n<atem:invoke name=\"" + attr(name) + "\">\n";
  for (auto it = args.begin(); it != args.end(); ++it) {
    t += "<atem:parameter name=\"" + attr(it.key()) + "\">" +
         escape(it->is_string() ? it->get<string>() : json_text(*it)) + "</atem:parameter>\n";
  }
  return t + "</atem:invoke>\n</atem:function_calls>";
}
string effort(const Json &req, const Json &kwargs) {
  std::set<string> controls;
  for (string e : {get(req, "reasoning_effort"), get(req.value("reasoning", Json::object()), "effort"),
                   get(kwargs, "reasoning_effort"), get(kwargs, "reasoning_strength")})
    if (!e.empty())
      controls.insert(e);
  if (controls.size() > 1)
    throw ApiError("Conflicting reasoning effort controls");
  auto e = controls.empty() ? "xhigh" : *controls.begin();
  if (e == "low")
    return "8";
  if (e == "medium")
    return "32";
  if (e == "high")
    return "256";
  if (e == "xhigh")
    return "512";
  throw ApiError("Expected reasoning_effort low, medium, high or xhigh");
}
void order_results(Json &messages) {
  for (size_t i = 0; i < messages.size();) {
    if (get(messages[i], "role") != "assistant") {
      ++i;
      continue;
    }
    std::map<string, std::vector<string>> ids;
    while (i < messages.size() && get(messages[i], "role") == "assistant") {
      auto calls = messages[i].value("tool_calls", Json::array());
      for (auto &c : calls)
        ids[get(fn(c), "name")].push_back(get(c, "id"));
      ++i;
    }
    size_t start = i;
    while (i < messages.size() && get(messages[i], "role") == "tool")
      ++i;
    for (auto &[name, order] : ids) {
      if (order.size() < 2)
        continue;
      std::vector<size_t> indices;
      std::map<string, Json> answers;
      for (size_t j = start; j < i; j++) {
        auto id = get(messages[j], "tool_call_id");
        if (!id.empty() && std::find(order.begin(), order.end(), id) != order.end()) {
          indices.push_back(j);
          answers[id] = messages[j];
        }
      }
      if (answers.size() != indices.size())
        throw ApiError("Duplicate tool result");
      size_t n = 0;
      for (auto &id : order)
        if (answers.contains(id)) {
          if (n >= indices.size())
            throw ApiError("Duplicate call id");
          messages[indices[n++]] = answers.at(id);
        }
    }
  }
}
} // namespace
Prompt render(const Json &req, bool qualify) {
  Prompt result;
  auto msgs = req.at("messages");
  if (!msgs.is_array() || msgs.empty())
    throw ApiError("Expected at least one message");
  order_results(msgs);
  auto kwargs = req.value("chat_template_kwargs", Json::object());
  if (kwargs.is_null())
    kwargs = Json::object();
  if (!kwargs.is_object())
    throw ApiError("Invalid template kwargs");
  auto tools = req.value("tools", Json::array());
  auto choice = get(req, "tool_choice", "auto");
  if (choice == "none" || tools.is_null())
    tools = Json::array();
  if (choice != "none" && choice != "auto")
    throw ApiError("Only auto and none tool choice are supported");
  if (!tools.is_array())
    throw ApiError("Expected an array of tools");
  auto &text = result.text;
  text = "<|begin_of_text|><|start|>system<|message|>You are an open source large language model "
         "trained by Meta Superintelligence Labs\n\nKnowledge cutoff: " +
         header(get(kwargs, "cutoff_date", "2026-02-28")) + ".";
  auto date = get(kwargs, "current_date", today());
  if (!date.empty())
    text += "\n\nCurrent date: " + header(date) + ".";
  size_t start = 0;
  string instruction;
  if (get(msgs[0], "role") == "system" || get(msgs[0], "role") == "developer") {
    instruction = content(msgs[0], result);
    instruction = replace_all(instruction, "Reasoning effort", "Reasoning strength");
    instruction = replace_all(instruction, "Reasoning Effort", "Reasoning Strength");
    instruction = replace_all(instruction, "reasoning effort", "reasoning strength");
    instruction = replace_all(instruction, "REASONING EFFORT", "REASONING STRENGTH");
    if (!instruction.empty())
      text += "\n\n" + instruction;
    start = 1;
  }
  if (start == msgs.size())
    throw ApiError("Expected a message after instructions");
  std::set<string> extra;
  if (!tools.empty())
    text += "\n\n" + defs(tools, result, extra, qualify,
                          get(kwargs, "deferred_render_mode") == "tool_name_only");
  if (req.contains("response_format") && get(req.at("response_format"), "type") == "json_schema") {
    auto schema = req.at("response_format").at("json_schema").at("schema");
    text += "\n\nIn your final response to the user's latest message the output must adhere to the "
            "following json schema: " +
            escape(json_text(schema));
  }
  auto strength = effort(req, kwargs);
  std::transform(instruction.begin(), instruction.end(), instruction.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (instruction.find("reasoning strength:") == string::npos)
    text += "\n\nReasoning strength: " + strength + ".";
  text += "\n\n" + string(training::recipients);
  if (!tools.empty())
    text += training::tool;
  text += training::user;
  text += "\n# Valid recipients: \"self\", \"commentary\"";
  for (auto &name : extra)
    text += ", \"" + name + "\"";
  text += ", \"user\".<|eot|>";
  std::map<string, string> calls;
  for (size_t i = start; i < msgs.size(); ++i) {
    auto &msg = msgs[i];
    auto role = get(msg, "role"), body = content(msg, result);
    bool next_same = i + 1 < msgs.size() && get(msgs[i + 1], "role") == role;
    if (role == "user" || role == "system" || role == "developer") {
      text += "<|start|>" + role + "<|message|>";
      if (role == "user" && flag(msg, "render_timestamp") && !get(msg, "timestamp").empty())
        text += "[" + header(get(msg, "timestamp")) + "] ";
      text += body + "<|eot|>";
    } else if (role == "assistant") {
      auto thought = get(msg, "reasoning_content", get(msg, "reasoning"));
      if (!thought.empty())
        text += "<|start|>assistant to=self<|message|>" + escape(thought) + "<|eom|>";
      auto tc = msg.value("tool_calls", Json::array());
      if (!tc.empty()) {
        if (!tc.is_array())
          throw ApiError("Expected tool calls array");
        if (!body.empty())
          text += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
        for (size_t j = 0; j < tc.size(); j++) {
          auto &f = fn(tc[j]);
          string name = format_name(get(f, "name"), qualify);
          auto id = get(tc[j], "id");
          if (!id.empty())
            calls[id] = name;
          text += "<|start|>assistant to=" + name + "<|message|>" + tool_call(name, f) +
                  (j + 1 < tc.size() || next_same ? "<|eom|>" : "<|eot|>");
        }
      } else if (!body.empty() || thought.empty()) {
        auto to = header(get(msg, "recipient", "user"));
        bool end = to == "user" || (to != "self" && to != "commentary" && flag(msg, "end_turn"));
        text += "<|start|>assistant to=" + to + "<|message|>" + body + (end ? "<|eot|>" : "<|eom|>");
      }
    } else if (role == "tool") {
      auto name = get(msg, "name");
      auto id = get(msg, "tool_call_id");
      if (name.empty() && calls.contains(id))
        name = calls.at(id);
      else if (!name.empty())
        name = format_name(name, qualify);
      else
        name = id;
      if (name.empty())
        throw ApiError("Missing tool name");
      text += "<|start|>tool " + header(name) + "<|message|><tool_output name=\"" + attr(name) +
              "\">\n" + body + "\n</tool_output><|eot|>";
    } else
      throw ApiError("Unsupported role");
  }
  text += "<|start|>assistant";
  return result;
}
Tokens Codec::tokenize(string_view text) const {
  Tokens ids;
  if (text.empty())
    return ids;
  if (!encode(tok, text.data(), text.size(), &ids, [](void *ctx, const uint32_t *p, size_t n) {
        auto &out = *static_cast<Tokens *>(ctx);
        if (n)
          out.assign(p, p + n);
      }))
    throw ApiError("Tokenizer could not encode prompt");
  return ids;
}
string Codec::piece(uint32_t id) const {
  char bytes[4096];
  auto n = decode(tok, id, bytes, sizeof(bytes));
  if (n > sizeof(bytes))
    throw std::runtime_error("Tokenizer returned an invalid piece");
  return string(bytes, n);
}
void validate_session(string_view id) {
  if (id.empty() || id.size() > 128 ||
      std::any_of(id.begin(), id.end(), [](unsigned char c) { return c < 33 || c > 126; }))
    throw ApiError("Expected a printable ASCII session ID of 1 to 128 characters", 400,
                   "invalid_session_id");
}
string request_id() {
  static std::atomic<uint64_t> next{0};
  return "chatcmpl-" + std::to_string(std::time(nullptr)) + "-" + std::to_string(++next);
}
// Validate the HTTP contract before rendering. The template can describe
// constraints that the sampler cannot enforce. Do not silently promise them.
namespace {
[[noreturn]] void invalid_type(const string &key) {
  throw ApiError("Invalid request field: " + key, 422, "invalid_value");
}
[[noreturn]] void unsupported(const string &key) {
  throw ApiError("Unsupported parameter: " + key, 400, "unsupported_parameter");
}
void validate_fields(const Json &body) {
  auto given = [&](const char *key) { return body.contains(key) && !body.at(key).is_null(); };
  if (!body.is_object() || !given("messages") || !body.at("messages").is_array() ||
      body.at("messages").empty())
    invalid_type("messages");
  for (auto &m : body.at("messages")) {
    auto role = get(m, "role");
    if (role != "user" && role != "system" && role != "developer" && role != "assistant" &&
        role != "tool")
      invalid_type("messages.role");
    if (role == "tool" && get(m, "tool_call_id").empty())
      invalid_type("messages.tool_call_id");
    if (m.contains("content")) {
      auto &value = m.at("content");
      if (!value.is_null() && !value.is_string() && !value.is_array())
        invalid_type("messages.content");
      if (value.is_array())
        for (auto &item : value)
          if (!item.is_object())
            invalid_type("messages.content");
    }
  }
  for (auto key : {"temperature", "top_p"})
    if (given(key) && !body.at(key).is_number())
      invalid_type(key);
  for (auto key : {"seed", "max_tokens", "max_completion_tokens", "n", "top_k", "top_logprobs"})
    if (given(key) && !body.at(key).is_number_integer())
      invalid_type(key);
  for (auto key : {"session_id", "model", "reasoning_effort"})
    if (given(key) && !body.at(key).is_string())
      invalid_type(key);
  for (auto key :
       {"response_format", "stream_options", "reasoning", "chat_template_kwargs", "logit_bias"})
    if (given(key) && !body.at(key).is_object())
      invalid_type(key);
  for (auto key : {"stream", "ignore_eos"})
    if (body.contains(key) && !body.at(key).is_boolean())
      invalid_type(key);
  if (given("include_reasoning") && !body.at("include_reasoning").is_boolean())
    invalid_type("include_reasoning");
  if (given("stop")) {
    auto &value = body.at("stop");
    if (!value.is_string() && !value.is_array())
      invalid_type("stop");
    if (value.is_array())
      for (auto &item : value)
        if (!item.is_string())
          invalid_type("stop");
  }
  if (given("n") && body.at("n") != 1)
    unsupported("n");
  if (given("tool_choice") && body.at("tool_choice") != "none" && body.at("tool_choice") != "auto")
    unsupported("tool_choice");
  if (given("response_format") && get(body.at("response_format"), "type", "text") != "text")
    unsupported("response_format");
  if (!flag(body, "parallel_tool_calls", true))
    unsupported("parallel_tool_calls");
  if (!flag(body, "add_generation_prompt", true))
    unsupported("add_generation_prompt");
  if (flag(body, "continue_final_message"))
    unsupported("continue_final_message");
  if (given("logit_bias") && !body.at("logit_bias").empty())
    unsupported("logit_bias");
  if (flag(body, "logprobs"))
    unsupported("logprobs");
  if (given("reasoning")) {
    const auto &controls = body.at("reasoning");
    if (!flag(controls, "enabled", true))
      unsupported("reasoning");
    for (auto &[k, v] : controls.items())
      if (k != "exclude" && k != "enabled" && k != "effort")
        unsupported("reasoning");
  }
  for (auto key : {"grammar", "guided_json", "guided_regex", "guided_choice", "guided_grammar",
                   "thinking_token_budget", "top_logprobs", "cache_salt", "regex", "ebnf",
                   "structured_outputs", "stop_regex"})
    if (given(key))
      unsupported(key);
  for (auto key : {"presence_penalty", "frequency_penalty"})
    if (given(key) && body.at(key) != 0)
      unsupported(key);
}
} // namespace

Request parse_request(const Config &config, const Codec &codec, const Json &body, string_view sid,
                      const std::atomic<bool> &cancelled) {
  validate_fields(body);
  auto model = get(body, "model", model_id);
  if (model != model_id)
    throw ApiError("Unknown model", 404, "model_not_found");
  Request r;
  r.id = request_id();
  r.session = get(body, "session_id", string(sid));
  if (!sid.empty() && r.session != sid)
    throw ApiError("Conflicting session IDs");
  if (!r.session.empty() || (body.contains("session_id") && !body.at("session_id").is_null()))
    validate_session(r.session);
  r.policy.temperature = body.contains("temperature") && !body.at("temperature").is_null()
                             ? body.at("temperature").get<double>()
                             : 0.0;
  r.policy.top_p =
      body.contains("top_p") && !body.at("top_p").is_null() ? body.at("top_p").get<double>() : 1.0;
  r.policy.top_k = number(body, "top_k", 0, 0, INT32_MAX);
  if (r.policy.temperature < 0 || r.policy.temperature > 2 || r.policy.top_p <= 0 || r.policy.top_p > 1)
    throw ApiError("Invalid sampling parameters");
  if (body.contains("seed") && !body.at("seed").is_null()) {
    auto seed = body.at("seed").get<uint64_t>();
    if (seed < 1 || seed > INT64_MAX)
      throw ApiError("Expected a positive signed 64-bit seed");
    r.policy.seed = seed;
  }
  r.stream = flag(body, "stream");
  r.ignore_eos = flag(body, "ignore_eos");
  r.usage = flag(body.value("stream_options", Json::object()), "include_usage");
  auto reasoning = body.value("reasoning", Json::object());
  r.reasoning = flag(body, "include_reasoning", true) && !flag(reasoning, "exclude");
  if (body.contains("stop") && !body.at("stop").is_null()) {
    const auto &stop = body.at("stop");
    if (stop.is_string())
      r.stops.push_back(stop.get<string>());
    else
      r.stops = stop.get<std::vector<string>>();
    std::erase(r.stops, string{});
    if (r.stops.size() > 64)
      throw ApiError("Too many stop sequences");
    for (auto &s : r.stops)
      if (s.empty() || s.size() > 4096)
        throw ApiError("Invalid stop sequence");
  }
  int limit = number(body, "max_completion_tokens", number(body, "max_tokens", -1, 1, config.context),
                     1, config.context);
  auto prompt = render(body);
  r.tools = std::move(prompt.tools);
  auto append = [&](string_view part) {
    auto ids = codec.tokenize(part);
    r.ids.insert(r.ids.end(), ids.begin(), ids.end());
  };
  size_t offset = 0;
  int64_t pixels = 0;
  for (auto &[video, url] : prompt.uris) {
    if (!config.vision)
      throw ApiError("Vision is disabled");
    string_view marker = video ? "<|video|>" : "<|patch|>";
    auto p = prompt.text.find(marker, offset);
    if (p == string::npos)
      throw ApiError("Missing media placeholder");
    append(string_view(prompt.text).substr(offset, p - offset));
    offset = p + marker.size();
    auto frames = decode_media(url, video, cancelled);
    for (int i = 0; i < int(frames.size()); ++i) {
      auto &frame = frames[i];
      pixels += int64_t(frame.width) * frame.height * (video ? 2 : 1);
      if (pixels > 96 * 1024 * 1024)
        throw ApiError("Media exceeds per-request pixel limit");
      r.ids.push_back(video ? (i ? 200087 : 200082) : 200080);
      if (video) {
        char stamp[64];
        std::snprintf(stamp, sizeof(stamp), "Time: %.1fs", frame.timestamp);
        append(stamp);
      }
      int count = frame.count();
      r.media.push_back({r.ids.size(), std::move(frame)});
      r.ids.insert(r.ids.end(), count, video ? 200091 : 200092);
    }
    r.ids.push_back(video ? 200083 : 200081);
  }
  append(string_view(prompt.text).substr(offset));
  if (r.ids.empty() || r.ids[0] != 200000)
    throw ApiError("Invalid tokenizer or prompt");
  int remaining = config.context - int(r.ids.size());
  if (remaining <= 0 || limit > remaining)
    throw ApiError("Prompt and completion exceed context", 400, "context_length_exceeded");
  r.limit =
      limit > 0 ? limit : std::min(remaining, config.default_limit ? config.default_limit : remaining);
  return r;
}
} // namespace glimmer
