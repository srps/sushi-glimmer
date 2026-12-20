#include "protocol.h"
#include <algorithm>
#include <cctype>
#include <cstdlib>

namespace glimmer {
namespace {
bool whitespace(unsigned char c) {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}
void skip(string_view x, size_t &i) {
  while (i < x.size() && whitespace(x[i]))
    ++i;
}
void expect(string_view text, size_t &at, string_view literal) {
  if (!text.substr(at).starts_with(literal))
    throw ApiError("Malformed ATEM tool call", 500, "invalid_tool_call");
  at += literal.size();
}
string name_attr(string_view x, size_t &i) {
  skip(x, i);
  expect(x, i, "name");
  skip(x, i);
  expect(x, i, "=");
  skip(x, i);
  if (i >= x.size() || (x[i] != '"' && x[i] != '\''))
    throw ApiError("Missing ATEM name", 500, "invalid_tool_call");
  auto quote = x[i++];
  auto end = x.find(quote, i);
  if (end == string_view::npos)
    throw ApiError("Unterminated ATEM name", 500, "invalid_tool_call");
  string name(x.substr(i, end - i));
  i = end + 1;
  skip(x, i);
  expect(x, i, ">");
  for (auto [src, dst] : {std::pair{"&lt;", "<"}, std::pair{"&gt;", ">"}, std::pair{"&quot;", "\""},
                          std::pair{"&#39;", "'"}, std::pair{"&amp;", "&"}}) {
    size_t off = 0;
    while ((off = name.find(src, off)) != string::npos) {
      name.replace(off, std::strlen(src), dst);
      ++off;
    }
  }
  return name;
}
Json value_for(const Json &spec, const string &raw) {
  auto types = spec.value("type", Json(nullptr));
  if (types == "string" || types.is_null())
    return raw;
  auto parsed = Json::parse(raw, nullptr, false);
  auto matches = [&](const Json &type) {
    return type == "integer"   ? parsed.is_number_integer()
           : type == "number"  ? parsed.is_number()
           : type == "boolean" ? parsed.is_boolean()
           : type == "null"    ? parsed.is_null()
           : type == "array"   ? parsed.is_array()
           : type == "object"  ? parsed.is_object()
                               : false;
  };
  if (!parsed.is_discarded() &&
      (matches(types) || (types.is_array() && std::any_of(types.begin(), types.end(), matches))))
    return parsed;
  if (types.is_array() && std::find(types.begin(), types.end(), "string") != types.end())
    return raw;
  throw ApiError("Invalid tool argument type", 500, "invalid_tool_call");
}
Json atem(string_view text, const Json &tools) {
  Json list = Json::array();
  size_t i = 0;
  skip(text, i);
  expect(text, i, "<atem:function_calls>");
  skip(text, i);
  while (text.substr(i).starts_with("<atem:invoke")) {
    expect(text, i, "<atem:invoke");
    auto wire = name_attr(text, i);
    if (!tools.contains(wire) && tools.contains(wire + "." + wire))
      wire += "." + wire;
    if (!tools.contains(wire))
      throw ApiError("Model emitted an unknown function", 500, "invalid_tool_call");
    auto &tool = tools.at(wire);
    auto &schema = tool.at("parameters");
    auto props = schema.value("properties", Json::object());
    Json args = Json::object();
    skip(text, i);
    while (text.substr(i).starts_with("<atem:parameter")) {
      expect(text, i, "<atem:parameter");
      auto key = name_attr(text, i);
      if (args.contains(key))
        throw ApiError("Duplicate tool parameter", 500, "invalid_tool_call");
      auto end = text.find("</atem:parameter>", i);
      if (end == string_view::npos)
        throw ApiError("Unterminated tool parameter", 500, "invalid_tool_call");
      if (!props.contains(key) && schema.value("additionalProperties", Json(false)) == false)
        throw ApiError("Unexpected tool parameter", 500, "invalid_tool_call");
      args[key] = value_for(props.value(key, Json::object()), string(text.substr(i, end - i)));
      i = end;
      expect(text, i, "</atem:parameter>");
      skip(text, i);
    }
    auto required = schema.value("required", Json::array());
    for (auto &key : required)
      if (!args.contains(key.get<string>()))
        throw ApiError("Missing required tool parameter", 500, "invalid_tool_call");
    expect(text, i, "</atem:invoke>");
    skip(text, i);
    Json function{{"name", tool.at("name")}, {"arguments", args.dump()}};
    list.push_back(Json{{"type", "function"}, {"function", function}, {"id", "call_" + request_id()}});
  }
  expect(text, i, "</atem:function_calls>");
  skip(text, i);
  if (i != text.size() || list.empty())
    throw ApiError("Malformed ATEM block", 500, "invalid_tool_call");
  return list;
}
// Return the largest UTF-8 prefix ending on a scalar boundary. The tokenizer
// can emit an individual byte (including part of a supplementary character).
size_t complete_bytes(string_view s) {
  if (s.empty())
    return 0;
  size_t p = s.size() - 1;
  while (p && (static_cast<unsigned char>(s[p]) & 0xc0) == 0x80)
    --p;
  auto c = static_cast<unsigned char>(s[p]);
  size_t need = c < 0xc0 ? 1 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
  return (s.size() - p < need) ? p : s.size();
}
} // namespace
Json Usage::json() const {
  return Json{{"prompt_tokens", prompt},
              {"completion_tokens", completion},
              {"total_tokens", prompt + completion},
              {"prompt_tokens_details", {{"cached_tokens", cached}}},
              {"completion_tokens_details", {{"reasoning_tokens", reasoning}}}};
}
Json error_body(const string &message, const string &code) {
  return Json{{"error",
               {{"message", message},
                {"type", code == "inference_error" ? "server_error" : "invalid_request_error"},
                {"code", code}}}};
}
void Stream::stable(string text, const Emit &emit) {
  if (text.empty())
    return;
  if (!req.tools.empty() && recipient != "user" && recipient != "commentary" && recipient != "self") {
    call += text;
    return;
  }
  bool is_thought = recipient == "self";
  if (is_thought && !req.reasoning)
    return;
  auto &target = is_thought ? thought : answer;
  text = std::move(space) + text;
  space.clear();
  auto end = text.size();
  while (end && whitespace(text[end - 1]))
    --end;
  space = text.substr(end);
  text.resize(end);
  if (!started && !is_thought) {
    size_t at = 0;
    skip(text, at);
    text.erase(0, at);
  }
  if (text.empty())
    return;
  if (!started && !target.empty())
    text = (is_thought ? "\n" : "\n\n") + text;
  started = true;
  target += text;
  if (req.stream)
    emit(Json{{is_thought ? "reasoning_content" : "content", std::move(text)}});
}
void Stream::flush(const Emit &emit, bool final) {
  size_t end = pending.size(), hold = 0;
  // Muse applies caller stops to visible content. The model can quote an
  // entire answer while thinking or include the same text in tool arguments.
  if (recipient == "user" || recipient == "commentary") {
    for (auto &stop : req.stops) {
      auto index = pending.find(stop);
      if (index != string::npos) {
        end = std::min(end, index);
        stopped = true;
        reason = "stop";
      }
      if (!final && !stopped) {
        auto n = std::min(stop.size() - 1, pending.size());
        while (n > hold &&
               string_view(pending).substr(pending.size() - n) != string_view(stop).substr(0, n))
          --n;
        hold = std::max(hold, n);
      }
    }
  }
  if (!stopped && !final)
    end = complete_bytes(string_view(pending).substr(0, end - hold));
  stable(pending.substr(0, end), emit);
  if (stopped)
    pending.clear();
  else
    pending.erase(0, end);
}
void Stream::close_part(const Emit &emit, bool complete) {
  if (header)
    return;
  flush(emit, true);
  if (!call.empty() && complete) {
    auto list = atem(call, req.tools);
    for (auto &item : list) {
      calls.push_back(item);
      if (req.stream) {
        item["index"] = int(calls.size() - 1);
        emit(Json{{"tool_calls", Json::array({item})}});
      }
    }
  }
  if (recipient == "self" && started && !space.empty() && req.reasoning) {
    thought += space;
    if (req.stream)
      emit(Json{{"reasoning_content", space}});
  }
  space.clear();
  started = false;
  call.clear();
  recipient.clear();
  header = true;
}

bool Stream::feed(uint32_t token, string bytes, const Emit &emit) {
  if (stopped)
    return true;
  if (is_eos(token) || token == 200007 || token == 200022) {
    close_part(emit, true);
    utf8.clear();
    if (is_eos(token) && !req.ignore_eos) {
      reason = calls.empty() ? "stop" : "tool_calls";
      stopped = true;
    }
    return stopped;
  }
  if (header) {
    if (token == 200023) {
      auto i = utf8.find("to=");
      recipient = i == string::npos ? "user" : utf8.substr(i + 3);
      auto end = recipient.find_first_of(" \r\n\t");
      if (end != string::npos)
        recipient.resize(end);
      header = false;
      utf8.clear();
      return false;
    }
    utf8 += bytes;
    if (utf8.size() <= 512)
      return false;
    header = false;
    recipient = "user";
    bytes = std::move(utf8);
    utf8.clear();
  }
  if (recipient == "self")
    ++reasoning_tokens;
  pending += bytes;
  flush(emit, false);
  return stopped;
}
void Stream::finish(const Emit &emit) {
  close_part(emit, false);
  if (!calls.empty() && reason == "stop")
    reason = "tool_calls";
}
Json Stream::message() const {
  Json msg{{"role", "assistant"}, {"content", answer.empty() ? Json(nullptr) : Json(answer)}};
  if (req.reasoning && !thought.empty())
    msg["reasoning_content"] = thought;
  if (!calls.empty()) {
    msg["tool_calls"] = calls;
  }
  return msg;
}
} // namespace glimmer
