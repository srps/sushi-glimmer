//! Full native worker and standalone text verification path for Meta's packed fractional_q4 export.
const std = @import("std");
const http = @import("../http_conn.zig");
const head = @import("../http_head.zig");
const tokenizer = @import("../text/tokenizer.zig");
const Alloc = std.mem.Allocator;
const Str = []const u8;
const model_id = "meta-models/Muse-Glimmer-1.5-30B-INT4";
const host = "127.0.0.1";
fn eq(a: Str, b: Str) bool {
    return std.mem.eql(u8, a, b);
}
extern fn glimmer_load(path: [*:0]const u8) c_int;
extern fn glimmer_free() void;
extern fn glimmer_next(ids: [*]const u32, n: c_int, reset: bool, temp: f32, top_k: c_int, top_p: f32) c_int;

extern fn glimmer_split(bytes: [*]const u8, size: usize, ends: [*]usize) usize;

fn splitWords(a: Alloc, text: Str, words: *std.ArrayList(Str)) !void {
    const ends = try a.alloc(usize, text.len);
    defer a.free(ends);
    const count = glimmer_split(text.ptr, text.len, ends.ptr);
    if (count == 0) return error.InvalidSplit;
    try words.ensureUnusedCapacity(a, count);
    var start: usize = 0;
    for (ends[0..count]) |end| {
        words.appendAssumeCapacity(text[start..end]);
        start = end;
    }
}

const Message = struct { role: Str, content: Str };
const Request = struct {
    model: Str = model_id,
    messages: []const Message,
    stream: bool = false,
    temperature: f32 = 1,
    top_k: i32 = 64,
    top_p: f32 = 0.95,
    max_tokens: u32 = 2048,
    max_completion_tokens: ?u32 = null,
    reasoning_effort: Str = "xhigh",
    tools: ?[]const std.json.Value = null,
};

fn escaped(a: Alloc, s: Str) !Str {
    var t = s;
    for ([_][2]Str{ .{ "<|", "< |" }, .{ "<image>", "< image>" }, .{ "<video>", "< video>" } }) |pair| {
        t = try std.mem.replaceOwned(u8, a, t, pair[0], pair[1]);
    }
    return t;
}

fn prompt(a: Alloc, req: Request) !Str {
    const effort = req.reasoning_effort;
    const strength: Str = if (eq(effort, "low")) "8" else if (eq(effort, "medium")) "32" else if (eq(effort, "high")) "256" else if (eq(effort, "xhigh")) "512" else return error.InvalidEffort;
    if (req.messages.len == 0 or (req.tools != null and req.tools.?.len != 0)) return error.UnsupportedMessages;
    var buf: std.ArrayList(u8) = .empty;
    try buf.appendSlice(a, "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.");
    var msgs = req.messages;
    var has_strength = false;
    if (eq(msgs[0].role, "system") or eq(msgs[0].role, "developer")) {
        var instructions = try escaped(a, msgs[0].content);
        for ([_][2]Str{ .{ "Reasoning effort", "Reasoning strength" }, .{ "reasoning effort", "reasoning strength" }, .{ "REASONING EFFORT", "REASONING STRENGTH" } }) |pair| {
            instructions = try std.mem.replaceOwned(u8, a, instructions, pair[0], pair[1]);
        }
        has_strength = std.ascii.findIgnoreCase(instructions, "reasoning strength:") != null;
        if (instructions.len > 0) try buf.print(a, "\n\n{s}", .{instructions});
        msgs = msgs[1..];
    }
    if (msgs.len == 0) return error.MissingUser;
    if (!has_strength) try buf.print(a, "\n\nReasoning strength: {s}.", .{strength});
    // No-tools recipient block from the pinned chat_template.jinja.
    try buf.appendSlice(a, "\n\nUse the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>");
    for (msgs) |msg| {
        const role: Str = if (eq(msg.role, "assistant")) "assistant to=user" else if (eq(msg.role, "user") or eq(msg.role, "system") or eq(msg.role, "developer")) msg.role else return error.UnsupportedRole;
        try buf.print(a, "<|start|>{s}<|message|>{s}<|eot|>", .{ role, try escaped(a, msg.content) });
    }
    try buf.appendSlice(a, "<|start|>assistant");
    return buf.items;
}

fn reply(a: Alloc, c: *http.Conn, status: Str, obj: anytype) !void {
    try http.sendResponse(c, status, "application/json", try std.json.Stringify.valueAlloc(a, obj, .{}));
}
fn event(a: Alloc, c: *http.Conn, delta: anytype, finish: ?Str) !void {
    const data = try std.json.Stringify.valueAlloc(a, .{ .id = "chatcmpl-glimmer", .model = model_id, .object = "chat.completion.chunk", .choices = .{.{ .index = 0, .delta = delta, .finish_reason = finish }} }, .{});
    try c.writeAll(try std.fmt.allocPrint(a, "data: {s}\n\n", .{data}));
}

fn handle(a: Alloc, c: *http.Conn, tok: *const tokenizer.Tokenizer, port: u16) !void {
    const r = switch (try http.readRequestWithin(a, c, 15000)) {
        .request => |v| v,
        else => return,
    };
    const headers = r.buf[0..r.header_end];
    const line = head.requestLine(headers);
    if (http.crossOriginRefusedForPeer(line.method, line.target, headers, host, port, true, null)) return http.sendResponse(c, "403 Forbidden", "text/plain", "Forbidden");
    if (eq(line.method, "GET") and eq(line.target, "/health")) return reply(a, c, "200 OK", .{ .status = "ok" });
    if (eq(line.method, "GET") and eq(line.target, "/v1/models")) return reply(a, c, "200 OK", .{ .object = "list", .data = .{.{ .id = model_id, .object = "model", .owned_by = "meta-models" }} });
    if (!eq(line.method, "POST") or !eq(line.target, "/v1/chat/completions")) return http.sendResponse(c, "404 Not Found", "text/plain", "Not found");
    const req = std.json.parseFromSliceLeaky(Request, a, r.buf[r.header_end..r.end], .{ .ignore_unknown_fields = true }) catch return http.sendResponse(c, "400 Bad Request", "text/plain", "Expected text chat messages");
    if (!eq(req.model, model_id) and !eq(req.model, "glimmer")) return http.sendResponse(c, "404 Not Found", "text/plain", "Unknown model");
    const limit = req.max_completion_tokens orelse req.max_tokens;
    if (limit == 0 or limit > 32768 or !(req.temperature >= 0 and req.temperature <= 2) or !(req.top_p > 0 and req.top_p <= 1) or req.top_k < 1 or req.top_k > 4096) return http.sendResponse(c, "400 Bad Request", "text/plain", "Invalid sampling or token limits");
    const text = prompt(a, req) catch return http.sendResponse(c, "400 Bad Request", "text/plain", "Only text chat without tools is supported");
    const ids = try tok.encode(a, text);
    if (ids.len + limit > 32768) return http.sendResponse(c, "400 Bad Request", "text/plain", "Context exceeds 32768");
    if (req.stream) {
        try c.writeAll("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
        try event(a, c, .{ .role = "assistant" }, null);
    }
    var answer: std.ArrayList(u8) = .empty;
    var reasoning: std.ArrayList(u8) = .empty;
    var piece: std.ArrayList(u8) = .empty;
    var header = true;
    var thinking = false;
    var count: u32 = 0;
    var last: [1]u32 = undefined;
    var finish: Str = "length";
    while (count < limit) {
        const input: []const u32 = if (count == 0) ids else &last;
        const next = glimmer_next(input.ptr, @intCast(input.len), count == 0, req.temperature, req.top_k, req.top_p);
        if (next < 0) {
            if (req.stream) return error.InferenceFailed;
            return http.sendResponse(c, "500 Internal Server Error", "text/plain", "Inference failed");
        }
        count += 1;
        last[0] = @intCast(next);
        if (next == 200001 or next == 200008) {
            finish = "stop";
            break;
        }
        if (next == tok.specialTokenId("<|eom|>").? or next == tok.specialTokenId("<|start|>").?) {
            header = true;
            piece.clearRetainingCapacity();
            continue;
        }
        if (header and next == tok.specialTokenId("<|message|>").?) {
            thinking = !std.mem.endsWith(u8, piece.items, "to=user");
            header = false;
            piece.clearRetainingCapacity();
            continue;
        }
        try tok.decodeAppend(a, last[0], &piece);
        if (header or !std.unicode.utf8ValidateSlice(piece.items)) continue;
        const data = piece.items;
        if (thinking) try reasoning.appendSlice(a, data) else try answer.appendSlice(a, data);
        if (req.stream) {
            if (thinking) try event(a, c, .{ .reasoning_content = data }, null) else try event(a, c, .{ .content = data }, null);
        }
        piece.clearRetainingCapacity();
    }
    if (req.stream) {
        try event(a, c, struct {}{}, finish);
        return c.writeAll("data: [DONE]\n\n");
    }
    try reply(a, c, "200 OK", .{ .id = "chatcmpl-glimmer", .object = "chat.completion", .model = model_id, .choices = .{.{ .index = 0, .message = .{ .role = "assistant", .content = answer.items, .reasoning_content = reasoning.items }, .finish_reason = finish }}, .usage = .{ .prompt_tokens = ids.len, .completion_tokens = count, .total_tokens = ids.len + count } });
}

pub fn selected(args: []const Str) bool {
    if (eq(args[1], "glimmer")) return true;
    if (!eq(args[1], "serve")) return false;
    for (args[2..], 2..) |arg, i| {
        if (eq(arg, "--model") and i + 1 < args.len)
            return eq(std.fs.path.basename(args[i + 1]), "Muse-Glimmer-1.5-30B-INT4");
    }
    return false;
}

pub fn run(io: std.Io, a: Alloc, args: []const Str) !void {
    if (args.len == 0 or eq(args[0], "--help")) {
        std.debug.print("sushi glimmer --model /absolute/path/to/Muse-Glimmer-1.5-30B-INT4 [--port 8080] [--concurrency N] [--context N] [--prefix-cache-entries N] [--prefix-checkpoint-prompt-end initial|every] [--default-max-tokens N] [--no-dflash] [--dflash-n-draft 0..15] [--no-helion] [--no-helion-attention] [--no-device-optimized-linears] [--kv-storage bf16|q4_gs32_zpf16|q4_1] [--batch-delay-us 0..100000] [--cache-mib N] [--assistant /path/to/assistant] [--no-vision] [--check-tokenizer] [--native-text]\n", .{});
        return;
    }
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var dir: ?Str = null;
    var port: u16 = 8080;
    var check = false;
    var basic = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const flag = args[i];
        if (eq(flag, "--native-text")) {
            basic = true;
            continue;
        }
        if (eq(flag, "--help")) return run(io, a, &.{"--help"});
        if (std.mem.startsWith(u8, flag, "--no-") or eq(flag, "--vision") or eq(flag, "--dflash") or eq(flag, "--helion") or eq(flag, "--helion-attention") or eq(flag, "--device-optimized-linears")) continue;
        if (eq(flag, "--check-tokenizer")) {
            check = true;
            continue;
        }
        i += 1;
        if (i >= args.len) return error.MissingArgument;
        if (eq(flag, "--model")) dir = args[i] else if (eq(flag, "--port")) port = try std.fmt.parseInt(u16, args[i], 10) else if (eq(flag, "--host") and !eq(args[i], host)) return error.InvalidArgument;
    }
    const path = try mem.dupeSentinel(u8, dir orelse return error.MissingModel, 0);
    if (!std.fs.path.isAbsolute(path)) return error.AbsolutePathRequired;
    const cfg = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(mem, "{s}/config.json", .{path}), mem, .limited(1024 * 1024));
    const Config = struct { model_type: Str, quantization_config: struct { quant_method: Str, bits: u32, group_size: u32 }, text_config: struct { num_hidden_layers: u32, hidden_size: u32, max_position_embeddings: u32 } };
    const conf = try std.json.parseFromSliceLeaky(Config, mem, cfg, .{ .ignore_unknown_fields = true });
    if (!eq(conf.model_type, "muse_glimmer") or !eq(conf.quantization_config.quant_method, "fractional_q4") or conf.quantization_config.bits != 4 or conf.quantization_config.group_size != 256 or conf.text_config.num_hidden_layers != 52 or conf.text_config.hidden_size != 6656 or conf.text_config.max_position_embeddings != 1048576) return error.UnsupportedModel;
    var tok = try tokenizer.loadTokenizer(io, a, path);
    defer tok.deinit();
    tok.custom_split = splitWords;
    std.debug.print("Glimmer isolated regex and explicit chat template enabled\n", .{});
    for ([_]Str{ "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|begin_of_text|>" }) |token| if (tok.specialTokenId(token) == null) return error.InvalidTokenizer;
    if (check) {
        const p = try prompt(mem, .{ .messages = &.{.{ .role = "user", .content = "Hello!" }} });
        const ids = try tok.encode(mem, p);
        const probe = try tok.encode(mem, "XMLHttpRequest john's Café 1234567 русский 東京 🐈!\n");
        std.debug.print("probe {any}\n", .{probe});
        std.debug.print("{any}\n", .{ids});
        return;
    }
    if (!basic) return @import("bridge.zig").serve(io, mem, args, path, port, &tok);
    var listener = try http.startListener(host, port);
    defer listener.deinit(io);
    if (glimmer_load(path.ptr) != 0) return error.LoadFailed;
    defer glimmer_free();
    std.debug.print("Glimmer 1.5 INT4 ready on http://127.0.0.1:{d}/v1\n", .{port});
    while (true) {
        const stream = try listener.accept(io);

        var req = std.heap.ArenaAllocator.init(a);
        defer req.deinit();
        var conn: http.Conn = undefined;
        http.Conn.init(&conn, stream, io);
        defer conn.close();
        handle(req.allocator(), &conn, &tok, port) catch |err| std.debug.print("glimmer: {s}\n", .{@errorName(err)});
    }
}
