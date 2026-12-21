//! Native worker ABI. A bounded set of Sushi HTTP handlers can wait on one
//! Metal scheduler. The model thread never touches a socket.
const std = @import("std");
const http = @import("../http_conn.zig");
const head = @import("../http_head.zig");
const routes = @import("../http_routes.zig");
const Tok = @import("../text/tokenizer.zig").Tokenizer;
const Str = []const u8;
const Sink = *const fn (*anyopaque, [*]const u32, usize) callconv(.c) void;

fn encode(tok: *const Tok, bytes: [*]const u8, len: usize, ctx: *anyopaque, sink: Sink) callconv(.c) bool {
    var arena = std.heap.ArenaAllocator.init(std.heap.smp_allocator);
    defer arena.deinit();
    const ids = tok.encode(arena.allocator(), bytes[0..len]) catch return false;
    sink(ctx, ids.ptr, ids.len);
    return true;
}
fn decode(tok: *const Tok, id: u32, dst: [*]u8, limit: usize) callconv(.c) usize {
    var fba = std.heap.FixedBufferAllocator.init(dst[0..limit]);
    var buf: std.ArrayList(u8) = .empty;
    tok.decodeAppend(fba.allocator(), id, &buf) catch return 0;
    return buf.items.len;
}
fn send(c: *http.Conn, status: c_int, data: [*]const u8, len: usize) callconv(.c) bool {
    // On an idle receive, check for a reset without mistaking a TCP
    // write-half shutdown for a dead reader. Only the HTTP thread probes.
    if (status == -1) return !c.peerClosed();
    if (status == 0 or status == 1) {
        if (status == 1) http.sendSseHeaders(c, "glimmer.chat", @import("../http.zig").SSE_ALLOW_HEADERS_DEFAULT) catch return false;
        c.writeAll(data[0..len]) catch return false;
    } else {
        const s: Str = switch (status) {
            200 => "200 OK",
            400 => "400 Bad Request",
            404 => "404 Not Found",
            409 => "409 Conflict",
            413 => "413 Payload Too Large",
            422 => "422 Unprocessable Entity",
            429 => "429 Too Many Requests",
            503 => "503 Service Unavailable",
            else => "500 Internal Server Error",
        };
        http.sendResponse(c, s, "application/json", data[0..len]) catch return false;
    }
    return true;
}
const Init = *const fn ([*:0]const u8, [*:0]const u8, *const Tok, *const @TypeOf(encode), *const @TypeOf(decode)) callconv(.c) bool;
const Handle = *const fn ([*]const u8, usize, [*]const u8, usize, [*]const u8, usize, [*]const u8, usize, *http.Conn, *const @TypeOf(send)) callconv(.c) void;
const Close = *const fn () callconv(.c) void;
var clients: std.atomic.Value(u32) = .init(0);

fn client(io: std.Io, stream: std.Io.net.Stream, port: u16, handle: Handle) void {
    defer _ = clients.fetchSub(1, .monotonic);
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    var c: http.Conn = undefined;
    http.Conn.init(&c, stream, io);
    defer c.close();
    const req = switch (http.readRequestWithin(arena.allocator(), &c, 15000) catch return) {
        .request => |r| r,
        else => return,
    };
    const headers = req.buf[0..req.header_end];
    const line = head.requestLine(headers);
    const path = if (std.mem.indexOfScalar(u8, line.target, '?')) |q| line.target[0..q] else line.target;
    // Session reset and close change server state, and `sushi serve` has no
    // such route to guard, so refuse every foreign origin here.
    const session_route = std.mem.startsWith(u8, path, "/v1/sessions/");
    c.cors_restricted = session_route or routes.restrictsCorsPath(path);
    if (std.mem.eql(u8, line.method, "OPTIONS")) {
        http.sendResponse(&c, "204 No Content", "text/plain", "") catch {};
        return;
    }
    const refused = if (session_route)
        http.crossOriginRefusedHeaders(headers, "127.0.0.1", port, true, null)
    else
        http.crossOriginRefusedForPeer(line.method, path, headers, "127.0.0.1", port, true, null);
    if (refused) {
        http.sendResponse(&c, "403 Forbidden", "text/plain", "Forbidden") catch {};
        return;
    }
    var sid: Str = "";
    for ([_]Str{ "x-executorch-session-id", "session_id", "x-session-affinity" }) |name| {
        var values = head.fields(headers, name);
        if (values.next()) |v| {
            sid = v;
            break;
        }
    }
    const body = req.buf[req.header_end..req.end];
    handle(line.method.ptr, line.method.len, line.target.ptr, line.target.len, body.ptr, body.len, sid.ptr, sid.len, &c, send);
}

pub fn serve(io: std.Io, mem: std.mem.Allocator, args: []const Str, path: [:0]const u8, port: u16, tok: *const Tok) !void {
    const dir = try std.process.executableDirPathAlloc(io, mem);
    const file = try std.fmt.allocPrint(mem, "{s}/libsushi_glimmer.dylib", .{dir});
    var lib = std.DynLib.open(file) catch |err| {
        std.debug.print("Cannot load {s}. Run scripts/build-glimmer-native.sh first.\n", .{file});
        return err;
    };
    defer lib.close();
    const init = lib.lookup(Init, "sushi_glimmer_init") orelse return error.MissingEngine;
    const handle = lib.lookup(Handle, "sushi_glimmer_handle") orelse return error.MissingEngine;
    const close = lib.lookup(Close, "sushi_glimmer_close") orelse return error.MissingEngine;
    const config = try mem.dupeSentinel(u8, try std.json.Stringify.valueAlloc(mem, args, .{}), 0);
    var listener = try http.startListener("127.0.0.1", port);
    defer listener.deinit(io);
    if (!init(path.ptr, config.ptr, tok, encode, decode)) return error.LoadFailed;
    defer close();
    std.debug.print("Native Sushi Glimmer ready on http://127.0.0.1:{d}/v1\n", .{port});
    var group: std.Io.Group = .init;
    defer group.cancel(io);
    while (true) {
        const stream = try listener.accept(io);
        if (clients.fetchAdd(1, .monotonic) < 64) {
            if (group.concurrent(io, client, .{ io, stream, port, handle })) |_| continue else |_| {}
        }
        _ = clients.fetchSub(1, .monotonic);
        var conn: http.Conn = undefined;
        http.Conn.init(&conn, stream, io);
        http.sendResponse(&conn, "503 Service Unavailable", "text/plain", "Busy") catch {};
        conn.close();
    }
}
