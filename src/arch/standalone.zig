//! Opt-in servers with a dedicated runtime own the entire connection lifetime.
//! Keep the CLI agnostic to model names and leave ordinary dispatch untouched.
const std = @import("std");
const registry = @import("registry.zig");

pub fn dispatch(io: std.Io, allocator: std.mem.Allocator, args: []const []const u8) !bool {
    inline for (registry.standalone_servers) |server| {
        if (server.selected(args)) {
            try server.run(io, allocator, args[2..]);
            return true;
        }
    }
    return false;
}
