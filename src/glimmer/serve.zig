//! CLI entry for Meta's packed fractional_q4 export: checks the model and
//! tokenizer, then hands the listener to the native extension (bridge.zig).
const std = @import("std");
const tokenizer = @import("../text/tokenizer.zig");
const Alloc = std.mem.Allocator;
const Str = []const u8;
const host = "127.0.0.1";
fn eq(a: Str, b: Str) bool {
    return std.mem.eql(u8, a, b);
}

extern fn glimmer_split(bytes: [*]const u8, size: usize, ctx: *anyopaque, word: *const fn (*anyopaque, usize) callconv(.c) bool) bool;

const Split = struct {
    a: Alloc,
    text: Str,
    words: *std.ArrayList(Str),
    start: usize = 0,
    oom: bool = false,

    fn word(ctx: *anyopaque, end: usize) callconv(.c) bool {
        const self: *Split = @ptrCast(@alignCast(ctx));
        self.words.append(self.a, self.text[self.start..end]) catch {
            self.oom = true;
            return false;
        };
        self.start = end;
        return true;
    }
};

fn splitWords(a: Alloc, text: Str, words: *std.ArrayList(Str)) !void {
    var split: Split = .{ .a = a, .text = text, .words = words };
    if (!glimmer_split(text.ptr, text.len, &split, Split.word)) return if (split.oom) error.OutOfMemory else error.InvalidSplit;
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
        std.debug.print("sushi glimmer --model /absolute/path/to/Muse-Glimmer-1.5-30B-INT4 [--port 8080] [--concurrency N] [--context N] [--prefix-cache-entries N] [--prefix-checkpoint-prompt-end initial|every] [--default-max-tokens N] [--no-dflash] [--dflash-n-draft 0..15] [--no-helion] [--no-helion-attention] [--no-device-optimized-linears] [--kv-storage bf16|q4_gs32_zpf16|q4_1] [--batch-delay-us 0..100000] [--cache-mib N] [--assistant /path/to/assistant] [--no-vision] [--check-tokenizer]\n", .{});
        return;
    }
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var dir: ?Str = null;
    var port: u16 = 8080;
    var check = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const flag = args[i];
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
    std.debug.print("Glimmer isolated regex enabled\n", .{});
    for ([_]Str{ "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|begin_of_text|>" }) |token| if (tok.specialTokenId(token) == null) return error.InvalidTokenizer;
    if (check) {
        // tests/glimmer_tokenizer.py compares each line with the release tokenizer.
        const probes = [_]Str{
            "XMLHttpRequest john's Café 1234567 русский 東京 🐈!\n",
            "\u{FEFF}hello",
            "<|start|>user<|message|>\u{FEFF}hello<|eot|>",
            "a\u{FEFF}\u{FEFF} b",
        };
        for (probes) |text| {
            const json = try std.json.Stringify.valueAlloc(mem, text, .{});
            if (tok.encode(mem, text)) |ids|
                std.debug.print("probe\t{s}\t{any}\n", .{ json, ids })
            else |err|
                std.debug.print("probe\t{s}\t{s}\n", .{ json, @errorName(err) });
        }
        return;
    }
    return @import("bridge.zig").serve(io, mem, args, path, port, &tok);
}
