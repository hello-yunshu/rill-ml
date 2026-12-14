//! `rill-pack` CLI: Zig implementation of `crates/rill-runtime/src/bin/rill-pack.rs`.
//!
//! Subcommand surface is identical to the Rust tool (`create`, `verify`,
//! `create-handler`, `inspect-handler`); `inspect` is accepted as an alias for
//! the model `verify` command, which is what prints a model-pack inspection.
//! `sign-index` / `verify-index` are not implemented here: the release-index
//! paths keep using the Rust binary (see `tools/rill-pack-zig/README.md`).

const std = @import("std");
const json = @import("json.zig");
const keys = @import("keys.zig");
const pack = @import("rill_pack.zig");

const usage =
    \\Usage: rill-pack <COMMAND> [OPTIONS]
    \\
    \\Commands:
    \\  create           Create a model package (seed from RILL_SIGNING_KEY_HEX)
    \\  verify           Verify a model package and print its inspection
    \\  inspect          Alias for `verify`
    \\  create-handler   Create a handler package (seed from RILL_SIGNING_KEY_HEX)
    \\  inspect-handler  Verify a handler package and print its inspection
    \\
;

const Failure = struct { message: []const u8 };

fn fail(comptime message: []const u8) Failure {
    return .{ .message = message };
}

const Args = struct {
    values: std.StringHashMapUnmanaged([]const u8) = .empty,

    fn get(self: Args, name: []const u8) ?[]const u8 {
        return self.values.get(name);
    }

    fn require(self: Args, name: []const u8) ![]const u8 {
        return self.get(name) orelse error.MissingArgument;
    }
};

fn parseFlags(alloc: std.mem.Allocator, args: []const [:0]const u8) !Args {
    var parsed: Args = .{};
    var index: usize = 0;
    while (index < args.len) : (index += 1) {
        const argument = args[index];
        if (!std.mem.startsWith(u8, argument, "--")) return error.UnexpectedArgument;
        const name = argument[2..];
        if (index + 1 >= args.len) return error.MissingValue;
        index += 1;
        try parsed.values.put(alloc, name, args[index]);
    }
    return parsed;
}

fn signingKey(environ: *std.process.Environ.Map) !keys.SigningContext {
    const encoded = environ.get("RILL_SIGNING_KEY_HEX") orelse return error.SigningKey;
    const seed = keys.decodeFixed32(encoded) catch return error.SigningKey;
    return keys.SigningContext.fromSeed(seed) catch error.SigningKey;
}

fn publicKey(text: []const u8) ![32]u8 {
    return keys.decodeFixed32(text) catch error.PublicKey;
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.arena.allocator();
    const args = try init.minimal.args.toSlice(alloc);
    if (args.len < 2) {
        try printStdout(init, usage);
        std.process.exit(2);
    }
    const command = args[1];

    // The Rust tool gets `--help`/`--version` from clap. The text cannot be
    // byte-identical, but the success exit code and the stdout stream match.
    if (std.mem.eql(u8, command, "--help") or std.mem.eql(u8, command, "-h") or
        std.mem.eql(u8, command, "help"))
    {
        try printStdout(init, usage);
        return;
    }
    if (std.mem.eql(u8, command, "--version") or std.mem.eql(u8, command, "-V")) {
        var version_buffer: [128]u8 = undefined;
        var version_stdout = std.Io.File.stdout().writer(init.io, &version_buffer);
        version_stdout.interface.print("rill-pack {s}\n", .{pack.runtime_version}) catch {};
        version_stdout.interface.flush() catch {};
        return;
    }

    var stdout_buffer: [1 << 16]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);

    const result: anyerror!void = blk: {
        if (std.mem.eql(u8, command, "create")) {
            const flags = parseFlags(alloc, args[2..]) catch break :blk error.BadUsage;
            const manifest_bytes = readFile(init, alloc, flags.require("manifest") catch break :blk error.BadUsage) catch break :blk error.Io;
            const model_bytes = readFile(init, alloc, flags.require("model") catch break :blk error.BadUsage) catch break :blk error.Io;
            const output = flags.require("output") catch break :blk error.BadUsage;
            const manifest = pack.parseModelManifest(alloc, manifest_bytes) catch |err| break :blk err;
            const signing = signingKey(init.environ_map) catch |err| break :blk err;
            const bytes = pack.createModelPack(alloc, manifest, model_bytes, signing) catch |err| break :blk err;
            writeFile(init, output, bytes) catch break :blk error.Io;
        } else if (std.mem.eql(u8, command, "verify") or std.mem.eql(u8, command, "inspect")) {
            const flags = parseFlags(alloc, args[2..]) catch break :blk error.BadUsage;
            const pack_path = flags.require("pack") catch break :blk error.BadUsage;
            const key = publicKey(flags.require("public-key-hex") catch break :blk error.BadUsage) catch |err| break :blk err;
            const key_id = flags.require("key-id") catch break :blk error.BadUsage;
            const bytes = readFile(init, alloc, pack_path) catch break :blk error.Io;
            error_context = "model package";
            const inspection = pack.loadModelPack(alloc, bytes, key, key_id) catch |err| break :blk err;
            const rendered = pack.writeModelInspection(alloc, inspection) catch break :blk error.Io;
            stdout.interface.writeAll(rendered) catch break :blk error.Io;
            stdout.interface.writeAll("\n") catch break :blk error.Io;
            stdout.interface.flush() catch break :blk error.Io;
        } else if (std.mem.eql(u8, command, "create-handler")) {
            const flags = parseFlags(alloc, args[2..]) catch break :blk error.BadUsage;
            const manifest_path = flags.require("manifest") catch break :blk error.BadUsage;
            const module_path = flags.require("module") catch break :blk error.BadUsage;
            const output = flags.require("output") catch break :blk error.BadUsage;
            const manifest_bytes = readFile(init, alloc, manifest_path) catch break :blk error.Io;
            const module = readFile(init, alloc, module_path) catch break :blk error.Io;
            // The Rust tool injects moduleSha256/moduleSize before parsing the
            // manifest, so the template may omit them.
            const manifest = injectModuleIdentity(alloc, manifest_bytes, module) catch |err| break :blk err;
            const signing = signingKey(init.environ_map) catch |err| break :blk err;
            const bytes = pack.createHandlerPack(alloc, manifest, module, signing) catch |err| break :blk err;
            writeFile(init, output, bytes) catch break :blk error.Io;
        } else if (std.mem.eql(u8, command, "inspect-handler")) {
            const flags = parseFlags(alloc, args[2..]) catch break :blk error.BadUsage;
            const handler_path = flags.require("handler") catch break :blk error.BadUsage;
            const key = publicKey(flags.require("public-key-hex") catch break :blk error.BadUsage) catch |err| break :blk err;
            const key_id = flags.require("key-id") catch break :blk error.BadUsage;
            const bytes = readFile(init, alloc, handler_path) catch break :blk error.Io;
            error_context = "handler package";
            const inspection = pack.loadHandlerPack(alloc, bytes, key, key_id) catch |err| break :blk err;
            const rendered = pack.writeHandlerInspection(alloc, inspection) catch break :blk error.Io;
            stdout.interface.writeAll(rendered) catch break :blk error.Io;
            stdout.interface.writeAll("\n") catch break :blk error.Io;
            stdout.interface.flush() catch break :blk error.Io;
        } else {
            break :blk error.UnknownCommand;
        }
    };

    result catch |err| {
        const message = describe(err);
        var stderr_buffer: [4096]u8 = undefined;
        var stderr = std.Io.File.stderr().writer(init.io, &stderr_buffer);
        if (isPackError(err)) {
            stderr.interface.print("rill-pack: {s} error: {s}\n", .{ error_context, message }) catch {};
        } else {
            stderr.interface.print("rill-pack: {s}\n", .{message}) catch {};
        }
        stderr.interface.flush() catch {};
        std.process.exit(1);
    };
}

/// Namespace prefix for pack errors, matching the Rust tool's error layering.
var error_context: []const u8 = "model package";

fn describe(err: anyerror) []const u8 {
    return switch (err) {
        error.SigningKey => "RILL_SIGNING_KEY_HEX must contain exactly one 32-byte hexadecimal signing seed",
        error.PublicKey => "public key must contain exactly 32 hexadecimal bytes",
        error.RuntimeTooOld => "runtime is older than the manifest requirement",
        error.ModuleDigestMismatch => "handler module SHA-256 mismatch",
        error.Manifest => "invalid manifest",
        error.Json => "JSON error",
        error.Io => "I/O error",
        error.Zip => "zip error",
        error.UnsafePath => "unsafe package path",
        error.Forbidden => "forbidden package file",
        error.Duplicate => "duplicate package file",
        error.Limit => "package exceeded a limit",
        error.Missing, error.MissingOwned => "missing package file",
        error.ChecksumCoverage => "checksum coverage does not exactly match the payload",
        error.Digest => "checksum mismatch",
        error.UnknownKey => "unknown publisher key",
        error.Signature => "signature verification failed",
        error.BadUsage, error.MissingArgument, error.MissingValue => "invalid command line",
        error.UnexpectedArgument => "unexpected argument",
        error.UnknownCommand => "unknown subcommand",
        else => @errorName(err),
    };
}

fn injectModuleIdentity(
    alloc: std.mem.Allocator,
    manifest_bytes: []const u8,
    module: []const u8,
) !pack.HandlerManifest {
    var value = json.parse(alloc, manifest_bytes) catch return error.Json;
    var members = std.ArrayList(json.Member).empty;
    switch (value) {
        .object => |existing| {
            for (existing) |member| {
                if (std.mem.eql(u8, member.key, "moduleSha256")) continue;
                if (std.mem.eql(u8, member.key, "moduleSize")) continue;
                try members.append(alloc, member);
            }
        },
        else => return error.Manifest,
    }
    const digest = try pack.sha256Hex(alloc, module);
    try members.append(alloc, .{ .key = "moduleSha256", .value = .{ .string = digest } });
    try members.append(alloc, .{ .key = "moduleSize", .value = .{ .pos_int = module.len } });
    value = .{ .object = try members.toOwnedSlice(alloc) };
    var buf = json.Buf.init(alloc);
    try json.writeCanonical(&buf, value);
    return pack.parseHandlerManifest(alloc, buf.items());
}

fn readFile(init: std.process.Init, alloc: std.mem.Allocator, path: []const u8) ![]u8 {
    const cwd = std.Io.Dir.cwd();
    return cwd.readFileAlloc(init.io, path, alloc, .limited(256 * 1024 * 1024));
}

fn writeFile(init: std.process.Init, path: []const u8, bytes: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    if (std.fs.path.dirname(path)) |directory| {
        if (directory.len > 0) cwd.createDirPath(init.io, directory) catch {};
    }
    try cwd.writeFile(init.io, .{ .sub_path = path, .data = bytes });
}

fn isPackError(err: anyerror) bool {
    return switch (err) {
        error.Zip,
        error.UnsafePath,
        error.Forbidden,
        error.Duplicate,
        error.Limit,
        error.Missing,
        error.MissingOwned,
        error.ChecksumCoverage,
        error.Digest,
        error.UnknownKey,
        error.Signature,
        error.Manifest,
        error.RuntimeTooOld,
        error.ModuleDigestMismatch,
        => true,
        else => false,
    };
}

fn printStdout(init: std.process.Init, text: []const u8) !void {
    var buffer: [1 << 12]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buffer);
    try writer.interface.writeAll(text);
    try writer.interface.flush();
}
