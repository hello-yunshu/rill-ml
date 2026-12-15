//! `rill-pack` CLI: Zig implementation of `crates/rill-runtime/src/bin/rill-pack.rs`.
//!
//! The subcommand surface mirrors the Rust tool (`create`, `verify`,
//! `create-handler`, `inspect-handler`); `inspect` is accepted as an alias for
//! the model `verify` command, which is what prints a model-pack inspection.
//! `sign-index` / `verify-index` are not implemented here and stay on the Rust
//! binary; they are rejected explicitly instead of being reported as unknown.
//!
//! CLI contract (RL-06), verified against the clap-based reference by
//! `scripts/rill-pack-parity.sh --strict`:
//!   * `--help` / `-h` succeed (exit 0) on the top level and after a
//!     subcommand, printing to stdout; `--version` / `-V` succeed on the top
//!     level only;
//!   * every flag is on a per-subcommand allowlist, `--flag value` and
//!     `--flag=value` are both accepted, a repeated flag is an error (clap's
//!     `Set` action is not "last wins"), and a positional or unknown flag is an
//!     error;
//!   * usage errors exit 2, runtime errors exit 1, help/version exit 0, and
//!     errors go to stderr while results go to stdout;
//!   * output files are written atomically (temp file + rename) so a failed run
//!     never leaves a partial or unsigned pack behind;
//!   * the signing seed is read from `RILL_SIGNING_KEY_HEX` and never printed.

const std = @import("std");
const json = @import("json.zig");
const keys = @import("keys.zig");
const pack = @import("rill_pack.zig");

const top_level_usage =
    \\Build and verify signed Rill model and handler packages
    \\
    \\Usage: rill-pack-zig <COMMAND>
    \\
    \\Commands:
    \\  create           Create a model package. Reads the 32-byte signing seed only from RILL_SIGNING_KEY_HEX
    \\  verify           Verify a model package using one Ed25519 public key
    \\  inspect          Alias for `verify`
    \\  create-handler   Create a handler package. Reads the 32-byte signing seed only from RILL_SIGNING_KEY_HEX
    \\  inspect-handler  Verify a handler package using one Ed25519 public key
    \\  help             Print this message
    \\
    \\Options:
    \\  -h, --help     Print help
    \\  -V, --version  Print version
    \\
;

/// Exit codes. They follow the clap-based reference: a command-line problem is
/// a usage error (2), a failed operation is (1), success is (0).
const exit_success: u8 = 0;
const exit_failure: u8 = 1;
const exit_usage: u8 = 2;

const Flag = struct {
    /// Long name without the leading `--`.
    name: []const u8,
    /// Placeholder shown in usage/help text, e.g. `MANIFEST`.
    value_name: []const u8,
};

const Spec = struct {
    name: []const u8,
    summary: []const u8,
    flags: []const Flag,
};

const create_flags = [_]Flag{
    .{ .name = "manifest", .value_name = "MANIFEST" },
    .{ .name = "model", .value_name = "MODEL" },
    .{ .name = "output", .value_name = "OUTPUT" },
};
const verify_flags = [_]Flag{
    .{ .name = "pack", .value_name = "PACK" },
    .{ .name = "key-id", .value_name = "KEY_ID" },
    .{ .name = "public-key-hex", .value_name = "PUBLIC_KEY_HEX" },
};
const create_handler_flags = [_]Flag{
    .{ .name = "manifest", .value_name = "MANIFEST" },
    .{ .name = "module", .value_name = "MODULE" },
    .{ .name = "output", .value_name = "OUTPUT" },
};
const inspect_handler_flags = [_]Flag{
    .{ .name = "handler", .value_name = "HANDLER" },
    .{ .name = "key-id", .value_name = "KEY_ID" },
    .{ .name = "public-key-hex", .value_name = "PUBLIC_KEY_HEX" },
};

const specs = [_]Spec{
    .{
        .name = "create",
        .summary = "Create a model package. Reads the 32-byte signing seed only from RILL_SIGNING_KEY_HEX",
        .flags = &create_flags,
    },
    .{
        .name = "verify",
        .summary = "Verify a model package using one Ed25519 public key",
        .flags = &verify_flags,
    },
    .{
        .name = "inspect",
        .summary = "Alias for `verify`",
        .flags = &verify_flags,
    },
    .{
        .name = "create-handler",
        .summary = "Create a handler package. Reads the 32-byte signing seed only from RILL_SIGNING_KEY_HEX",
        .flags = &create_handler_flags,
    },
    .{
        .name = "inspect-handler",
        .summary = "Verify a handler package using one Ed25519 public key",
        .flags = &inspect_handler_flags,
    },
};

/// Subcommands that exist in the Rust reference but are Rust-only here.
const rust_only_commands = [_][]const u8{ "sign-index", "verify-index" };

const Args = struct {
    values: std.StringHashMapUnmanaged([]const u8) = .empty,

    fn get(self: Args, name: []const u8) ?[]const u8 {
        return self.values.get(name);
    }
};

fn findSpec(name: []const u8) ?Spec {
    for (specs) |spec| {
        if (std.mem.eql(u8, spec.name, name)) return spec;
    }
    return null;
}

fn writeStderr(init: std.process.Init, text: []const u8) void {
    var buffer: [1 << 12]u8 = undefined;
    var stderr = std.Io.File.stderr().writer(init.io, &buffer);
    stderr.interface.writeAll(text) catch {};
    stderr.interface.flush() catch {};
}

fn writeStdout(init: std.process.Init, text: []const u8) void {
    var buffer: [1 << 12]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buffer);
    writer.interface.writeAll(text) catch {};
    writer.interface.flush() catch {};
}

fn usageFail(init: std.process.Init, comptime format: []const u8, arguments: anytype) noreturn {
    var buffer: [1 << 12]u8 = undefined;
    var stderr = std.Io.File.stderr().writer(init.io, &buffer);
    stderr.interface.print(format, arguments) catch {};
    stderr.interface.flush() catch {};
    std.process.exit(exit_usage);
}

/// "Usage: rill-pack-zig <command> --flag <VALUE> …" for the usage-error tail.
fn usageLine(buffer: []u8, spec: ?Spec) []const u8 {
    var writer = std.Io.Writer.fixed(buffer);
    if (spec) |command| {
        writer.print("Usage: rill-pack-zig {s}", .{command.name}) catch {};
        for (command.flags) |flag| {
            writer.print(" --{s} <{s}>", .{ flag.name, flag.value_name }) catch {};
        }
    } else {
        writer.print("Usage: rill-pack-zig <COMMAND>", .{}) catch {};
    }
    return writer.buffered();
}

/// Print `message` and the clap-style hint without a usage line (clap omits it
/// for a flag that is missing its value), then exit 2.
fn usageErrorOnly(init: std.process.Init, message: []const u8) noreturn {
    usageFail(init, "error: {s}\n\nFor more information, try '--help'.\n", .{message});
}

/// Print `message`, the command usage line and the clap-style hint, then exit 2.
fn usageError(init: std.process.Init, message: []const u8, spec: ?Spec) noreturn {
    var line_buffer: [512]u8 = undefined;
    usageFail(init, "error: {s}\n\n{s}\n\nFor more information, try '--help'.\n", .{
        message,
        usageLine(&line_buffer, spec),
    });
}

fn commandUsage(init: std.process.Init, spec: Spec) void {
    var buffer: [1 << 12]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &buffer);
    const out = &stdout.interface;
    out.print("{s}\n\nUsage: rill-pack-zig {s}", .{ spec.summary, spec.name }) catch {};
    for (spec.flags) |flag| {
        out.print(" --{s} <{s}>", .{ flag.name, flag.value_name }) catch {};
    }
    out.print("\n\nOptions:\n  -h, --help  Print help\n", .{}) catch {};
    for (spec.flags) |flag| {
        out.print("      --{s} <{s}>\n", .{ flag.name, flag.value_name }) catch {};
    }
    out.flush() catch {};
}

fn isHelp(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h");
}

fn isVersion(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "--version") or std.mem.eql(u8, arg, "-V");
}

fn flagFor(spec: Spec, name: []const u8) ?Flag {
    for (spec.flags) |flag| {
        if (std.mem.eql(u8, flag.name, name)) return flag;
    }
    return null;
}

fn looksLikeFlag(arg: []const u8) bool {
    return arg.len > 1 and arg[0] == '-';
}

/// Parse the subcommand arguments against the allowlist.
///
/// Every failure is a usage error: it is reported on stderr and exits 2, the
/// same way clap reports an unknown, repeated or value-less argument.
fn parseFlags(
    init: std.process.Init,
    alloc: std.mem.Allocator,
    spec: Spec,
    args: []const [:0]const u8,
) Args {
    var parsed: Args = .{};
    var index: usize = 0;
    while (index < args.len) : (index += 1) {
        const argument = args[index];
        if (isHelp(argument)) {
            commandUsage(init, spec);
            std.process.exit(exit_success);
        }
        if (!std.mem.startsWith(u8, argument, "--")) {
            var message_buffer: [256]u8 = undefined;
            const message = std.fmt.bufPrint(&message_buffer, "unexpected argument '{s}' found", .{argument}) catch "unexpected argument";
            usageError(init, message, spec);
        }
        const body = argument[2..];
        if (body.len == 0) {
            var message_buffer: [256]u8 = undefined;
            const message = std.fmt.bufPrint(&message_buffer, "unexpected argument '{s}' found", .{argument}) catch "unexpected argument";
            usageError(init, message, spec);
        }
        var name: []const u8 = body;
        var inline_value: ?[]const u8 = null;
        if (std.mem.indexOfScalar(u8, body, '=')) |separator| {
            name = body[0..separator];
            inline_value = body[separator + 1 ..];
        }
        const flag = flagFor(spec, name) orelse {
            var message_buffer: [256]u8 = undefined;
            const message = std.fmt.bufPrint(&message_buffer, "unexpected argument '{s}' found", .{argument}) catch "unexpected argument";
            usageError(init, message, spec);
        };
        if (parsed.values.contains(flag.name)) {
            var message_buffer: [256]u8 = undefined;
            const message = std.fmt.bufPrint(
                &message_buffer,
                "the argument '--{s} <{s}>' cannot be used multiple times",
                .{ flag.name, flag.value_name },
            ) catch "argument cannot be used multiple times";
            usageError(init, message, spec);
        }
        var value: []const u8 = undefined;
        if (inline_value) |attached| {
            if (attached.len == 0) {
                var empty_buffer: [256]u8 = undefined;
                const empty = std.fmt.bufPrint(
                    &empty_buffer,
                    "a value is required for '--{s} <{s}>' but none was supplied",
                    .{ flag.name, flag.value_name },
                ) catch "a value is required";
                usageErrorOnly(init, empty);
            }
            value = attached;
        } else {
            if (index + 1 >= args.len or looksLikeFlag(args[index + 1])) {
                var missing_buffer: [256]u8 = undefined;
                const missing = std.fmt.bufPrint(
                    &missing_buffer,
                    "a value is required for '--{s} <{s}>' but none was supplied",
                    .{ flag.name, flag.value_name },
                ) catch "a value is required";
                usageErrorOnly(init, missing);
            }
            index += 1;
            value = args[index];
        }
        parsed.values.put(alloc, flag.name, value) catch usageFail(init, "error: out of memory\n", .{});
    }
    var missing_any = false;
    for (spec.flags) |flag| {
        if (!parsed.values.contains(flag.name)) missing_any = true;
    }
    if (missing_any) {
        var line_buffer: [512]u8 = undefined;
        var buffer: [1 << 12]u8 = undefined;
        var stderr = std.Io.File.stderr().writer(init.io, &buffer);
        stderr.interface.print("error: the following required arguments were not provided:\n", .{}) catch {};
        for (spec.flags) |missing| {
            if (parsed.values.contains(missing.name)) continue;
            stderr.interface.print("  --{s} <{s}>\n", .{ missing.name, missing.value_name }) catch {};
        }
        stderr.interface.print("\n{s}\n\nFor more information, try '--help'.\n", .{usageLine(&line_buffer, spec)}) catch {};
        stderr.interface.flush() catch {};
        std.process.exit(exit_usage);
    }
    return parsed;
}

fn signingKey(environ: *std.process.Environ.Map) Error!keys.SigningContext {
    const encoded = environ.get("RILL_SIGNING_KEY_HEX") orelse return error.SigningKey;
    const seed = keys.decodeFixed32(encoded) catch return error.SigningKey;
    return keys.SigningContext.fromSeed(seed) catch error.SigningKey;
}

fn publicKey(text: []const u8) Error![32]u8 {
    return keys.decodeFixed32(text) catch error.PublicKey;
}

const Error = error{
    SigningKey,
    PublicKey,
    BadUsage,
    Io,
};

pub fn main(init: std.process.Init) !void {
    const alloc = init.arena.allocator();
    const args = try init.minimal.args.toSlice(alloc);
    if (args.len < 2) {
        // clap prints "Usage:" for a missing subcommand and exits 2.
        usageFail(init, "{s}\n", .{top_level_usage});
    }
    const command = args[1];

    if (isHelp(command) or std.mem.eql(u8, command, "help")) {
        writeStdout(init, top_level_usage);
        std.process.exit(exit_success);
    }
    if (isVersion(command)) {
        var version_buffer: [128]u8 = undefined;
        var version_stdout = std.Io.File.stdout().writer(init.io, &version_buffer);
        version_stdout.interface.print("rill-pack-zig {s}\n", .{pack.runtime_version}) catch {
            std.process.exit(exit_failure);
        };
        version_stdout.interface.flush() catch {
            std.process.exit(exit_failure);
        };
        std.process.exit(exit_success);
    }

    for (rust_only_commands) |name| {
        if (std.mem.eql(u8, command, name)) {
            // The release-index commands keep their Rust implementation. Say so
            // explicitly instead of reporting an unknown subcommand, so an
            // operator is never silently left without the capability.
            usageFail(
                init,
                "error: '{s}' is provided by the Rust reference build (cargo build -p rill-runtime --bin rill-pack)\n" ++
                    "       the Zig implementation covers create / verify / create-handler / inspect-handler\n",
                .{name},
            );
        }
    }

    const spec = findSpec(command) orelse {
        var message_buffer: [256]u8 = undefined;
        const message = std.fmt.bufPrint(
            &message_buffer,
            "unrecognized subcommand '{s}'",
            .{command},
        ) catch "unrecognized subcommand";
        usageError(init, message, null);
    };

    var stdout_buffer: [1 << 16]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);

    const result: anyerror!void = blk: {
        const flags = parseFlags(init, alloc, spec, args[2..]);
        if (std.mem.eql(u8, command, "create")) {
            const manifest_bytes = readPackFile(init, alloc, flags.get("manifest").?) catch |err| break :blk err;
            const model_bytes = readPackFile(init, alloc, flags.get("model").?) catch |err| break :blk err;
            const manifest = pack.parseModelManifest(alloc, manifest_bytes) catch |err| break :blk err;
            const signing = signingKey(init.environ_map) catch |err| break :blk err;
            const bytes = pack.createModelPack(alloc, manifest, model_bytes, signing) catch |err| break :blk err;
            writePackFile(init, flags.get("output").?, bytes) catch |err| break :blk err;
        } else if (std.mem.eql(u8, command, "verify") or std.mem.eql(u8, command, "inspect")) {
            const key = publicKey(flags.get("public-key-hex").?) catch |err| break :blk err;
            const key_id = flags.get("key-id").?;
            const bytes = readPackFile(init, alloc, flags.get("pack").?) catch |err| break :blk err;
            error_context = "model package";
            const inspection = pack.loadModelPack(alloc, bytes, key, key_id) catch |err| break :blk err;
            const rendered = pack.writeModelInspection(alloc, inspection) catch break :blk error.Io;
            stdout.interface.writeAll(rendered) catch break :blk error.Io;
            stdout.interface.writeAll("\n") catch break :blk error.Io;
            stdout.interface.flush() catch break :blk error.Io;
        } else if (std.mem.eql(u8, command, "create-handler")) {
            const manifest_bytes = readPackFile(init, alloc, flags.get("manifest").?) catch |err| break :blk err;
            const module = readPackFile(init, alloc, flags.get("module").?) catch |err| break :blk err;
            // The Rust tool injects moduleSha256/moduleSize before parsing the
            // manifest, so the template may omit them.
            const manifest = injectModuleIdentity(alloc, manifest_bytes, module) catch |err| break :blk err;
            const signing = signingKey(init.environ_map) catch |err| break :blk err;
            const bytes = pack.createHandlerPack(alloc, manifest, module, signing) catch |err| break :blk err;
            writePackFile(init, flags.get("output").?, bytes) catch |err| break :blk err;
        } else if (std.mem.eql(u8, command, "inspect-handler")) {
            const key = publicKey(flags.get("public-key-hex").?) catch |err| break :blk err;
            const key_id = flags.get("key-id").?;
            const bytes = readPackFile(init, alloc, flags.get("handler").?) catch |err| break :blk err;
            error_context = "handler package";
            const inspection = pack.loadHandlerPack(alloc, bytes, key, key_id) catch |err| break :blk err;
            const rendered = pack.writeHandlerInspection(alloc, inspection) catch break :blk error.Io;
            stdout.interface.writeAll(rendered) catch break :blk error.Io;
            stdout.interface.writeAll("\n") catch break :blk error.Io;
            stdout.interface.flush() catch break :blk error.Io;
        } else {
            break :blk error.BadUsage;
        }
    };

    result catch |err| {
        var stderr_buffer: [4096]u8 = undefined;
        var stderr = std.Io.File.stderr().writer(init.io, &stderr_buffer);
        const message = describe(err);
        if (isPackError(err)) {
            stderr.interface.print("rill-pack-zig: {s} error: {s}\n", .{ error_context, message }) catch {};
        } else if (err == error.Io) {
            // Include the underlying reason (e.g. FileNotFound) as diagnostics;
            // the category prefix matches the reference message.
            stderr.interface.print("rill-pack: {s}: {s}\n", .{ message, io_detail orelse "unknown" }) catch {};
        } else {
            stderr.interface.print("rill-pack: {s}\n", .{message}) catch {};
        }
        stderr.interface.flush() catch {};
        std.process.exit(exit_failure);
    };
    std.process.exit(exit_success);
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
        error.BadUsage => "invalid command line",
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

/// Underlying cause of the last I/O failure (e.g. `FileNotFound`), reported
/// next to the "I/O error" category the reference prints.
var io_detail: ?[]const u8 = null;

fn readPackFile(init: std.process.Init, alloc: std.mem.Allocator, path: []const u8) Error![]u8 {
    const cwd = std.Io.Dir.cwd();
    return cwd.readFileAlloc(init.io, path, alloc, .limited(256 * 1024 * 1024)) catch |err| {
        io_detail = @errorName(err);
        return error.Io;
    };
}

fn writePackFile(init: std.process.Init, path: []const u8, bytes: []const u8) Error!void {
    writeFile(init, path, bytes) catch |err| {
        io_detail = @errorName(err);
        return error.Io;
    };
}

/// Write `bytes` to `path` atomically.
///
/// The pack is written through `Io.Dir.createFileAtomic`, synced to disk and
/// then renamed over the destination, so an interrupted or failing run can
/// never leave a truncated archive or a pack whose signature was not written
/// yet (RL-06). A pre-existing file keeps its old contents on failure.
fn writeFile(init: std.process.Init, path: []const u8, bytes: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    if (std.fs.path.dirname(path)) |directory| {
        if (directory.len > 0) cwd.createDirPath(init.io, directory) catch {};
    }
    var atomic = try cwd.createFileAtomic(init.io, path, .{ .replace = true });
    defer atomic.deinit(init.io);
    try atomic.file.writeStreamingAll(init.io, bytes);
    try atomic.file.sync(init.io);
    try atomic.replace(init.io);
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
