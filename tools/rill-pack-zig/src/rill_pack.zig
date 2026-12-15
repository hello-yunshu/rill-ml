//! Zig implementation of `rill-pack` (RillML signed model/handler pack tooling).
//!
//! Scope: `create`, `verify` (the Rust command that prints the model-pack
//! inspection), `create-handler`, `inspect-handler`. The release-index
//! subcommands (`sign-index` / `verify-index`) remain Rust-only; see
//! `tools/rill-pack-zig/README.md`.
//!
//! Byte contract, all validated against the Rust reference by
//! `scripts/rill-pack-parity.sh`:
//!   * `manifest.json` and `checksums.json` are `serde_json::to_vec_pretty`
//!     output with struct field order, i.e. identical bytes to the Rust tool;
//!   * the signature covers `canonical(manifest) || "\n" || canonical(checksums)`;
//!   * archive layout, limits and validation order follow `rill-runtime`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const json = @import("json.zig");
const zip = @import("zip.zig");
const keys = @import("keys.zig");
const semver = @import("semver.zig");
const build_options = @import("build_options");

/// The crate version of the reference (`rill-runtime`) implementation the byte
/// contract was taken from. `minRuntimeVersion` is compared against this value;
/// it is injected from `tools/rill-pack-zig/version.txt`, which
/// `scripts/build-rill-pack.sh` keeps equal to the workspace version.
pub const runtime_version = build_options.version;

pub const Error = error{
    Io,
    Json,
    Zip,
    UnsafePath,
    Forbidden,
    Duplicate,
    Limit,
    Missing,
    MissingOwned,
    ChecksumCoverage,
    Digest,
    UnknownKey,
    Signature,
    Manifest,
    RuntimeTooOld,
    ModuleDigestMismatch,
    PublicKey,
    SigningKey,
};

/// Map a ZIP-layer failure onto the archive error the Rust reader would report.
fn mapZip(err: anyerror) Error {
    return switch (err) {
        zip.Error.UnsafePath => Error.UnsafePath,
        zip.Error.Duplicate => Error.Duplicate,
        zip.Error.Limit => Error.Limit,
        else => Error.Zip,
    };
}

pub const Limits = struct {
    max_files: usize,
    max_file_bytes: u64,
    max_total_bytes: u64,
    max_compressed_total_bytes: u64,
    max_compression_ratio: u64,
};

pub const model_limits = Limits{
    .max_files = 8,
    .max_file_bytes = 256 * 1024,
    .max_total_bytes = 1024 * 1024,
    .max_compressed_total_bytes = 8 * 1024 * 1024,
    .max_compression_ratio = 100,
};

pub const handler_limits = Limits{
    .max_files = 8,
    .max_file_bytes = 4 * 1024 * 1024,
    .max_total_bytes = 16 * 1024 * 1024,
    .max_compressed_total_bytes = 8 * 1024 * 1024,
    .max_compression_ratio = 100,
};

pub const manifest_path = "manifest.json";
pub const checksums_path = "checksums.json";
pub const signature_path = "META-INF/signature.ed25519";
const model_path = "model.json";
const module_path = "handler.wasm";

const model_allowed = [_][]const u8{ manifest_path, model_path, checksums_path, signature_path };
const handler_allowed = [_][]const u8{ manifest_path, module_path, checksums_path, signature_path };

// ---------------------------------------------------------------------------
// Manifest model
// ---------------------------------------------------------------------------

pub const ModelManifest = struct {
    format_version: u32,
    id: []const u8,
    version: []const u8,
    runtime_api_version: u32,
    min_runtime_version: []const u8,
    publisher_key_id: []const u8,
    capabilities: []const []const u8,
};

pub const HandlerManifest = struct {
    format_version: u32,
    id: []const u8,
    version: []const u8,
    handler_api_version: u32,
    min_runtime_version: []const u8,
    publisher_key_id: []const u8,
    capabilities: []const []const u8,
    module_sha256: []const u8,
    module_size: u64,
};

/// Field lookup with `serde`'s error layering: a missing field or a value of
/// the wrong JSON type is a *deserialisation* error (`Json`, which is what the
/// reference surfaces from `serde_json::from_slice` into the manifest struct),
/// while a value that deserialises but violates the shape contract is
/// `Manifest` (the reference's `validate_shape`). Keeping the two apart means
/// the same input fails in the same category on both sides (RL-03).
fn requireField(value: json.Value, key: []const u8, comptime expected: []const u8) Error!json.Value {
    const field = value.get(key) orelse return Error.Json;
    switch (field) {
        .pos_int => {
            if (comptime !std.mem.eql(u8, expected, "int")) return Error.Json;
        },
        .string => {
            if (comptime !std.mem.eql(u8, expected, "string")) return Error.Json;
        },
        .array => {
            if (comptime !std.mem.eql(u8, expected, "array")) return Error.Json;
        },
        else => return Error.Json,
    }
    return field;
}

fn requireU32(value: json.Value, key: []const u8) Error!u32 {
    const field = try requireField(value, key, "int");
    if (field.pos_int > std.math.maxInt(u32)) return Error.Manifest;
    return @intCast(field.pos_int);
}

fn requireU64(value: json.Value, key: []const u8) Error!u64 {
    const field = try requireField(value, key, "int");
    return field.pos_int;
}

fn requireString(value: json.Value, key: []const u8) Error![]const u8 {
    const field = try requireField(value, key, "string");
    return field.string;
}

fn requireStringArray(alloc: Allocator, value: json.Value, key: []const u8) Error![]const []const u8 {
    const field = try requireField(value, key, "array");
    const out = alloc.alloc([]const u8, field.array.len) catch return Error.Json;
    for (field.array, 0..) |item, index| {
        out[index] = switch (item) {
            .string => |s| s,
            else => return Error.Json,
        };
    }
    return out;
}

/// `serde(deny_unknown_fields)`: any extra key rejects the document.
fn denyUnknown(value: json.Value, allowed: []const []const u8) Error!void {
    switch (value) {
        .object => |members| {
            for (members) |member| {
                var known = false;
                for (allowed) |name| {
                    if (std.mem.eql(u8, member.key, name)) {
                        known = true;
                        break;
                    }
                }
                // `serde(deny_unknown_fields)` reports this through serde_json,
                // so it stays in the Json category.
                if (!known) return Error.Json;
            }
        },
        else => return Error.Json,
    }
}

pub fn validateCapabilities(capabilities: []const []const u8) Error!void {
    if (capabilities.len == 0 or capabilities.len > 32) return Error.Manifest;
    for (capabilities) |capability| {
        if (capability.len == 0 or capability.len > 96) return Error.Manifest;
    }
    for (capabilities, 0..) |capability, index| {
        for (capabilities[0..index]) |previous| {
            if (std.mem.eql(u8, previous, capability)) return Error.Manifest;
        }
    }
}

pub fn parseModelManifest(alloc: Allocator, bytes: []const u8) Error!ModelManifest {
    const value = json.parseTyped(alloc, bytes) catch return Error.Json;
    return modelManifestFromValue(alloc, value);
}

fn modelManifestFromValue(alloc: Allocator, value: json.Value) Error!ModelManifest {
    try denyUnknown(value, &.{
        "formatVersion",          "id",
        "version",                "runtimeApiVersion",
        "minRuntimeVersion",      "publisherKeyId",
        "capabilities",
    });
    const manifest = ModelManifest{
        .format_version = try requireU32(value, "formatVersion"),
        .id = try requireString(value, "id"),
        .version = try requireString(value, "version"),
        .runtime_api_version = try requireU32(value, "runtimeApiVersion"),
        .min_runtime_version = try requireString(value, "minRuntimeVersion"),
        .publisher_key_id = try requireString(value, "publisherKeyId"),
        .capabilities = try requireStringArray(alloc, value, "capabilities"),
    };
    try validateModelShape(manifest);
    return manifest;
}

pub fn parseHandlerManifest(alloc: Allocator, bytes: []const u8) Error!HandlerManifest {
    const value = json.parseTyped(alloc, bytes) catch return Error.Json;
    return handlerManifestFromValue(alloc, value);
}

fn handlerManifestFromValue(alloc: Allocator, value: json.Value) Error!HandlerManifest {
    try denyUnknown(value, &.{
        "formatVersion",     "id",
        "version",           "handlerApiVersion",
        "minRuntimeVersion", "publisherKeyId",
        "capabilities",      "moduleSha256",
        "moduleSize",
    });
    const manifest = HandlerManifest{
        .format_version = try requireU32(value, "formatVersion"),
        .id = try requireString(value, "id"),
        .version = try requireString(value, "version"),
        .handler_api_version = try requireU32(value, "handlerApiVersion"),
        .min_runtime_version = try requireString(value, "minRuntimeVersion"),
        .publisher_key_id = try requireString(value, "publisherKeyId"),
        .capabilities = try requireStringArray(alloc, value, "capabilities"),
        .module_sha256 = try requireString(value, "moduleSha256"),
        .module_size = try requireU64(value, "moduleSize"),
    };
    try validateHandlerShape(manifest);
    return manifest;
}

pub fn validateModelShape(manifest: ModelManifest) Error!void {
    if (manifest.format_version != 1) return Error.Manifest;
    if (manifest.runtime_api_version != 2) return Error.Manifest;
    if (manifest.id.len == 0 or manifest.id.len > 96) return Error.Manifest;
    if (manifest.version.len == 0 or manifest.version.len > 48) return Error.Manifest;
    if (manifest.publisher_key_id.len == 0 or manifest.publisher_key_id.len > 96) return Error.Manifest;
    try validateCapabilities(manifest.capabilities);
}

pub fn validateHandlerShape(manifest: HandlerManifest) Error!void {
    if (manifest.format_version != 1) return Error.Manifest;
    if (manifest.handler_api_version != 1) return Error.Manifest;
    if (manifest.id.len == 0 or manifest.id.len > 96) return Error.Manifest;
    if (manifest.version.len == 0 or manifest.version.len > 48) return Error.Manifest;
    if (manifest.publisher_key_id.len == 0 or manifest.publisher_key_id.len > 96) return Error.Manifest;
    if (manifest.min_runtime_version.len == 0 or manifest.min_runtime_version.len > 48) {
        return Error.Manifest;
    }
    try validateCapabilities(manifest.capabilities);
    if (manifest.module_sha256.len != 64) return Error.Manifest;
    for (manifest.module_sha256) |byte| {
        if (!std.ascii.isHex(byte)) return Error.Manifest;
    }
    if (manifest.module_size == 0 or manifest.module_size > 4 * 1024 * 1024) return Error.Manifest;
}

// ---------------------------------------------------------------------------
// Pretty-printed manifest / checksums bytes
// ---------------------------------------------------------------------------

pub fn modelManifestBytes(alloc: Allocator, manifest: ModelManifest) ![]u8 {
    var members = [_]json.Member{
        .{ .key = "formatVersion", .value = .{ .pos_int = manifest.format_version } },
        .{ .key = "id", .value = .{ .string = manifest.id } },
        .{ .key = "version", .value = .{ .string = manifest.version } },
        .{ .key = "runtimeApiVersion", .value = .{ .pos_int = manifest.runtime_api_version } },
        .{ .key = "minRuntimeVersion", .value = .{ .string = manifest.min_runtime_version } },
        .{ .key = "publisherKeyId", .value = .{ .string = manifest.publisher_key_id } },
        .{ .key = "capabilities", .value = try stringArrayValue(alloc, manifest.capabilities) },
    };
    var buf = json.Buf.init(alloc);
    try json.writePrettyOrdered(&buf, &members, 0);
    return buf.list.toOwnedSlice(alloc);
}

pub fn handlerManifestBytes(alloc: Allocator, manifest: HandlerManifest) ![]u8 {
    var members = [_]json.Member{
        .{ .key = "formatVersion", .value = .{ .pos_int = manifest.format_version } },
        .{ .key = "id", .value = .{ .string = manifest.id } },
        .{ .key = "version", .value = .{ .string = manifest.version } },
        .{ .key = "handlerApiVersion", .value = .{ .pos_int = manifest.handler_api_version } },
        .{ .key = "minRuntimeVersion", .value = .{ .string = manifest.min_runtime_version } },
        .{ .key = "publisherKeyId", .value = .{ .string = manifest.publisher_key_id } },
        .{ .key = "capabilities", .value = try stringArrayValue(alloc, manifest.capabilities) },
        .{ .key = "moduleSha256", .value = .{ .string = manifest.module_sha256 } },
        .{ .key = "moduleSize", .value = .{ .pos_int = manifest.module_size } },
    };
    var buf = json.Buf.init(alloc);
    try json.writePrettyOrdered(&buf, &members, 0);
    return buf.list.toOwnedSlice(alloc);
}

fn stringArrayValue(alloc: Allocator, items: []const []const u8) !json.Value {
    const values = try alloc.alloc(json.Value, items.len);
    for (items, 0..) |item, index| values[index] = .{ .string = item };
    return .{ .array = values };
}

fn checksumBytes(alloc: Allocator, manifest_digest: []const u8, payload_name: []const u8, payload_digest: []const u8) ![]u8 {
    const files = try alloc.alloc(json.Member, 2);
    files[0] = .{ .key = manifest_path, .value = .{ .string = manifest_digest } };
    files[1] = .{ .key = payload_name, .value = .{ .string = payload_digest } };
    var members = [_]json.Member{
        .{ .key = "schemaVersion", .value = .{ .pos_int = 1 } },
        .{ .key = "files", .value = .{ .object = files } },
    };
    var buf = json.Buf.init(alloc);
    try json.writePrettyOrdered(&buf, &members, 0);
    return buf.list.toOwnedSlice(alloc);
}

// ---------------------------------------------------------------------------
// Canonical JSON of an arbitrary document (for the signature payload)
// ---------------------------------------------------------------------------

fn canonicalize(alloc: Allocator, bytes: []const u8) ![]u8 {
    const value = json.parse(alloc, bytes) catch return Error.Json;
    var buf = json.Buf.init(alloc);
    try json.writeCanonical(&buf, value);
    return buf.list.toOwnedSlice(alloc);
}

fn signingMessage(alloc: Allocator, manifest_bytes: []const u8, checksum_bytes: []const u8) ![]u8 {
    const manifest_canonical = try canonicalize(alloc, manifest_bytes);
    const checksum_canonical = try canonicalize(alloc, checksum_bytes);
    var message = try alloc.alloc(u8, manifest_canonical.len + 1 + checksum_canonical.len);
    @memcpy(message[0..manifest_canonical.len], manifest_canonical);
    message[manifest_canonical.len] = '\n';
    @memcpy(message[manifest_canonical.len + 1 ..], checksum_canonical);
    return message;
}

pub fn sha256Hex(alloc: Allocator, bytes: []const u8) ![]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return keys.hexEncode(alloc, &digest);
}

// ---------------------------------------------------------------------------
// Build
// ---------------------------------------------------------------------------

fn buildSignedArchive(
    alloc: Allocator,
    manifest_bytes: []const u8,
    payload_name: []const u8,
    payload_bytes: []const u8,
    signing: keys.SigningContext,
) ![]u8 {
    const manifest_digest = try sha256Hex(alloc, manifest_bytes);
    const payload_digest = try sha256Hex(alloc, payload_bytes);
    const checksums = try checksumBytes(alloc, manifest_digest, payload_name, payload_digest);
    const message = try signingMessage(alloc, manifest_bytes, checksums);
    const signature = try signing.sign(message);

    const entries = [_]zip.NamedBytes{
        .{ .name = manifest_path, .bytes = manifest_bytes },
        .{ .name = payload_name, .bytes = payload_bytes },
        .{ .name = checksums_path, .bytes = checksums },
        .{ .name = signature_path, .bytes = &signature },
    };
    return zip.writeArchive(alloc, &entries);
}

pub fn createModelPack(
    alloc: Allocator,
    manifest: ModelManifest,
    model_bytes_input: []const u8,
    signing: keys.SigningContext,
) ![]u8 {
    try validateModelShape(manifest);
    const manifest_bytes = try modelManifestBytes(alloc, manifest);
    const model = json.parse(alloc, model_bytes_input) catch return Error.Json;
    var model_buf = json.Buf.init(alloc);
    try json.writePrettyValue(&model_buf, model);
    const model_bytes = model_buf.items();
    _ = canonicalize(alloc, manifest_bytes) catch return Error.Json;
    return buildSignedArchive(alloc, manifest_bytes, model_path, model_bytes, signing);
}

pub fn createHandlerPack(
    alloc: Allocator,
    manifest: HandlerManifest,
    module: []const u8,
    signing: keys.SigningContext,
) ![]u8 {
    try validateHandlerShape(manifest);
    const actual = try sha256Hex(alloc, module);
    if (!std.mem.eql(u8, actual, manifest.module_sha256)) return Error.ModuleDigestMismatch;
    if (module.len != manifest.module_size) return Error.Manifest;
    const manifest_bytes = try handlerManifestBytes(alloc, manifest);
    return buildSignedArchive(alloc, manifest_bytes, module_path, module, signing);
}

// ---------------------------------------------------------------------------
// Read / verify
// ---------------------------------------------------------------------------

const Archive = struct {
    manifest_bytes: []const u8,
    payload_bytes: []const u8,
    checksums_bytes: []const u8,
    signature_bytes: []const u8,
};

/// Read the archive and enforce the same limits/order as `read_archive`.
fn readArchive(
    alloc: Allocator,
    bytes: []const u8,
    allowed: []const []const u8,
    limits: Limits,
) !Archive {
    const entries = zip.readCentralDirectory(alloc, bytes, limits.max_files) catch |err| return mapZip(err);
    if (entries.len > limits.max_files) return Error.Limit;
    var total: u64 = 0;
    var compressed_total: u64 = 0;
    var manifest_bytes: ?[]const u8 = null;
    var payload_bytes: ?[]const u8 = null;
    var checksums_bytes: ?[]const u8 = null;
    var signature_bytes: ?[]const u8 = null;

    for (entries) |entry| {
        if (zip.isDirectory(entry.name)) continue;
        try validatePath(entry.name);
        var allowed_entry = false;
        for (allowed) |name| {
            if (std.mem.eql(u8, name, entry.name)) {
                allowed_entry = true;
                break;
            }
        }
        if (!allowed_entry) return Error.Forbidden;
        if (entry.uncompressed_size > limits.max_file_bytes) return Error.Limit;
        if (entry.compressed_size > 0) {
            const cap = std.math.mul(u64, entry.compressed_size, limits.max_compression_ratio) catch
                return Error.Limit;
            if (entry.uncompressed_size > cap) return Error.Limit;
        }
        total = std.math.add(u64, total, entry.uncompressed_size) catch return Error.Limit;
        if (total > limits.max_total_bytes) return Error.Limit;
        compressed_total = std.math.add(u64, compressed_total, entry.compressed_size) catch
            return Error.Limit;
        if (compressed_total > limits.max_compressed_total_bytes) return Error.Limit;

        const data = zip.readEntry(alloc, bytes, entry) catch |err| return mapZip(err);
        if (std.mem.eql(u8, entry.name, manifest_path)) {
            manifest_bytes = data;
        } else if (std.mem.eql(u8, entry.name, checksums_path)) {
            checksums_bytes = data;
        } else if (std.mem.eql(u8, entry.name, signature_path)) {
            signature_bytes = data;
        } else {
            payload_bytes = data;
        }
    }

    return .{
        .manifest_bytes = manifest_bytes orelse return Error.Missing,
        .payload_bytes = payload_bytes orelse return Error.Missing,
        .checksums_bytes = checksums_bytes orelse return Error.Missing,
        .signature_bytes = signature_bytes orelse return Error.Missing,
    };
}

fn validatePath(name: []const u8) Error!void {
    if (name.len > 0 and name[0] == '/') return Error.UnsafePath;
    if (std.mem.indexOfScalar(u8, name, '\\') != null) return Error.UnsafePath;
    var parts = std.mem.splitScalar(u8, name, '/');
    while (parts.next()) |part| {
        if (part.len == 0 or std.mem.eql(u8, part, ".") or std.mem.eql(u8, part, "..")) {
            return Error.UnsafePath;
        }
    }
}

fn verifyChecksumsAndSignature(
    alloc: Allocator,
    archive: Archive,
    payload_name: []const u8,
    publisher_key_id: []const u8,
    requested_key_id: []const u8,
    public_key: [32]u8,
) !void {
    // `Checksums` is a typed struct in the reference (`deny_unknown_fields`), so
    // a repeated top-level field must be rejected before validation, exactly
    // like serde's derived deserializer (RL-03).
    const checksums_value = json.parseTyped(alloc, archive.checksums_bytes) catch return Error.Json;
    try denyUnknown(checksums_value, &.{ "schemaVersion", "files" });
    const schema_version = try requireU32(checksums_value, "schemaVersion");
    if (schema_version != 1) return Error.Missing;
    const files_value = checksums_value.get("files") orelse return Error.Missing;
    const members = switch (files_value) {
        .object => |members| members,
        else => return Error.Json,
    };
    // Coverage must be exactly {manifest, payload} — Rust compares the sorted
    // name lists.
    var expected: [2][]const u8 = .{ manifest_path, payload_name };
    if (std.mem.order(u8, expected[0], expected[1]) == .gt) {
        const swap = expected[0];
        expected[0] = expected[1];
        expected[1] = swap;
    }
    var actual: [2][]const u8 = undefined;
    if (members.len != 2) return Error.ChecksumCoverage;
    for (members, 0..) |member, index| {
        actual[index] = member.key;
        if (member.value != .string) return Error.Json;
    }
    std.mem.sort([]const u8, &actual, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);
    if (!std.mem.eql(u8, actual[0], expected[0]) or !std.mem.eql(u8, actual[1], expected[1])) {
        return Error.ChecksumCoverage;
    }
    for (members) |member| {
        const file_bytes = if (std.mem.eql(u8, member.key, manifest_path))
            archive.manifest_bytes
        else
            archive.payload_bytes;
        const digest = try sha256Hex(alloc, file_bytes);
        if (!std.mem.eql(u8, digest, member.value.string)) return Error.Digest;
    }

    // Signature block first, then the trust-store lookup: the reference parses
    // the signature (`Signature::from_slice`) before it looks the publisher key
    // up, so a pack with both a malformed signature and an unknown key is a
    // signature failure on both sides.
    if (archive.signature_bytes.len != 64) return Error.Signature;
    var signature: [64]u8 = undefined;
    @memcpy(&signature, archive.signature_bytes);
    // The tool builds a one-entry trust store keyed by `--key-id`; the reader
    // looks the manifest's publisher key up in it.
    if (!std.mem.eql(u8, requested_key_id, publisher_key_id)) return Error.UnknownKey;
    const message = try signingMessage(alloc, archive.manifest_bytes, archive.checksums_bytes);
    if (!keys.verify(public_key, message, signature)) return Error.Signature;
}

pub const ModelInspection = struct {
    manifest: ModelManifest,
    model: json.Value,
};

pub const HandlerInspection = struct {
    manifest: HandlerManifest,
    module: []const u8,
};

pub fn loadModelPack(
    alloc: Allocator,
    bytes: []const u8,
    public_key: [32]u8,
    key_id: []const u8,
) !ModelInspection {
    const archive = try readArchive(alloc, bytes, &model_allowed, model_limits);
    const manifest = try parseModelManifest(alloc, archive.manifest_bytes);
    if (semver.parse(manifest.version) == null) return Error.Manifest;
    const minimum = semver.parse(manifest.min_runtime_version) orelse return Error.Manifest;
    const runtime = semver.parse(runtime_version) orelse return Error.Manifest;
    if (semver.lessThan(runtime, minimum)) return Error.RuntimeTooOld;
    try verifyChecksumsAndSignature(alloc, archive, model_path, manifest.publisher_key_id, key_id, public_key);
    const model = json.parse(alloc, archive.payload_bytes) catch return Error.Json;
    return .{ .manifest = manifest, .model = model };
}

pub fn loadHandlerPack(
    alloc: Allocator,
    bytes: []const u8,
    public_key: [32]u8,
    key_id: []const u8,
) !HandlerInspection {
    const archive = try readArchive(alloc, bytes, &handler_allowed, handler_limits);
    const manifest = try parseHandlerManifest(alloc, archive.manifest_bytes);
    if (semver.parse(manifest.version) == null) return Error.Manifest;
    const minimum = semver.parse(manifest.min_runtime_version) orelse return Error.Manifest;
    const runtime = semver.parse(runtime_version) orelse return Error.Manifest;
    if (semver.lessThan(runtime, minimum)) return Error.RuntimeTooOld;
    try verifyChecksumsAndSignature(alloc, archive, module_path, manifest.publisher_key_id, key_id, public_key);

    const module = archive.payload_bytes;
    const actual = try sha256Hex(alloc, module);
    if (!std.mem.eql(u8, actual, manifest.module_sha256)) return Error.ModuleDigestMismatch;
    if (module.len != manifest.module_size) return Error.Manifest;
    return .{ .manifest = manifest, .module = module };
}

pub fn writeModelInspection(alloc: Allocator, inspection: ModelInspection) ![]u8 {
    const members = [_]json.Member{
        .{ .key = "id", .value = .{ .string = inspection.manifest.id } },
        .{ .key = "version", .value = .{ .string = inspection.manifest.version } },
        .{ .key = "publisherKeyId", .value = .{ .string = inspection.manifest.publisher_key_id } },
        .{ .key = "runtimeApiVersion", .value = .{ .pos_int = inspection.manifest.runtime_api_version } },
        .{ .key = "capabilities", .value = try stringArrayValue(alloc, inspection.manifest.capabilities) },
        .{ .key = "signatureVerified", .value = .{ .boolean = true } },
    };
    var buf = json.Buf.init(alloc);
    try json.writePrettyOrdered(&buf, &members, 0);
    return buf.list.toOwnedSlice(alloc);
}

pub fn writeHandlerInspection(alloc: Allocator, inspection: HandlerInspection) ![]u8 {
    const members = [_]json.Member{
        .{ .key = "id", .value = .{ .string = inspection.manifest.id } },
        .{ .key = "version", .value = .{ .string = inspection.manifest.version } },
        .{ .key = "publisherKeyId", .value = .{ .string = inspection.manifest.publisher_key_id } },
        .{ .key = "handlerApiVersion", .value = .{ .pos_int = inspection.manifest.handler_api_version } },
        .{ .key = "minRuntimeVersion", .value = .{ .string = inspection.manifest.min_runtime_version } },
        .{ .key = "capabilities", .value = try stringArrayValue(alloc, inspection.manifest.capabilities) },
        .{ .key = "moduleSha256", .value = .{ .string = inspection.manifest.module_sha256 } },
        .{ .key = "moduleSize", .value = .{ .pos_int = inspection.manifest.module_size } },
        .{ .key = "signatureVerified", .value = .{ .boolean = true } },
    };
    var buf = json.Buf.init(alloc);
    try json.writePrettyOrdered(&buf, &members, 0);
    return buf.list.toOwnedSlice(alloc);
}
