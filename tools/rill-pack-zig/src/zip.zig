//! ZIP reader/writer with the same observable semantics as the `zip` crate
//! version pinned in both repositories (9.8.0 / 9.9.0).
//!
//! Reader semantics mirrored from the Rust side:
//!   * entries are visited in central-directory order;
//!   * a repeated entry name collapses into one entry whose *last* occurrence
//!     wins (the `zip` crate stores entries in an `IndexMap`);
//!   * `is_dir()` means "name ends with `/`", and directories are skipped
//!     before any path/allowlist check;
//!   * `compressed_size` is taken from the central directory and the
//!     compression-ratio check is `size > compressed * ratio` with a checked
//!     multiply (guarding u64 overflow);
//!   * data descriptors (flag bit 3) are supported: sizes always come from the
//!     central directory, never from the local header.
//!
//! Only the subset the pack formats use is implemented: STORED and DEFLATE
//! entries, no ZIP64, no encryption, single disk.

const std = @import("std");
const Allocator = std.mem.Allocator;
const flate = std.compress.flate;

pub const Error = error{
    NotAZip,
    CorruptZip,
    Zip64Unsupported,
    EncryptedUnsupported,
    UnsupportedMethod,
    CrcMismatch,
    SizeMismatch,
    Duplicate,
    UnsafePath,
};

pub const NamedBytes = struct {
    name: []const u8,
    bytes: []const u8,
};

pub const RawEntry = struct {
    name: []const u8,
    method: u16,
    flags: u16,
    crc32: u32,
    compressed_size: u64,
    uncompressed_size: u64,
    local_offset: u64,
};

fn readU16(bytes: []const u8, offset: usize) u16 {
    return std.mem.readInt(u16, bytes[offset..][0..2], .little);
}

fn readU32(bytes: []const u8, offset: usize) u32 {
    return std.mem.readInt(u32, bytes[offset..][0..4], .little);
}

fn readU64(bytes: []const u8, offset: usize) u64 {
    return std.mem.readInt(u64, bytes[offset..][0..8], .little);
}

/// Locate the end-of-central-directory record. The comment length is trusted
/// only up to 64 KiB (the format maximum).
pub fn findEndRecord(bytes: []const u8) Error!usize {
    if (bytes.len < 22) return Error.NotAZip;
    const max_back = @min(bytes.len - 22, 65535);
    var back: usize = 0;
    while (back <= max_back) : (back += 1) {
        const offset = bytes.len - 22 - back;
        if (readU32(bytes, offset) == 0x06054b50) return offset;
    }
    return Error.NotAZip;
}

/// Parse the central directory into entries, applying the `zip` crate's
/// duplicate-name collapse.
pub fn readCentralDirectory(alloc: Allocator, bytes: []const u8) ![]RawEntry {
    const end = try findEndRecord(bytes);
    const total_entries = readU16(bytes, end + 10);
    const directory_size = readU32(bytes, end + 12);
    const directory_offset = readU32(bytes, end + 16);
    if (total_entries == 0xFFFF or directory_size == 0xFFFF_FFFF or directory_offset == 0xFFFF_FFFF) {
        return Error.Zip64Unsupported;
    }
    if (directory_offset + directory_size > bytes.len) return Error.CorruptZip;

    var entries: std.ArrayList(RawEntry) = .empty;
    errdefer entries.deinit(alloc);
    var cursor: usize = directory_offset;
    var index: usize = 0;
    while (index < total_entries) : (index += 1) {
        if (cursor + 46 > bytes.len) return Error.CorruptZip;
        if (readU32(bytes, cursor) != 0x02014b50) return Error.CorruptZip;
        const name_length = readU16(bytes, cursor + 28);
        const extra_length = readU16(bytes, cursor + 30);
        const comment_length = readU16(bytes, cursor + 32);
        if (cursor + 46 + name_length + extra_length + comment_length > bytes.len) {
            return Error.CorruptZip;
        }
        const name = bytes[cursor + 46 .. cursor + 46 + name_length];
        const entry = RawEntry{
            .name = name,
            .method = readU16(bytes, cursor + 10),
            .flags = readU16(bytes, cursor + 8),
            .crc32 = readU32(bytes, cursor + 16),
            .compressed_size = readU32(bytes, cursor + 20),
            .uncompressed_size = readU32(bytes, cursor + 24),
            .local_offset = readU32(bytes, cursor + 42),
        };
        var replaced = false;
        for (entries.items) |*existing| {
            if (std.mem.eql(u8, existing.name, name)) {
                // Last occurrence wins, first position is kept.
                existing.* = entry;
                replaced = true;
                break;
            }
        }
        if (!replaced) try entries.append(alloc, entry);
        cursor += 46 + name_length + extra_length + comment_length;
    }
    return entries.toOwnedSlice(alloc);
}

fn inflate(alloc: Allocator, payload: []const u8, expected: usize) ![]u8 {
    var window: [flate.max_window_len]u8 = undefined;
    var input = std.Io.Reader.fixed(payload);
    var decompressor = flate.Decompress.init(&input, .raw, &window);
    return decompressor.reader.allocRemaining(alloc, .limited(expected + 1));
}

/// Return the decompressed bytes of one entry, verifying CRC-32 and size the
/// way the `zip` crate does when a `ZipFile` is read to EOF.
pub fn readEntry(alloc: Allocator, bytes: []const u8, entry: RawEntry) ![]u8 {
    if (entry.flags & 0x0001 != 0) return Error.EncryptedUnsupported;
    if (entry.local_offset + 30 > bytes.len) return Error.CorruptZip;
    if (readU32(bytes, @intCast(entry.local_offset)) != 0x04034b50) return Error.CorruptZip;
    const local_name_length = readU16(bytes, @as(usize, @intCast(entry.local_offset)) + 26);
    const local_extra_length = readU16(bytes, @as(usize, @intCast(entry.local_offset)) + 28);
    const data_start: usize = @as(usize, @intCast(entry.local_offset)) + 30 + local_name_length + local_extra_length;
    const compressed_size: usize = @intCast(entry.compressed_size);
    if (data_start + compressed_size > bytes.len) return Error.CorruptZip;
    const payload = bytes[data_start .. data_start + compressed_size];

    const data = switch (entry.method) {
        0 => try alloc.dupe(u8, payload),
        8 => try inflate(alloc, payload, @intCast(entry.uncompressed_size)),
        else => return Error.UnsupportedMethod,
    };
    if (data.len != entry.uncompressed_size) return Error.SizeMismatch;
    if (std.hash.Crc32.hash(data) != entry.crc32) return Error.CrcMismatch;
    return data;
}

pub fn isDirectory(name: []const u8) bool {
    return name.len > 0 and name[name.len - 1] == '/';
}

// ---------------------------------------------------------------------------
// Writer
// ---------------------------------------------------------------------------

const dos_time: u16 = 0;
/// 1980-01-01, matching `zip::DateTime::default()`.
const dos_date: u16 = 0x0021;
const version_needed: u16 = 20;
const version_made_by: u16 = 20;
/// `0o100644 << 16`: regular file with `rw-r--r--`, as `unix_permissions(0o644)`
/// produces in the Rust tools.
const external_attributes: u32 = 0o100644 << 16;

fn deflate(alloc: Allocator, data: []const u8) ![]u8 {
    // `flate.Compress.init` requires a Writer buffer larger than 8 bytes.
    var output: std.Io.Writer.Allocating = try .initCapacity(alloc, 1 << 16);
    errdefer output.deinit();
    var window: [flate.max_window_len]u8 = undefined;
    var compressor = try flate.Compress.init(&output.writer, &window, .raw, .default);
    try compressor.writer.writeAll(data);
    try compressor.finish();
    return output.toOwnedSlice();
}

/// Build an archive with deflated entries in the given order.
///
/// The container is deterministic but is *not* byte-identical to the Rust
/// writer: both use valid DEFLATE, but Zig's encoder and `flate2`'s
/// `miniz_oxide` back end emit different match choices. Verification only
/// depends on the per-file bytes and their CRC-32, so the difference is benign
/// and is asserted by the interop suite in both directions.
pub fn writeArchive(alloc: Allocator, entries: []const NamedBytes) ![]u8 {
    var output: std.ArrayList(u8) = .empty;
    errdefer output.deinit(alloc);
    var directory: std.ArrayList(u8) = .empty;
    defer directory.deinit(alloc);

    for (entries) |entry| {
        const offset: u32 = @intCast(output.items.len);
        const compressed = try deflate(alloc, entry.bytes);
        const crc = std.hash.Crc32.hash(entry.bytes);
        const name = entry.name;

        var header: [30]u8 = undefined;
        std.mem.writeInt(u32, header[0..4], 0x04034b50, .little);
        std.mem.writeInt(u16, header[4..6], version_needed, .little);
        std.mem.writeInt(u16, header[6..8], 0, .little); // flags
        std.mem.writeInt(u16, header[8..10], 8, .little); // deflate
        std.mem.writeInt(u16, header[10..12], dos_time, .little);
        std.mem.writeInt(u16, header[12..14], dos_date, .little);
        std.mem.writeInt(u32, header[14..18], crc, .little);
        std.mem.writeInt(u32, header[18..22], @intCast(compressed.len), .little);
        std.mem.writeInt(u32, header[22..26], @intCast(entry.bytes.len), .little);
        std.mem.writeInt(u16, header[26..28], @intCast(name.len), .little);
        std.mem.writeInt(u16, header[28..30], 0, .little);
        try output.appendSlice(alloc, &header);
        try output.appendSlice(alloc, name);
        try output.appendSlice(alloc, compressed);

        var central: [46]u8 = undefined;
        std.mem.writeInt(u32, central[0..4], 0x02014b50, .little);
        std.mem.writeInt(u16, central[4..6], version_made_by, .little);
        std.mem.writeInt(u16, central[6..8], version_needed, .little);
        std.mem.writeInt(u16, central[8..10], 0, .little);
        std.mem.writeInt(u16, central[10..12], 8, .little);
        std.mem.writeInt(u16, central[12..14], dos_time, .little);
        std.mem.writeInt(u16, central[14..16], dos_date, .little);
        std.mem.writeInt(u32, central[16..20], crc, .little);
        std.mem.writeInt(u32, central[20..24], @intCast(compressed.len), .little);
        std.mem.writeInt(u32, central[24..28], @intCast(entry.bytes.len), .little);
        std.mem.writeInt(u16, central[28..30], @intCast(name.len), .little);
        std.mem.writeInt(u16, central[30..32], 0, .little); // extra
        std.mem.writeInt(u16, central[32..34], 0, .little); // comment
        std.mem.writeInt(u16, central[34..36], 0, .little); // disk
        std.mem.writeInt(u16, central[36..38], 0, .little); // internal attrs
        std.mem.writeInt(u32, central[38..42], external_attributes, .little);
        std.mem.writeInt(u32, central[42..46], offset, .little);
        try directory.appendSlice(alloc, &central);
        try directory.appendSlice(alloc, name);
    }

    const directory_offset: u32 = @intCast(output.items.len);
    try output.appendSlice(alloc, directory.items);
    var end: [22]u8 = undefined;
    std.mem.writeInt(u32, end[0..4], 0x06054b50, .little);
    std.mem.writeInt(u16, end[4..6], 0, .little);
    std.mem.writeInt(u16, end[6..8], 0, .little);
    std.mem.writeInt(u16, end[8..10], @intCast(entries.len), .little);
    std.mem.writeInt(u16, end[10..12], @intCast(entries.len), .little);
    std.mem.writeInt(u32, end[12..16], @intCast(directory.items.len), .little);
    std.mem.writeInt(u32, end[16..20], directory_offset, .little);
    std.mem.writeInt(u16, end[20..22], 0, .little);
    try output.appendSlice(alloc, &end);
    return output.toOwnedSlice(alloc);
}
