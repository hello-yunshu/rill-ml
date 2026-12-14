//! ZIP reader/writer for the pack formats.
//!
//! The reader is a deliberately small, strict ZIP subset (STORED + DEFLATE, no
//! ZIP64, no encryption, single disk) with the same *observable* semantics as
//! the `zip` crate the Rust reference uses:
//!   * entries are visited in central-directory order and a repeated entry name
//!     is a hard error (`Duplicate`), because `read_archive` inserts into a
//!     `BTreeMap` and rejects a second insert;
//!   * `is_dir()` means "name ends with `/`", and directories are skipped
//!     before any path/allowlist check;
//!   * `compressed_size` comes from the central directory and the
//!     compression-ratio check is `size > compressed * ratio` with a checked
//!     multiply (guarding u64 overflow);
//!   * data descriptors (flag bit 3) are supported: sizes always come from the
//!     central directory, never from the local header.
//!
//! On top of that the reader enforces the structural rules the format requires
//! (RL-05):
//!   * the EOCD record is only accepted when its comment length matches the
//!     remaining bytes, so a signature inside a comment cannot be mistaken for
//!     the real end record;
//!   * the declared central-directory range must lie inside the file and be
//!     consumed exactly, so entries cannot be read from outside the directory;
//!   * the entry-count limit is applied from the EOCD *before* the directory is
//!     walked, so a hostile archive is rejected without being fully parsed;
//!   * every offset/length addition is bounds-checked, no 32-bit wrap-around;
//!   * each local header must repeat the central-directory method and name, and
//!     a local header without a data descriptor must repeat the sizes.
//!
//! Only the entry-name and payload bytes are used as keys/values, so the
//! archive never escapes the buffer it was read from.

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
    Limit,
    TooLarge,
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

const eocd_signature: u32 = 0x06054b50;
const central_signature: u32 = 0x02014b50;
const local_signature: u32 = 0x04034b50;
const eocd_size: usize = 22;
const central_header_size: usize = 46;
const local_header_size: usize = 30;
const max_comment_bytes: usize = 0xFFFF;
const flag_encrypted: u16 = 0x0001;
const flag_data_descriptor: u16 = 0x0008;

fn readU16(bytes: []const u8, offset: usize) u16 {
    return std.mem.readInt(u16, bytes[offset..][0..2], .little);
}

fn readU32(bytes: []const u8, offset: usize) u32 {
    return std.mem.readInt(u32, bytes[offset..][0..4], .little);
}

fn readU64(bytes: []const u8, offset: usize) u64 {
    return std.mem.readInt(u64, bytes[offset..][0..8], .little);
}

fn checkedAdd(a: usize, b: usize) Error!usize {
    return std.math.add(usize, a, b) catch Error.CorruptZip;
}

/// Locate the end-of-central-directory record.
///
/// The record carries the length of the archive comment that follows it, so
/// only a candidate whose comment ends exactly at the end of the buffer is
/// accepted. A `PK\x05\x06` sequence embedded in a comment (or in trailing
/// application data) therefore cannot be chosen as the end record.
pub fn findEndRecord(bytes: []const u8) Error!usize {
    if (bytes.len < eocd_size) return Error.NotAZip;
    const max_back = @min(bytes.len - eocd_size, max_comment_bytes);
    var back: usize = 0;
    while (back <= max_back) : (back += 1) {
        const offset = bytes.len - eocd_size - back;
        if (readU32(bytes, offset) != eocd_signature) continue;
        const comment_length: usize = readU16(bytes, offset + 20);
        if (offset + eocd_size + comment_length != bytes.len) continue;
        return offset;
    }
    return Error.NotAZip;
}

/// Parse the central directory into entries.
///
/// `max_entries` is the archive entry budget of the caller (`max_files`). It is
/// compared against the count declared by the EOCD *before* the directory is
/// walked, so an archive that claims 65,535 entries is rejected without being
/// parsed, and the per-entry duplicate lookup stays O(n) with a hash set.
pub fn readCentralDirectory(alloc: Allocator, bytes: []const u8, max_entries: usize) ![]RawEntry {
    const end = try findEndRecord(bytes);
    const disk_entries = readU16(bytes, end + 8);
    const total_entries: usize = readU16(bytes, end + 10);
    const directory_size: usize = readU32(bytes, end + 12);
    const directory_offset: usize = readU32(bytes, end + 16);
    if (readU16(bytes, end + 4) != 0 or readU16(bytes, end + 6) != 0 or disk_entries != total_entries) {
        // Multi-disk archives are out of scope; a mismatch means the record is
        // internally inconsistent.
        return Error.CorruptZip;
    }
    if (disk_entries == 0xFFFF or directory_size == 0xFFFF_FFFF or directory_offset == 0xFFFF_FFFF) {
        return Error.Zip64Unsupported;
    }
    // Budget first, parse second.
    if (total_entries > max_entries) return Error.Limit;

    const directory_end = try checkedAdd(directory_offset, directory_size);
    if (directory_end > bytes.len) return Error.CorruptZip;
    // The central directory always precedes the end record, immediately: any
    // gap means the offset/size pair describes a different range than the one
    // the archive actually has.
    if (directory_end != end) return Error.CorruptZip;

    var entries: std.ArrayList(RawEntry) = .empty;
    errdefer entries.deinit(alloc);
    var seen = std.StringHashMapUnmanaged(void).empty;
    defer seen.deinit(alloc);

    var cursor: usize = directory_offset;
    var index: usize = 0;
    while (index < total_entries) : (index += 1) {
        const header_end = try checkedAdd(cursor, central_header_size);
        if (header_end > directory_end) return Error.CorruptZip;
        if (readU32(bytes, cursor) != central_signature) return Error.CorruptZip;
        const name_length: usize = readU16(bytes, cursor + 28);
        const extra_length: usize = readU16(bytes, cursor + 30);
        const comment_length: usize = readU16(bytes, cursor + 32);
        var entry_end = try checkedAdd(header_end, name_length);
        entry_end = try checkedAdd(entry_end, extra_length);
        entry_end = try checkedAdd(entry_end, comment_length);
        if (entry_end > directory_end) return Error.CorruptZip;

        const name = bytes[header_end .. header_end + name_length];
        // The `zip` crate exposes entry names as `&str`; a name that is not
        // valid UTF-8 is an invalid archive there and must not be accepted here.
        if (!std.unicode.utf8ValidateSlice(name)) return Error.CorruptZip;
        if (seen.contains(name)) {
            // `read_archive` inserts into a `BTreeMap` and returns Duplicate for
            // the second occurrence; accepting "last wins" would let a pack
            // carry two different payloads under one name.
            return Error.Duplicate;
        }
        try seen.put(alloc, name, {});

        try entries.append(alloc, .{
            .name = name,
            .method = readU16(bytes, cursor + 10),
            .flags = readU16(bytes, cursor + 8),
            .crc32 = readU32(bytes, cursor + 16),
            .compressed_size = readU32(bytes, cursor + 20),
            .uncompressed_size = readU32(bytes, cursor + 24),
            .local_offset = readU32(bytes, cursor + 42),
        });
        cursor = entry_end;
    }
    // The declared range must be consumed exactly; leftover bytes mean the
    // directory size or the entry count in the EOCD is wrong.
    if (cursor != directory_end) return Error.CorruptZip;
    return entries.toOwnedSlice(alloc);
}

fn inflate(alloc: Allocator, payload: []const u8, expected: usize) ![]u8 {
    if (expected > std.math.maxInt(usize) - 1) return Error.Limit;
    var window: [flate.max_window_len]u8 = undefined;
    var input = std.Io.Reader.fixed(payload);
    var decompressor = flate.Decompress.init(&input, .raw, &window);
    return decompressor.reader.allocRemaining(alloc, .limited(expected + 1));
}

/// Return the decompressed bytes of one entry, verifying the local header,
/// the CRC-32 and the declared size the way the `zip` crate does when a
/// `ZipFile` is read to EOF.
pub fn readEntry(alloc: Allocator, bytes: []const u8, entry: RawEntry) ![]u8 {
    if (entry.flags & flag_encrypted != 0) return Error.EncryptedUnsupported;
    const offset = std.math.cast(usize, entry.local_offset) orelse return Error.CorruptZip;
    const header_end = try checkedAdd(offset, local_header_size);
    if (header_end > bytes.len) return Error.CorruptZip;
    if (readU32(bytes, offset) != local_signature) return Error.CorruptZip;

    const local_flags = readU16(bytes, offset + 6);
    if (local_flags & flag_encrypted != 0) return Error.EncryptedUnsupported;
    // The local header must describe the same entry as the central directory:
    // a mismatch means one of the two headers is lying about the payload.
    if (readU16(bytes, offset + 8) != entry.method) return Error.CorruptZip;

    const local_name_length: usize = readU16(bytes, offset + 26);
    const local_extra_length: usize = readU16(bytes, offset + 28);
    var data_start = try checkedAdd(header_end, local_name_length);
    data_start = try checkedAdd(data_start, local_extra_length);
    if (data_start > bytes.len) return Error.CorruptZip;
    const local_name = bytes[header_end .. header_end + local_name_length];
    if (!std.mem.eql(u8, local_name, entry.name)) return Error.CorruptZip;

    if (local_flags & flag_data_descriptor == 0) {
        // Without a trailing descriptor the sizes are authoritative here too.
        const local_compressed: u64 = readU32(bytes, offset + 18);
        const local_uncompressed: u64 = readU32(bytes, offset + 22);
        if (local_compressed != 0xFFFF_FFFF and local_compressed != entry.compressed_size) {
            return Error.CorruptZip;
        }
        if (local_uncompressed != 0xFFFF_FFFF and local_uncompressed != entry.uncompressed_size) {
            return Error.CorruptZip;
        }
        if (readU32(bytes, offset + 14) != entry.crc32) return Error.CorruptZip;
    }

    const compressed_size = std.math.cast(usize, entry.compressed_size) orelse return Error.CorruptZip;
    const data_end = try checkedAdd(data_start, compressed_size);
    if (data_end > bytes.len) return Error.CorruptZip;
    const payload = bytes[data_start..data_end];

    const expected = std.math.cast(usize, entry.uncompressed_size) orelse return Error.Limit;
    const data = switch (entry.method) {
        0 => blk: {
            if (payload.len != expected) return Error.SizeMismatch;
            break :blk try alloc.dupe(u8, payload);
        },
        8 => try inflate(alloc, payload, expected),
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
///
/// Inputs the classic ZIP layout cannot represent (more than 65,535 entries or
/// a member/archive above 4 GiB) return `TooLarge` instead of trapping in an
/// integer cast, which would abort the tool in the ReleaseSafe builds.
pub fn writeArchive(alloc: Allocator, entries: []const NamedBytes) ![]u8 {
    if (entries.len > 0xFFFF) return Error.TooLarge;
    var output: std.ArrayList(u8) = .empty;
    errdefer output.deinit(alloc);
    var directory: std.ArrayList(u8) = .empty;
    defer directory.deinit(alloc);

    for (entries) |entry| {
        if (entry.name.len > 0xFFFF) return Error.TooLarge;
        const offset = std.math.cast(u32, output.items.len) orelse return Error.TooLarge;
        const compressed = try deflate(alloc, entry.bytes);
        const crc = std.hash.Crc32.hash(entry.bytes);
        const name = entry.name;
        const compressed_size = std.math.cast(u32, compressed.len) orelse return Error.TooLarge;
        const uncompressed_size = std.math.cast(u32, entry.bytes.len) orelse return Error.TooLarge;

        var header: [local_header_size]u8 = undefined;
        std.mem.writeInt(u32, header[0..4], local_signature, .little);
        std.mem.writeInt(u16, header[4..6], version_needed, .little);
        std.mem.writeInt(u16, header[6..8], 0, .little); // flags
        std.mem.writeInt(u16, header[8..10], 8, .little); // deflate
        std.mem.writeInt(u16, header[10..12], dos_time, .little);
        std.mem.writeInt(u16, header[12..14], dos_date, .little);
        std.mem.writeInt(u32, header[14..18], crc, .little);
        std.mem.writeInt(u32, header[18..22], compressed_size, .little);
        std.mem.writeInt(u32, header[22..26], uncompressed_size, .little);
        std.mem.writeInt(u16, header[26..28], @intCast(name.len), .little);
        std.mem.writeInt(u16, header[28..30], 0, .little);
        try output.appendSlice(alloc, &header);
        try output.appendSlice(alloc, name);
        try output.appendSlice(alloc, compressed);

        var central: [central_header_size]u8 = undefined;
        std.mem.writeInt(u32, central[0..4], central_signature, .little);
        std.mem.writeInt(u16, central[4..6], version_made_by, .little);
        std.mem.writeInt(u16, central[6..8], version_needed, .little);
        std.mem.writeInt(u16, central[8..10], 0, .little);
        std.mem.writeInt(u16, central[10..12], 8, .little);
        std.mem.writeInt(u16, central[12..14], dos_time, .little);
        std.mem.writeInt(u16, central[14..16], dos_date, .little);
        std.mem.writeInt(u32, central[16..20], crc, .little);
        std.mem.writeInt(u32, central[20..24], compressed_size, .little);
        std.mem.writeInt(u32, central[24..28], uncompressed_size, .little);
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

    const directory_offset = std.math.cast(u32, output.items.len) orelse return Error.TooLarge;
    try output.appendSlice(alloc, directory.items);
    var end: [eocd_size]u8 = undefined;
    std.mem.writeInt(u32, end[0..4], eocd_signature, .little);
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

// ---------------------------------------------------------------------------
// Tests (`zig build test`)
// ---------------------------------------------------------------------------

const testing = std.testing;

fn sampleArchive(alloc: Allocator, entries: []const NamedBytes) ![]u8 {
    return writeArchive(alloc, entries);
}

test "round trip: write then read returns the same entries" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const alloc = arena_state.allocator();
    const entries = [_]NamedBytes{
        .{ .name = "manifest.json", .bytes = "{\"a\":1}" },
        .{ .name = "model.json", .bytes = "{\"b\":[1,2,3]}" },
        .{ .name = "META-INF/signature.ed25519", .bytes = "0123456789abcdef" },
    };
    const archive = try sampleArchive(alloc, &entries);
    const parsed = try readCentralDirectory(alloc, archive, 8);
    try testing.expectEqual(@as(usize, 3), parsed.len);
    for (entries, 0..) |entry, index| {
        try testing.expectEqualStrings(entry.name, parsed[index].name);
        const data = try readEntry(alloc, archive, parsed[index]);
        try testing.expectEqualStrings(entry.bytes, data);
    }
}

test "entry limit is enforced from the EOCD before the directory is walked" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const alloc = arena_state.allocator();
    const entries = [_]NamedBytes{
        .{ .name = "a.json", .bytes = "{}" },
        .{ .name = "b.json", .bytes = "{}" },
        .{ .name = "c.json", .bytes = "{}" },
    };
    const archive = try sampleArchive(alloc, &entries);
    try testing.expectError(Error.Limit, readCentralDirectory(alloc, archive, 2));
}

test "duplicate names are rejected" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const alloc = arena_state.allocator();
    const entries = [_]NamedBytes{
        .{ .name = "model.json", .bytes = "{\"first\":1}" },
        .{ .name = "model.json", .bytes = "{\"second\":2}" },
    };
    const archive = try sampleArchive(alloc, &entries);
    try testing.expectError(Error.Duplicate, readCentralDirectory(alloc, archive, 8));
}

test "local header must repeat the central-directory name and method" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const alloc = arena_state.allocator();
    const entries = [_]NamedBytes{.{ .name = "model.json", .bytes = "{\"a\":1}" }};
    const archive = try sampleArchive(alloc, &entries);
    const parsed = try readCentralDirectory(alloc, archive, 8);

    // Corrupt the local name (same length, different bytes).
    const renamed = try alloc.dupe(u8, archive);
    renamed[local_header_size] = 'x';
    try testing.expectError(Error.CorruptZip, readEntry(alloc, renamed, parsed[0]));

    // Corrupt the local method.
    const remethodized = try alloc.dupe(u8, archive);
    std.mem.writeInt(u16, remethodized[8..10], 0, .little);
    try testing.expectError(Error.CorruptZip, readEntry(alloc, remethodized, parsed[0]));
}

test "EOCD signature inside trailing data is not accepted as the end record" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const alloc = arena_state.allocator();
    const entries = [_]NamedBytes{.{ .name = "model.json", .bytes = "{}" }};
    const archive = try sampleArchive(alloc, &entries);
    // A second, empty end record appended after the archive: the scan must not
    // mistake it for the real one and silently report an archive with no entries.
    const with_trailer = try alloc.alloc(u8, archive.len + 22);
    @memcpy(with_trailer[0..archive.len], archive);
    @memset(with_trailer[archive.len..], 0);
    std.mem.writeInt(u32, with_trailer[archive.len..][0..4], eocd_signature, .little);
    try testing.expectError(Error.CorruptZip, readCentralDirectory(alloc, with_trailer, 8));
}

test "declared central-directory range must be consumed exactly" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const alloc = arena_state.allocator();
    const entries = [_]NamedBytes{.{ .name = "model.json", .bytes = "{}" }};
    const archive = try sampleArchive(alloc, &entries);
    const patched = try alloc.dupe(u8, archive);
    const end = try findEndRecord(patched);
    // Claim a directory that is two bytes longer than the real one.
    const size = readU32(patched, end + 12);
    std.mem.writeInt(u32, patched[end + 12 ..][0..4], size + 2, .little);
    try testing.expectError(Error.CorruptZip, readCentralDirectory(alloc, patched, 8));
}

test "corrupt payload is rejected by CRC and by size" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const alloc = arena_state.allocator();
    const entries = [_]NamedBytes{.{ .name = "model.json", .bytes = "{\"a\":1}" }};
    const archive = try sampleArchive(alloc, &entries);
    const parsed = try readCentralDirectory(alloc, archive, 8);

    // A wrong CRC in both headers: the payload decompresses, the digest does not.
    const wrong_crc = try alloc.dupe(u8, archive);
    std.mem.writeInt(u32, wrong_crc[14..18], 0xDEADBEEF, .little);
    const end = try findEndRecord(wrong_crc);
    const directory_offset = readU32(wrong_crc, end + 16);
    std.mem.writeInt(u32, wrong_crc[directory_offset + 16 ..][0..4], 0xDEADBEEF, .little);
    const wrong_parsed = try readCentralDirectory(alloc, wrong_crc, 8);
    try testing.expectError(Error.CrcMismatch, readEntry(alloc, wrong_crc, wrong_parsed[0]));

    // A flipped DEFLATE byte is either a corrupt stream or a CRC mismatch, never
    // an accepted entry.
    const corrupted = try alloc.dupe(u8, archive);
    const data_start = local_header_size + "model.json".len;
    corrupted[data_start] ^= 0xFF;
    if (readEntry(alloc, corrupted, parsed[0])) |_| {
        return error.TestUnexpectedResult;
    } else |_| {}
}

test "stored entries must match the declared length" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const alloc = arena_state.allocator();
    const entries = [_]NamedBytes{.{ .name = "model.json", .bytes = "{}" }};
    const archive = try sampleArchive(alloc, &entries);
    // Claim a stored (uncompressed) entry in both headers: the payload is a
    // DEFLATE stream, so the declared length cannot match the stored bytes.
    const patched = try alloc.dupe(u8, archive);
    std.mem.writeInt(u16, patched[8..10], 0, .little);
    const end = try findEndRecord(patched);
    const directory_offset = readU32(patched, end + 16);
    std.mem.writeInt(u16, patched[directory_offset + 10 ..][0..2], 0, .little);
    const parsed = try readCentralDirectory(alloc, patched, 8);
    try testing.expectError(Error.SizeMismatch, readEntry(alloc, patched, parsed[0]));
}

test "archives beyond the classic ZIP limits fail instead of trapping" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const alloc = arena_state.allocator();
    var names: [4]NamedBytes = undefined;
    const long_name = try alloc.alloc(u8, 70_000);
    @memset(long_name, 'a');
    names[0] = .{ .name = long_name, .bytes = "{}" };
    try testing.expectError(Error.TooLarge, writeArchive(alloc, names[0..1]));
}
