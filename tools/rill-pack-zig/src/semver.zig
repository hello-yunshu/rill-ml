//! Minimal SemVer 2.0.0 parser/comparator matching the `semver` crate for the
//! strings the pack formats carry (versions and `minRuntimeVersion`).
//!
//! Ordering follows `semver` 1.0.28 (`impls.rs`) exactly, which is *total* order
//! rather than bare SemVer precedence:
//!   * major, minor, patch, then pre-release, then build metadata — the crate
//!     compares build metadata as a tie-breaker, so `1.5.6 < 1.5.6+build.7`
//!     even though SemVer says build metadata is ignored for precedence. The
//!     pack readers compare a requirement against the runtime version with the
//!     same operator, so this must match the crate, not the spec text.
//!   * numeric identifiers compare by digit count and then lexically, with no
//!     fixed-width integer conversion, so 20+ digit identifiers (RL-07) order
//!     correctly instead of silently degrading to a string comparison.

const std = @import("std");

pub const Version = struct {
    major: u64,
    minor: u64,
    patch: u64,
    /// Raw pre-release text (empty when the version is a release).
    prerelease: []const u8 = "",
    /// Raw build metadata text (empty when absent).
    build: []const u8 = "",

    pub fn isPrerelease(self: Version) bool {
        return self.prerelease.len > 0;
    }
};

fn parseNumber(text: []const u8) ?u64 {
    if (text.len == 0) return null;
    if (text.len > 1 and text[0] == '0') return null;
    var value: u64 = 0;
    for (text) |byte| {
        if (byte < '0' or byte > '9') return null;
        value = std.math.mul(u64, value, 10) catch return null;
        value = std.math.add(u64, value, byte - '0') catch return null;
    }
    return value;
}

/// Numeric comparison without any fixed-width conversion: a longer digit string
/// is a larger number, and equal lengths compare lexically. Leading zeros are
/// rejected for pre-release identifiers by `validIdentifiers`, so no
/// normalisation is needed there; build metadata allows them, and
/// `compareBuildIdentifiers` implements the crate's trimmed rule.
fn compareNumericIdentifiers(a: []const u8, b: []const u8) std.math.Order {
    if (a.len != b.len) return if (a.len < b.len) .lt else .gt;
    return std.mem.order(u8, a, b);
}

fn isNumericIdentifier(text: []const u8) bool {
    if (text.len == 0) return false;
    for (text) |byte| {
        if (!std.ascii.isDigit(byte)) return false;
    }
    return true;
}

fn trimLeadingZeros(text: []const u8) []const u8 {
    var index: usize = 0;
    while (index < text.len and text[index] == '0') index += 1;
    return text[index..];
}

fn validIdentifiers(text: []const u8, enforce_numeric_rule: bool) bool {
    if (text.len == 0) return false;
    var iterator = std.mem.splitScalar(u8, text, '.');
    while (iterator.next()) |identifier| {
        if (identifier.len == 0) return false;
        var numeric = true;
        for (identifier) |byte| {
            if (!std.ascii.isAlphanumeric(byte) and byte != '-') return false;
            if (!std.ascii.isDigit(byte)) numeric = false;
        }
        if (enforce_numeric_rule and numeric and identifier.len > 1 and identifier[0] == '0') {
            return false;
        }
    }
    return true;
}

pub fn parse(text: []const u8) ?Version {
    if (text.len == 0 or text.len > 256) return null;
    var rest = text;
    var build: []const u8 = "";
    if (std.mem.indexOfScalar(u8, rest, '+')) |index| {
        build = rest[index + 1 ..];
        if (!validIdentifiers(build, false)) return null;
        rest = rest[0..index];
    }
    var prerelease: []const u8 = "";
    if (std.mem.indexOfScalar(u8, rest, '-')) |index| {
        prerelease = rest[index + 1 ..];
        if (!validIdentifiers(prerelease, true)) return null;
        rest = rest[0..index];
    }
    var parts = std.mem.splitScalar(u8, rest, '.');
    const major_text = parts.next() orelse return null;
    const minor_text = parts.next() orelse return null;
    const patch_text = parts.next() orelse return null;
    if (parts.next() != null) return null;
    return Version{
        .major = parseNumber(major_text) orelse return null,
        .minor = parseNumber(minor_text) orelse return null,
        .patch = parseNumber(patch_text) orelse return null,
        .prerelease = prerelease,
        .build = build,
    };
}

/// `Prerelease::cmp` from the crate: an empty (release) pre-release sorts above
/// every non-empty one, numeric identifiers sort before alphanumeric ones,
/// numeric identifiers compare numerically and the rest lexically, and a longer
/// identifier list with an equal prefix sorts higher.
fn comparePrerelease(a: []const u8, b: []const u8) std.math.Order {
    if (a.len == 0 and b.len == 0) return .eq;
    if (a.len == 0) return .gt;
    if (b.len == 0) return .lt;
    var left_iterator = std.mem.splitScalar(u8, a, '.');
    var right_iterator = std.mem.splitScalar(u8, b, '.');
    while (true) {
        const left = left_iterator.next();
        const right = right_iterator.next();
        if (left == null and right == null) return .eq;
        // "A larger set of pre-release fields has a higher precedence than a
        // smaller set, if all of the preceding identifiers are equal."
        if (left == null) return .lt;
        if (right == null) return .gt;
        const left_numeric = isNumericIdentifier(left.?);
        const right_numeric = isNumericIdentifier(right.?);
        const comparison: std.math.Order = switch (left_numeric and right_numeric) {
            true => compareNumericIdentifiers(left.?, right.?),
            // "Numeric identifiers always have lower precedence than non-numeric"
            false => if (left_numeric)
                .lt
            else if (right_numeric)
                .gt
            else
                std.mem.order(u8, left.?, right.?),
        };
        if (comparison != .eq) return comparison;
    }
}

/// `BuildMetadata::cmp` from the crate: like the pre-release rule, except
/// numeric identifiers are compared after trimming leading zeros and the raw
/// length breaks ties (`0 < 00 < 1 < 01 < 001 < 2`).
fn compareBuildMetadata(a: []const u8, b: []const u8) std.math.Order {
    if (a.len == 0 and b.len == 0) return .eq;
    if (a.len == 0) return .lt;
    if (b.len == 0) return .gt;
    var left_iterator = std.mem.splitScalar(u8, a, '.');
    var right_iterator = std.mem.splitScalar(u8, b, '.');
    while (true) {
        const left = left_iterator.next();
        const right = right_iterator.next();
        if (left == null and right == null) return .eq;
        if (left == null) return .lt;
        if (right == null) return .gt;
        const left_numeric = isNumericIdentifier(left.?);
        const right_numeric = isNumericIdentifier(right.?);
        const comparison: std.math.Order = switch (left_numeric and right_numeric) {
            true => blk: {
                const left_trimmed = trimLeadingZeros(left.?);
                const right_trimmed = trimLeadingZeros(right.?);
                const magnitude = compareNumericIdentifiers(left_trimmed, right_trimmed);
                if (magnitude != .eq) break :blk magnitude;
                break :blk compareNumericIdentifiers(left.?, right.?);
            },
            false => if (left_numeric)
                .lt
            else if (right_numeric)
                .gt
            else
                std.mem.order(u8, left.?, right.?),
        };
        if (comparison != .eq) return comparison;
    }
}

pub fn order(a: Version, b: Version) std.math.Order {
    if (a.major != b.major) return if (a.major < b.major) .lt else .gt;
    if (a.minor != b.minor) return if (a.minor < b.minor) .lt else .gt;
    if (a.patch != b.patch) return if (a.patch < b.patch) .lt else .gt;
    const pre = comparePrerelease(a.prerelease, b.prerelease);
    if (pre != .eq) return pre;
    return compareBuildMetadata(a.build, b.build);
}

pub fn lessThan(a: Version, b: Version) bool {
    return order(a, b) == .lt;
}

test "numeric pre-release identifiers are compared as integers of any width" {
    const testing = std.testing;
    const cases = [_][2][]const u8{
        .{ "1.5.6-1", "1.5.6-2" },
        .{ "1.5.6-2", "1.5.6-10" },
        .{ "1.5.6-9", "1.5.6-100" },
        // Wider than u64: the previous implementation fell back to a string
        // comparison here and reported "9" > "10" for these.
        .{ "1.5.6-9999999999999999999", "1.5.6-10000000000000000000" },
        .{ "1.5.6-18446744073709551615", "1.5.6-18446744073709551616" },
        .{ "1.5.6-99999999999999999999", "1.5.6-100000000000000000000" },
    };
    for (cases) |pair| {
        const left = parse(pair[0]) orelse return error.TestUnexpectedResult;
        const right = parse(pair[1]) orelse return error.TestUnexpectedResult;
        try testing.expect(lessThan(left, right));
        try testing.expect(!lessThan(right, left));
        try testing.expect(!lessThan(left, left));
    }
}

test "release outranks pre-release and build metadata breaks ties" {
    const testing = std.testing;
    const release = parse("1.5.6") orelse return error.TestUnexpectedResult;
    const tagged = parse("1.5.6+build.7") orelse return error.TestUnexpectedResult;
    const prerelease = parse("1.5.6-0") orelse return error.TestUnexpectedResult;
    try testing.expect(lessThan(prerelease, release));
    // The crate compares build metadata, so a tagged release sorts higher.
    try testing.expect(lessThan(release, tagged));
    try testing.expect(lessThan(prerelease, tagged));
}

test "invalid versions are rejected" {
    const testing = std.testing;
    for ([_][]const u8{ "", "1", "1.5", "1.5.6.7", "01.5.6", "1.5.6-01", "1.5.6-", "1.5.6+", "1.5.6-a..b", "v1.5.6" }) |text| {
        try testing.expect(parse(text) == null);
    }
    try testing.expect(parse("1.5.6") != null);
    try testing.expect(parse("1.5.6-alpha.1+build.2") != null);
}
