//! Minimal SemVer 2.0.0 parser/comparator matching the `semver` crate for the
//! strings the pack formats carry (versions and `minRuntimeVersion`).

const std = @import("std");

pub const Version = struct {
    major: u64,
    minor: u64,
    patch: u64,
    /// Raw pre-release text (empty when the version is a release).
    prerelease: []const u8 = "",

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

fn numericIdentifier(text: []const u8) ?u64 {
    if (text.len == 0 or text.len > 19) return null;
    for (text) |byte| {
        if (!std.ascii.isDigit(byte)) return null;
    }
    var value: u64 = 0;
    for (text) |byte| value = value * 10 + (byte - '0');
    return value;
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
    if (std.mem.indexOfScalar(u8, rest, '+')) |index| {
        if (!validIdentifiers(rest[index + 1 ..], false)) return null;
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
    };
}

pub fn lessThan(a: Version, b: Version) bool {
    if (a.major != b.major) return a.major < b.major;
    if (a.minor != b.minor) return a.minor < b.minor;
    if (a.patch != b.patch) return a.patch < b.patch;
    if (a.prerelease.len == 0) return false; // release >= prerelease
    if (b.prerelease.len == 0) return true;
    var left_iterator = std.mem.splitScalar(u8, a.prerelease, '.');
    var right_iterator = std.mem.splitScalar(u8, b.prerelease, '.');
    while (true) {
        const left = left_iterator.next();
        const right = right_iterator.next();
        if (left == null and right == null) return false;
        if (left == null) return true;
        if (right == null) return false;
        const left_numeric = numericIdentifier(left.?);
        const right_numeric = numericIdentifier(right.?);
        if (left_numeric != null and right_numeric != null) {
            if (left_numeric.? != right_numeric.?) return left_numeric.? < right_numeric.?;
            continue;
        }
        if (left_numeric != null) return true; // numeric identifiers sort first
        if (right_numeric != null) return false;
        const order = std.mem.order(u8, left.?, right.?);
        if (order != .eq) return order == .lt;
    }
}
