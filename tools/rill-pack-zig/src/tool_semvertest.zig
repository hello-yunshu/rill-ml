const std = @import("std");
const semver = @import("semver.zig");

/// Differential probe for `semver.zig`.
///
/// Reads one comparison per line as `LEFT<TAB>RIGHT` (a space works too) and
/// prints `lt`, `eq`, `gt` or `invalid` for the pair. `oracle semver` prints the
/// same tokens from the `semver` crate the Rust reference uses, so
/// `scripts/rill-pack-parity.sh` can diff the two over a generated corpus —
/// including pre-release identifiers wider than any fixed integer width.
pub fn main(init: std.process.Init) !void {
    const alloc = init.arena.allocator();
    const stdin = std.Io.File.stdin();
    var read_buffer: [1 << 16]u8 = undefined;
    var reader = stdin.reader(init.io, &read_buffer);
    const input = try reader.interface.allocRemaining(alloc, .limited(1 << 26));

    var output: std.Io.Writer.Allocating = .init(alloc);
    var lines = std.mem.splitScalar(u8, input, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        const separator = std.mem.indexOfAny(u8, line, "\t ") orelse {
            try output.writer.print("invalid\n", .{});
            continue;
        };
        const left_text = std.mem.trim(u8, line[0..separator], " \t");
        const right_text = std.mem.trim(u8, line[separator + 1 ..], " \t");
        const left = semver.parse(left_text);
        const right = semver.parse(right_text);
        if (left == null or right == null) {
            try output.writer.print("invalid\n", .{});
            continue;
        }
        const token: []const u8 = if (semver.lessThan(left.?, right.?))
            "lt"
        else if (semver.lessThan(right.?, left.?))
            "gt"
        else
            "eq";
        // `parse` is the only validity gate the pack readers use; equal
        // precedence for two different strings is reported as `eq` exactly like
        // the `semver` crate's `Ord`.
        try output.writer.print("{s}\n", .{token});
    }

    var stdout_buffer: [1 << 16]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    try stdout.interface.writeAll(output.written());
    try stdout.interface.flush();
}
