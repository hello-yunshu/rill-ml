const std = @import("std");
const json = @import("json.zig");

/// Differential probe: canonicalises a JSON document from stdin and prints the
/// hex-encoded result, matching `oracle canon`.
pub fn main(init: std.process.Init) !void {
    const alloc = init.arena.allocator();
    const stdin = std.Io.File.stdin();
    var read_buffer: [1 << 16]u8 = undefined;
    var reader = stdin.reader(init.io, &read_buffer);
    const input = try reader.interface.allocRemaining(alloc, .limited(1 << 26));

    var buf = json.Buf.init(alloc);
    const value = json.parse(alloc, input) catch |err| {
        std.debug.print("parse error: {s}\n", .{@errorName(err)});
        std.process.exit(3);
    };
    try json.writeCanonical(&buf, value);

    var stdout_buffer: [1 << 16]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    const hex = try std.fmt.allocPrint(alloc, "{x}", .{buf.items()});
    try stdout.interface.writeAll(hex);
    try stdout.interface.writeAll("\n");
    try stdout.interface.flush();
}
