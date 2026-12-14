const std = @import("std");
const json = @import("json.zig");

/// Differential probe: reads one `u64` hex bit pattern per line and prints the
/// number rendering produced by the serializer. Compared against
/// `oracle floats`, which prints the same input through serde_json.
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
        const bits = try std.fmt.parseInt(u64, line, 16);
        const value: f64 = @bitCast(bits);
        var buf = json.Buf.init(alloc);
        json.appendFloat(&buf, value) catch |err| {
            try output.writer.print("{s}\n", .{@errorName(err)});
            continue;
        };
        try output.writer.print("{s}\n", .{buf.items()});
    }

    var stdout_buffer: [1 << 16]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    try stdout.interface.writeAll(output.written());
    try stdout.interface.flush();
}
