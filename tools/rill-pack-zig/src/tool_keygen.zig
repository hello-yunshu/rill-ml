const std = @import("std");
const keys = @import("keys.zig");

/// Interop probe: prints the hex Ed25519 public key derived from the 32-byte
/// seed given as the first argument. Used by the interop scripts so the Zig and
/// Rust tools can be pointed at the same key material.
pub fn main(init: std.process.Init) !void {
    const alloc = init.arena.allocator();
    const args = try init.minimal.args.toSlice(alloc);

    var buffer: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &buffer);

    if (args.len < 2) {
        try stdout.interface.writeAll("usage: keygen <seed-hex>\n");
        try stdout.interface.flush();
        std.process.exit(2);
    }
    const seed = keys.decodeFixed32(args[1]) catch {
        try stdout.interface.writeAll("invalid seed\n");
        try stdout.interface.flush();
        std.process.exit(2);
    };
    const context = try keys.SigningContext.fromSeed(seed);
    const public_key = keys.hexEncode(alloc, &context.publicKeyBytes()) catch unreachable;
    try stdout.interface.print("{s}\n", .{public_key});
    try stdout.interface.flush();
}
