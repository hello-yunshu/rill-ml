const std = @import("std");

/// Version reported as the runtime version (`minRuntimeVersion` is compared
/// against it). `scripts/build-rill-pack.sh` keeps this file in sync with
/// `[workspace.package].version` in the repository `Cargo.toml` and fails the
/// build when the two disagree.
const package_version = std.mem.trim(u8, @embedFile("version.txt"), " \t\r\n");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const version = b.option([]const u8, "version", "Override the runtime version reported by the tool") orelse package_version;

    const options = b.addOptions();
    options.addOption([]const u8, "version", version);

    // `rill-pack` is the shipped tool. The remaining binaries are the byte-level
    // parity probes used by `scripts/rill-pack-parity.sh`; they are build-only
    // development aids and are never installed as release assets.
    const tools = [_]struct { name: []const u8, source: []const u8, runtime_version: bool }{
        .{ .name = "rill-pack", .source = "src/main_rill_pack.zig", .runtime_version = true },
        .{ .name = "floatcheck", .source = "src/tool_floatcheck.zig", .runtime_version = false },
        .{ .name = "jsoncanon", .source = "src/tool_jsoncanon.zig", .runtime_version = false },
        .{ .name = "keygen", .source = "src/tool_keygen.zig", .runtime_version = false },
    };

    for (tools) |tool| {
        const module = b.createModule(.{
            .root_source_file = b.path(tool.source),
            .target = target,
            .optimize = optimize,
        });
        if (tool.runtime_version) module.addOptions("build_options", options);
        const exe = b.addExecutable(.{ .name = tool.name, .root_module = module });
        b.installArtifact(exe);
    }
}
