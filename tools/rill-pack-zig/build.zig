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
    // ReleaseSafe keeps the safety checks but also emits full DWARF by default,
    // which triples the size of a tool that is shipped as a release asset. Strip
    // it for every non-Debug build (RL-10); Debug keeps the debug info.
    const strip = b.option(bool, "strip", "Strip debug info (default: on except for Debug)") orelse (optimize != .debug);

    const options = b.addOptions();
    options.addOption([]const u8, "version", version);

    // `rill-pack-zig` is the pack-only shipped tool. The remaining binaries are
    // byte-level parity probes used by `scripts/rill-pack-parity.sh`; they are
    // build-only development aids and are never installed as release assets.
    // The Rust full CLI owns the public `rill-pack` name and index commands.
    const tools = [_]struct { name: []const u8, source: []const u8, runtime_version: bool }{
        .{ .name = "rill-pack-zig", .source = "src/main_rill_pack.zig", .runtime_version = true },
        .{ .name = "floatcheck", .source = "src/tool_floatcheck.zig", .runtime_version = false },
        .{ .name = "jsoncanon", .source = "src/tool_jsoncanon.zig", .runtime_version = false },
        .{ .name = "keygen", .source = "src/tool_keygen.zig", .runtime_version = false },
        .{ .name = "semvertest", .source = "src/tool_semvertest.zig", .runtime_version = false },
    };

    for (tools) |tool| {
        const module = b.createModule(.{
            .root_source_file = b.path(tool.source),
            .target = target,
            .optimize = optimize,
            .strip = strip,
        });
        if (tool.runtime_version) module.addOptions("build_options", options);
        const exe = b.addExecutable(.{ .name = tool.name, .root_module = module });
        b.installArtifact(exe);
    }

    // `zig build test` runs the unit tests of every module the binaries use, so
    // the JSON/ZIP/SemVer contracts are exercised by the same sources that ship.
    const test_module = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
    });
    test_module.addOptions("build_options", options);
    const unit_tests = b.addTest(.{ .root_module = test_module });
    const run_unit_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run the rill-pack unit tests");
    test_step.dependOn(&run_unit_tests.step);
}
