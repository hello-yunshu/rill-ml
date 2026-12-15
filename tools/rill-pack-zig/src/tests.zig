//! Unit-test aggregator for `zig build test`.
//!
//! Every module the tool ships is imported here so `zig build test` exercises the
//! same sources the binaries are built from (RL-02: no separate, weaker build).

test {
    _ = @import("json.zig");
    _ = @import("semver.zig");
    _ = @import("zip.zig");
    _ = @import("keys.zig");
    _ = @import("rill_pack.zig");
}
