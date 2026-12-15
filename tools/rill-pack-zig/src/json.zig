//! serde_json-compatible JSON value, parser and serializers.
//!
//! Byte-exactness contract (validated against `tools/rill-pack-zig/oracle`, which links
//! the pinned serde_json the production tools use):
//!   * numbers are parsed with serde_json's *default* algorithm (the committed
//!     Cargo.lock has neither `float_roundtrip` nor `arbitrary_precision`), so
//!     floats are `(significand as f64) * / POW10[exp]`, not correctly rounded
//!     strtod. Parsing is therefore reproduced operation-for-operation.
//!   * object keys are byte-sorted (serde_json's `Map` is a `BTreeMap`);
//!     duplicate keys collapse with the *last* value winning.
//!   * strings use serde_json's ESCAPE table: only `"` `\` and the eight
//!     control characters it names are escaped; other C0 bytes become lowercase
//!     `\u00xx`; 0x7F and non-ASCII are emitted raw.
//!   * floats are rendered like `zmij` (Schubfach): plain decimal when the
//!     leading digit exponent is in [-5, 15], otherwise `d[.ddd]e[-]EXP`.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const ParseError = error{
    Syntax,
    UnexpectedEndOfInput,
    InvalidNumber,
    NumberOutOfRange,
    InvalidEscape,
    InvalidUnicode,
    DuplicateKey,
    DepthLimitExceeded,
    TrailingCharacters,
    OutOfMemory,
};

pub const Member = struct {
    key: []const u8,
    value: Value,
};

pub const Value = union(enum) {
    null,
    boolean: bool,
    pos_int: u64,
    neg_int: i64,
    float: f64,
    string: []const u8,
    array: []Value,
    object: []Member,

    pub fn get(self: Value, key: []const u8) ?Value {
        switch (self) {
            .object => |members| {
                for (members) |member| {
                    if (std.mem.eql(u8, member.key, key)) return member.value;
                }
                return null;
            },
            else => return null,
        }
    }
};

/// Growable byte sink. All serializers write through this so that the byte
/// layout stays explicit (no implicit formatter behaviour).
pub const Buf = struct {
    list: std.ArrayList(u8) = .empty,
    alloc: Allocator,

    pub fn init(alloc: Allocator) Buf {
        return .{ .alloc = alloc };
    }

    pub fn append(self: *Buf, bytes: []const u8) !void {
        try self.list.appendSlice(self.alloc, bytes);
    }

    pub fn byte(self: *Buf, b: u8) !void {
        try self.list.append(self.alloc, b);
    }

    pub fn repeat(self: *Buf, b: u8, count: usize) !void {
        try self.list.appendNTimes(self.alloc, b, count);
    }

    pub fn items(self: *const Buf) []const u8 {
        return self.list.items;
    }

    pub fn deinit(self: *Buf) void {
        self.list.deinit(self.alloc);
    }
};

pub fn appendU64(buf: *Buf, value: u64) !void {
    var tmp: [20]u8 = undefined;
    var index: usize = tmp.len;
    var remaining = value;
    while (true) {
        index -= 1;
        tmp[index] = '0' + @as(u8, @intCast(remaining % 10));
        remaining /= 10;
        if (remaining == 0) break;
    }
    try buf.append(tmp[index..]);
}

pub fn appendI64(buf: *Buf, value: i64) !void {
    if (value < 0) {
        try buf.byte('-');
        // Negating i64::MIN overflows, so cast through u64 first.
        const magnitude: u64 = @as(u64, @bitCast(value)) ^ 0xFFFF_FFFF_FFFF_FFFF;
        try appendU64(buf, magnitude + 1);
    } else {
        try appendU64(buf, @intCast(value));
    }
}

// ---------------------------------------------------------------------------
// Number parsing (serde_json default configuration)
// ---------------------------------------------------------------------------

/// serde_json's `POW10` table (1e0 .. 1e308) as exact IEEE-754 bit patterns,
/// copied from the pinned `serde_json` source so the float parsing arithmetic is
/// bit-identical.
const pow10: [309]f64 = blk: {
    const bits = [309]u64{
    0x3ff0000000000000, 0x4024000000000000, 0x4059000000000000, 0x408f400000000000,
    0x40c3880000000000, 0x40f86a0000000000, 0x412e848000000000, 0x416312d000000000,
    0x4197d78400000000, 0x41cdcd6500000000, 0x4202a05f20000000, 0x42374876e8000000,
    0x426d1a94a2000000, 0x42a2309ce5400000, 0x42d6bcc41e900000, 0x430c6bf526340000,
    0x4341c37937e08000, 0x4376345785d8a000, 0x43abc16d674ec800, 0x43e158e460913d00,
    0x4415af1d78b58c40, 0x444b1ae4d6e2ef50, 0x4480f0cf064dd592, 0x44b52d02c7e14af6,
    0x44ea784379d99db4, 0x45208b2a2c280291, 0x4554adf4b7320335, 0x4589d971e4fe8402,
    0x45c027e72f1f1281, 0x45f431e0fae6d721, 0x46293e5939a08cea, 0x465f8def8808b024,
    0x4693b8b5b5056e17, 0x46c8a6e32246c99c, 0x46fed09bead87c03, 0x4733426172c74d82,
    0x476812f9cf7920e3, 0x479e17b84357691b, 0x47d2ced32a16a1b1, 0x48078287f49c4a1d,
    0x483d6329f1c35ca5, 0x48725dfa371a19e7, 0x48a6f578c4e0a061, 0x48dcb2d6f618c879,
    0x4911efc659cf7d4c, 0x49466bb7f0435c9e, 0x497c06a5ec5433c6, 0x49b18427b3b4a05c,
    0x49e5e531a0a1c873, 0x4a1b5e7e08ca3a8f, 0x4a511b0ec57e649a, 0x4a8561d276ddfdc0,
    0x4ababa4714957d30, 0x4af0b46c6cdd6e3e, 0x4b24e1878814c9ce, 0x4b5a19e96a19fc41,
    0x4b905031e2503da9, 0x4bc4643e5ae44d13, 0x4bf97d4df19d6057, 0x4c2fdca16e04b86d,
    0x4c63e9e4e4c2f344, 0x4c98e45e1df3b015, 0x4ccf1d75a5709c1b, 0x4d03726987666191,
    0x4d384f03e93ff9f5, 0x4d6e62c4e38ff872, 0x4da2fdbb0e39fb47, 0x4dd7bd29d1c87a19,
    0x4e0dac74463a989f, 0x4e428bc8abe49f64, 0x4e772ebad6ddc73d, 0x4eacfa698c95390c,
    0x4ee21c81f7dd43a7, 0x4f16a3a275d49491, 0x4f4c4c8b1349b9b5, 0x4f81afd6ec0e1411,
    0x4fb61bcca7119916, 0x4feba2bfd0d5ff5b, 0x502145b7e285bf99, 0x50559725db272f7f,
    0x508afcef51f0fb5f, 0x50c0de1593369d1b, 0x50f5159af8044462, 0x512a5b01b605557b,
    0x516078e111c3556d, 0x5194971956342ac8, 0x51c9bcdfabc1357a, 0x5200160bcb58c16c,
    0x52341b8ebe2ef1c7, 0x526922726dbaae39, 0x529f6b0f092959c7, 0x52d3a2e965b9d81d,
    0x53088ba3bf284e24, 0x533eae8caef261ad, 0x53732d17ed577d0c, 0x53a7f85de8ad5c4f,
    0x53ddf67562d8b363, 0x5412ba095dc7701e, 0x5447688bb5394c25, 0x547d42aea2879f2e,
    0x54b249ad2594c37d, 0x54e6dc186ef9f45c, 0x551c931e8ab87173, 0x5551dbf316b346e8,
    0x558652efdc6018a2, 0x55bbe7abd3781eca, 0x55f170cb642b133f, 0x5625ccfe3d35d80e,
    0x565b403dcc834e12, 0x569108269fd210cb, 0x56c54a3047c694fe, 0x56fa9cbc59b83a3d,
    0x5730a1f5b8132466, 0x5764ca732617ed80, 0x5799fd0fef9de8e0, 0x57d03e29f5c2b18c,
    0x58044db473335def, 0x583961219000356b, 0x586fb969f40042c5, 0x58a3d3e2388029bb,
    0x58d8c8dac6a0342a, 0x590efb1178484135, 0x59435ceaeb2d28c1, 0x59783425a5f872f1,
    0x59ae412f0f768fad, 0x59e2e8bd69aa19cc, 0x5a17a2ecc414a03f, 0x5a4d8ba7f519c84f,
    0x5a827748f9301d32, 0x5ab7151b377c247e, 0x5aecda62055b2d9e, 0x5b22087d4358fc82,
    0x5b568a9c942f3ba3, 0x5b8c2d43b93b0a8c, 0x5bc19c4a53c4e697, 0x5bf6035ce8b6203d,
    0x5c2b843422e3a84d, 0x5c6132a095ce4930, 0x5c957f48bb41db7c, 0x5ccadf1aea12525b,
    0x5d00cb70d24b7379, 0x5d34fe4d06de5057, 0x5d6a3de04895e46d, 0x5da066ac2d5daec4,
    0x5dd4805738b51a75, 0x5e09a06d06e26112, 0x5e400444244d7cab, 0x5e7405552d60dbd6,
    0x5ea906aa78b912cc, 0x5edf485516e7577f, 0x5f138d352e5096af, 0x5f48708279e4bc5b,
    0x5f7e8ca3185deb72, 0x5fb317e5ef3ab327, 0x5fe7dddf6b095ff1, 0x601dd55745cbb7ed,
    0x6052a5568b9f52f4, 0x60874eac2e8727b1, 0x60bd22573a28f19d, 0x60f2357684599702,
    0x6126c2d4256ffcc3, 0x615c73892ecbfbf4, 0x6191c835bd3f7d78, 0x61c63a432c8f5cd6,
    0x61fbc8d3f7b3340c, 0x62315d847ad00087, 0x6265b4e5998400a9, 0x629b221effe500d4,
    0x62d0f5535fef2084, 0x630532a837eae8a5, 0x633a7f5245e5a2cf, 0x63708f936baf85c1,
    0x63a4b378469b6732, 0x63d9e056584240fe, 0x64102c35f729689f, 0x6444374374f3c2c6,
    0x647945145230b378, 0x64af965966bce056, 0x64e3bdf7e0360c36, 0x6518ad75d8438f43,
    0x654ed8d34e547314, 0x6583478410f4c7ec, 0x65b819651531f9e8, 0x65ee1fbe5a7e7861,
    0x6622d3d6f88f0b3d, 0x665788ccb6b2ce0c, 0x668d6affe45f818f, 0x66c262dfeebbb0f9,
    0x66f6fb97ea6a9d38, 0x672cba7de5054486, 0x6761f48eaf234ad4, 0x679671b25aec1d89,
    0x67cc0e1ef1a724eb, 0x680188d357087713, 0x6835eb082cca94d7, 0x686b65ca37fd3a0d,
    0x68a11f9e62fe4448, 0x68d56785fbbdd55a, 0x690ac1677aad4ab1, 0x6940b8e0acac4eaf,
    0x6974e718d7d7625a, 0x69aa20df0dcd3af1, 0x69e0548b68a044d6, 0x6a1469ae42c8560c,
    0x6a498419d37a6b8f, 0x6a7fe52048590673, 0x6ab3ef342d37a408, 0x6ae8eb0138858d0a,
    0x6b1f25c186a6f04c, 0x6b537798f4285630, 0x6b88557f31326bbb, 0x6bbe6adefd7f06aa,
    0x6bf302cb5e6f642a, 0x6c27c37e360b3d35, 0x6c5db45dc38e0c82, 0x6c9290ba9a38c7d1,
    0x6cc734e940c6f9c6, 0x6cfd022390f8b837, 0x6d3221563a9b7323, 0x6d66a9abc9424feb,
    0x6d9c5416bb92e3e6, 0x6dd1b48e353bce70, 0x6e0621b1c28ac20c, 0x6e3baa1e332d728f,
    0x6e714a52dffc6799, 0x6ea59ce797fb817f, 0x6edb04217dfa61df, 0x6f10e294eebc7d2c,
    0x6f451b3a2a6b9c76, 0x6f7a6208b5068394, 0x6fb07d457124123d, 0x6fe49c96cd6d16cc,
    0x7019c3bc80c85c7f, 0x70501a55d07d39cf, 0x708420eb449c8843, 0x70b9292615c3aa54,
    0x70ef736f9b3494e9, 0x7123a825c100dd11, 0x7158922f31411456, 0x718eb6bafd91596b,
    0x71c33234de7ad7e3, 0x71f7fec216198ddc, 0x722dfe729b9ff153, 0x7262bf07a143f6d4,
    0x72976ec98994f489, 0x72cd4a7bebfa31ab, 0x73024e8d737c5f0b, 0x7336e230d05b76cd,
    0x736c9abd04725481, 0x73a1e0b622c774d0, 0x73d658e3ab795204, 0x740bef1c9657a686,
    0x74417571ddf6c814, 0x7475d2ce55747a18, 0x74ab4781ead1989e, 0x74e10cb132c2ff63,
    0x75154fdd7f73bf3c, 0x754aa3d4df50af0b, 0x7580a6650b926d67, 0x75b4cffe4e7708c0,
    0x75ea03fde214caf1, 0x7620427ead4cfed6, 0x7654531e58a03e8c, 0x768967e5eec84e2f,
    0x76bfc1df6a7a61bb, 0x76f3d92ba28c7d15, 0x7728cf768b2f9c5a, 0x775f03542dfb8370,
    0x779362149cbd3226, 0x77c83a99c3ec7eb0, 0x77fe494034e79e5c, 0x7832edc82110c2f9,
    0x7867a93a2954f3b8, 0x789d9388b3aa30a5, 0x78d27c35704a5e67, 0x79071b42cc5cf601,
    0x793ce2137f743382, 0x79720d4c2fa8a031, 0x79a6909f3b92c83d, 0x79dc34c70a777a4d,
    0x7a11a0fc668aac70, 0x7a46093b802d578c, 0x7a7b8b8a6038ad6f, 0x7ab137367c236c65,
    0x7ae585041b2c477f, 0x7b1ae64521f7595e, 0x7b50cfeb353a97db, 0x7b8503e602893dd2,
    0x7bba44df832b8d46, 0x7bf06b0bb1fb384c, 0x7c2485ce9e7a065f, 0x7c59a742461887f6,
    0x7c9008896bcf54fa, 0x7cc40aabc6c32a38, 0x7cf90d56b873f4c7, 0x7d2f50ac6690f1f8,
    0x7d63926bc01a973b, 0x7d987706b0213d0a, 0x7dce94c85c298c4c, 0x7e031cfd3999f7b0,
    0x7e37e43c8800759c, 0x7e6ddd4baa009303, 0x7ea2aa4f4a405be2, 0x7ed754e31cd072da,
    0x7f0d2a1be4048f90, 0x7f423a516e82d9ba, 0x7f76c8e5ca239029, 0x7fac7b1f3cac7433,
    0x7fe1ccf385ebc8a0,
    };
    var table: [309]f64 = undefined;
    for (bits, 0..) |pattern, index| table[index] = @bitCast(pattern);
    break :blk table;
};

const Number = union(enum) {
    u64: u64,
    i64: i64,
    f64: f64,
};

fn f64FromParts(positive: bool, significand: u64, exponent_value: i32) ParseError!f64 {
    var f: f64 = @floatFromInt(significand);
    var exponent = exponent_value;
    while (true) {
        const magnitude: u64 = if (exponent < 0)
            @as(u64, @as(u32, @bitCast(-%exponent)))
        else
            @intCast(exponent);
        if (magnitude < pow10.len) {
            const pow = pow10[@intCast(magnitude)];
            if (exponent >= 0) {
                f *= pow;
                if (std.math.isInf(f)) return ParseError.NumberOutOfRange;
            } else {
                f /= pow;
            }
            break;
        } else {
            if (f == 0.0) break;
            if (exponent >= 0) return ParseError.NumberOutOfRange;
            f /= 1e308;
            exponent += 308;
        }
    }
    return if (positive) f else -f;
}

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------

pub const Parser = struct {
    input: []const u8,
    pos: usize = 0,
    alloc: Allocator,
    depth: usize = 0,
    /// Nesting level of the object currently being parsed (0 = outside).
    object_depth: usize = 0,
    /// A key repeated inside the root object. `serde_json::Value` collapses it
    /// (last value wins) but a derived `serde` *struct* rejects the document
    /// with "duplicate field", so the information is kept for the typed
    /// manifest/checksums contract (RL-03).
    root_duplicate: bool = false,
    /// A key repeated in any object of the document.
    any_duplicate: bool = false,

    const max_depth = 128;

    pub fn init(alloc: Allocator, input: []const u8) Parser {
        return .{ .input = input, .alloc = alloc };
    }

    fn peek(self: *Parser) ?u8 {
        if (self.pos >= self.input.len) return null;
        return self.input[self.pos];
    }

    fn peekOrNull(self: *Parser) u8 {
        return self.peek() orelse 0;
    }

    fn advance(self: *Parser) ?u8 {
        if (self.pos >= self.input.len) return null;
        const byte = self.input[self.pos];
        self.pos += 1;
        return byte;
    }

    fn skipWhitespace(self: *Parser) void {
        while (self.pos < self.input.len) {
            switch (self.input[self.pos]) {
                ' ', '\t', '\n', '\r' => self.pos += 1,
                else => return,
            }
        }
    }

    pub fn parseDocument(self: *Parser) ParseError!Value {
        self.skipWhitespace();
        const value = try self.parseValue();
        self.skipWhitespace();
        if (self.pos != self.input.len) return ParseError.TrailingCharacters;
        return value;
    }

    fn parseValue(self: *Parser) ParseError!Value {
        self.depth += 1;
        defer self.depth -= 1;
        if (self.depth > max_depth) return ParseError.DepthLimitExceeded;

        const byte = self.peek() orelse return ParseError.UnexpectedEndOfInput;
        switch (byte) {
            'n' => {
                try self.expectLiteral("null");
                return Value.null;
            },
            't' => {
                try self.expectLiteral("true");
                return Value{ .boolean = true };
            },
            'f' => {
                try self.expectLiteral("false");
                return Value{ .boolean = false };
            },
            '"' => return Value{ .string = try self.parseString() },
            '[' => return self.parseArray(),
            '{' => return self.parseObject(),
            '-', '0'...'9' => return self.parseNumberValue(),
            else => return ParseError.Syntax,
        }
    }

    fn expectLiteral(self: *Parser, literal: []const u8) ParseError!void {
        if (self.input.len - self.pos < literal.len) return ParseError.UnexpectedEndOfInput;
        if (!std.mem.eql(u8, self.input[self.pos .. self.pos + literal.len], literal)) {
            return ParseError.Syntax;
        }
        self.pos += literal.len;
    }

    fn parseArray(self: *Parser) ParseError!Value {
        self.pos += 1; // '['
        var items: std.ArrayList(Value) = .empty;
        errdefer items.deinit(self.alloc);
        self.skipWhitespace();
        if (self.peekOrNull() == ']') {
            self.pos += 1;
            return Value{ .array = try items.toOwnedSlice(self.alloc) };
        }
        while (true) {
            self.skipWhitespace();
            const value = try self.parseValue();
            try items.append(self.alloc, value);
            self.skipWhitespace();
            switch (self.advance() orelse return ParseError.UnexpectedEndOfInput) {
                ',' => continue,
                ']' => break,
                else => return ParseError.Syntax,
            }
        }
        return Value{ .array = try items.toOwnedSlice(self.alloc) };
    }

    fn parseObject(self: *Parser) ParseError!Value {
        self.pos += 1; // '{'
        self.object_depth += 1;
        defer self.object_depth -= 1;
        var members: std.ArrayList(Member) = .empty;
        errdefer members.deinit(self.alloc);
        self.skipWhitespace();
        if (self.peekOrNull() == '}') {
            self.pos += 1;
            return Value{ .object = try members.toOwnedSlice(self.alloc) };
        }
        while (true) {
            self.skipWhitespace();
            if (self.peekOrNull() != '"') return ParseError.Syntax;
            const key = try self.parseString();
            self.skipWhitespace();
            if ((self.advance() orelse return ParseError.UnexpectedEndOfInput) != ':') {
                return ParseError.Syntax;
            }
            self.skipWhitespace();
            const value = try self.parseValue();
            // serde_json stores objects in a BTreeMap: a repeated key replaces
            // the earlier value while keeping one entry. Typed `serde` structs
            // reject the document instead, so remember that it happened.
            var replaced = false;
            for (members.items) |*member| {
                if (std.mem.eql(u8, member.key, key)) {
                    member.value = value;
                    replaced = true;
                    break;
                }
            }
            if (replaced) {
                self.any_duplicate = true;
                if (self.object_depth == 1) self.root_duplicate = true;
            } else {
                try members.append(self.alloc, .{ .key = key, .value = value });
            }
            self.skipWhitespace();
            switch (self.advance() orelse return ParseError.UnexpectedEndOfInput) {
                ',' => continue,
                '}' => break,
                else => return ParseError.Syntax,
            }
        }
        return Value{ .object = try members.toOwnedSlice(self.alloc) };
    }

    fn parseString(self: *Parser) ParseError![]const u8 {
        self.pos += 1; // opening quote
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.alloc);
        while (true) {
            const byte = self.advance() orelse return ParseError.UnexpectedEndOfInput;
            switch (byte) {
                '"' => break,
                '\\' => {
                    const escape = self.advance() orelse return ParseError.UnexpectedEndOfInput;
                    switch (escape) {
                        '"' => try out.append(self.alloc, '"'),
                        '\\' => try out.append(self.alloc, '\\'),
                        '/' => try out.append(self.alloc, '/'),
                        'b' => try out.append(self.alloc, 0x08),
                        'f' => try out.append(self.alloc, 0x0C),
                        'n' => try out.append(self.alloc, '\n'),
                        'r' => try out.append(self.alloc, '\r'),
                        't' => try out.append(self.alloc, '\t'),
                        'u' => {
                            const first = try self.parseHex4();
                            var code_point: u21 = first;
                            if (first >= 0xD800 and first <= 0xDBFF) {
                                // High surrogate: a matching low surrogate must follow.
                                if ((self.advance() orelse return ParseError.UnexpectedEndOfInput) != '\\') {
                                    return ParseError.InvalidUnicode;
                                }
                                if ((self.advance() orelse return ParseError.UnexpectedEndOfInput) != 'u') {
                                    return ParseError.InvalidUnicode;
                                }
                                const second = try self.parseHex4();
                                if (second < 0xDC00 or second > 0xDFFF) return ParseError.InvalidUnicode;
                                code_point = 0x10000 +
                                    (@as(u21, first - 0xD800) << 10) +
                                    @as(u21, second - 0xDC00);
                            } else if (first >= 0xDC00 and first <= 0xDFFF) {
                                return ParseError.InvalidUnicode;
                            }
                            var encoded: [4]u8 = undefined;
                            const length = std.unicode.utf8Encode(code_point, &encoded) catch
                                return ParseError.InvalidUnicode;
                            try out.appendSlice(self.alloc, encoded[0..length]);
                        },
                        else => return ParseError.InvalidEscape,
                    }
                },
                0x00...0x1F => return ParseError.Syntax,
                else => try out.append(self.alloc, byte),
            }
        }
        const text = try out.toOwnedSlice(self.alloc);
        // serde_json decodes JSON strings into Rust `String`s, so a raw byte
        // sequence that is not valid UTF-8 (truncated character, overlong
        // encoding, lone continuation byte, surrogate half) is rejected rather
        // than carried through opaquely (RL-04).
        if (!std.unicode.utf8ValidateSlice(text)) return ParseError.InvalidUnicode;
        return text;
    }

    fn parseHex4(self: *Parser) ParseError!u16 {
        if (self.input.len - self.pos < 4) return ParseError.UnexpectedEndOfInput;
        var value: u16 = 0;
        for (self.input[self.pos .. self.pos + 4]) |byte| {
            const digit: u16 = switch (byte) {
                '0'...'9' => byte - '0',
                'a'...'f' => byte - 'a' + 10,
                'A'...'F' => byte - 'A' + 10,
                else => return ParseError.InvalidUnicode,
            };
            value = value * 16 + digit;
        }
        self.pos += 4;
        return value;
    }

    fn parseNumberValue(self: *Parser) ParseError!Value {
        const number = try self.parseNumber();
        return switch (number) {
            .u64 => |v| Value{ .pos_int = v },
            .i64 => |v| Value{ .neg_int = v },
            .f64 => |v| Value{ .float = v },
        };
    }

    fn parseNumber(self: *Parser) ParseError!Number {
        var positive = true;
        if (self.peekOrNull() == '-') {
            self.pos += 1;
            positive = false;
        }
        const first = self.advance() orelse return ParseError.UnexpectedEndOfInput;
        var significand: u64 = 0;
        switch (first) {
            '0' => {
                if (self.peek()) |next| {
                    if (next >= '0' and next <= '9') return ParseError.InvalidNumber;
                }
            },
            '1'...'9' => {
                significand = first - '0';
                while (self.peek()) |next| {
                    if (next < '0' or next > '9') break;
                    const digit: u64 = next - '0';
                    const multiplied = @mulWithOverflow(significand, 10);
                    if (multiplied[1] != 0) return self.parseLongInteger(positive, significand);
                    const added = @addWithOverflow(multiplied[0], digit);
                    if (added[1] != 0) return self.parseLongInteger(positive, significand);
                    self.pos += 1;
                    significand = added[0];
                }
            },
            else => return ParseError.InvalidNumber,
        }
        return self.parseNumberTail(positive, significand);
    }

    fn parseNumberTail(self: *Parser, positive: bool, significand: u64) ParseError!Number {
        switch (self.peekOrNull()) {
            '.' => return Number{ .f64 = try self.parseDecimal(positive, significand, 0) },
            'e', 'E' => return Number{ .f64 = try self.parseExponent(positive, significand, 0) },
            else => {
                if (positive) return Number{ .u64 = significand };
                // serde_json: `let neg = (significand as i64).wrapping_neg();`
                // then falls back to f64 when that underflows (or on `-0`).
                const neg: i64 = @bitCast(significand);
                const wrapped = neg *% -1;
                if (wrapped >= 0) {
                    return Number{ .f64 = -@as(f64, @floatFromInt(significand)) };
                }
                return Number{ .i64 = wrapped };
            },
        }
    }

    fn parseLongInteger(self: *Parser, positive: bool, significand: u64) ParseError!Number {
        var exponent: i32 = 0;
        while (true) {
            switch (self.peekOrNull()) {
                '0'...'9' => {
                    self.pos += 1;
                    exponent += 1;
                },
                '.' => return Number{ .f64 = try self.parseDecimal(positive, significand, exponent) },
                'e', 'E' => return Number{ .f64 = try self.parseExponent(positive, significand, exponent) },
                else => return Number{ .f64 = try f64FromParts(positive, significand, exponent) },
            }
        }
    }

    fn parseDecimal(
        self: *Parser,
        positive: bool,
        start_significand: u64,
        exponent_before: i32,
    ) ParseError!f64 {
        self.pos += 1; // '.'
        var significand = start_significand;
        var exponent_after: i32 = 0;
        while (self.peek()) |byte| {
            if (byte < '0' or byte > '9') break;
            const digit: u64 = byte - '0';
            const multiplied = @mulWithOverflow(significand, 10);
            if (multiplied[1] != 0) {
                return self.parseDecimalOverflow(positive, significand, exponent_before + exponent_after);
            }
            const added = @addWithOverflow(multiplied[0], digit);
            if (added[1] != 0) {
                return self.parseDecimalOverflow(positive, significand, exponent_before + exponent_after);
            }
            self.pos += 1;
            significand = added[0];
            exponent_after -= 1;
        }
        if (exponent_after == 0) {
            if (self.pos >= self.input.len) return ParseError.UnexpectedEndOfInput;
            return ParseError.InvalidNumber;
        }
        const exponent = exponent_before + exponent_after;
        return switch (self.peekOrNull()) {
            'e', 'E' => self.parseExponent(positive, significand, exponent),
            else => f64FromParts(positive, significand, exponent),
        };
    }

    fn parseDecimalOverflow(
        self: *Parser,
        positive: bool,
        significand: u64,
        exponent: i32,
    ) ParseError!f64 {
        // serde_json ignores all further fraction digits once the u64
        // significand would overflow.
        while (self.peek()) |byte| {
            if (byte < '0' or byte > '9') break;
            self.pos += 1;
        }
        return switch (self.peekOrNull()) {
            'e', 'E' => self.parseExponent(positive, significand, exponent),
            else => f64FromParts(positive, significand, exponent),
        };
    }

    fn parseExponent(self: *Parser, positive: bool, significand: u64, starting: i32) ParseError!f64 {
        self.pos += 1; // 'e'
        var positive_exp = true;
        switch (self.peekOrNull()) {
            '+' => self.pos += 1,
            '-' => {
                self.pos += 1;
                positive_exp = false;
            },
            else => {},
        }
        const first = self.advance() orelse return ParseError.UnexpectedEndOfInput;
        if (first < '0' or first > '9') return ParseError.InvalidNumber;
        var exp: i32 = first - '0';
        while (self.peek()) |byte| {
            if (byte < '0' or byte > '9') break;
            const digit: i32 = byte - '0';
            const multiplied = @mulWithOverflow(exp, 10);
            if (multiplied[1] != 0 or multiplied[0] > std.math.maxInt(i32) - digit) {
                return self.parseExponentOverflow(positive, significand == 0, positive_exp);
            }
            self.pos += 1;
            exp = multiplied[0] + digit;
        }
        const final_exp = if (positive_exp)
            std.math.add(i32, starting, exp) catch std.math.maxInt(i32)
        else
            std.math.sub(i32, starting, exp) catch std.math.minInt(i32);
        return f64FromParts(positive, significand, final_exp);
    }

    fn parseExponentOverflow(
        self: *Parser,
        positive: bool,
        zero_significand: bool,
        positive_exp: bool,
    ) ParseError!f64 {
        if (!zero_significand and positive_exp) return ParseError.NumberOutOfRange;
        while (self.peek()) |byte| {
            if (byte < '0' or byte > '9') break;
            self.pos += 1;
        }
        return if (positive) 0.0 else -0.0;
    }
};

pub fn parse(alloc: Allocator, input: []const u8) ParseError!Value {
    var parser = Parser.init(alloc, input);
    return parser.parseDocument();
}

/// Parse a *typed protocol document* (a pack manifest or `checksums.json`).
///
/// `serde_json::Value` collapses duplicate object keys (last value wins), which
/// is what `parse` keeps doing for payload documents. A derived `serde`
/// *struct*, however, rejects a repeated field with "duplicate field", so the
/// typed readers must see that difference before any type validation runs
/// (RL-03). Duplicates inside nested maps (`checksums.files`) are still
/// collapsed, matching `BTreeMap` deserialisation.
pub fn parseTyped(alloc: Allocator, input: []const u8) ParseError!Value {
    var parser = Parser.init(alloc, input);
    const value = try parser.parseDocument();
    if (parser.root_duplicate) return ParseError.DuplicateKey;
    return value;
}

// ---------------------------------------------------------------------------
// Float rendering (zmij / Schubfach presentation)
// ---------------------------------------------------------------------------

pub const FloatError = error{ NonFinite, FormatFailed };

pub fn appendFloat(buf: *Buf, value: f64) (FloatError || Allocator.Error)!void {
    if (!std.math.isFinite(value)) return FloatError.NonFinite;
    const negative = std.math.signbit(value);
    if (value == 0) {
        if (negative) try buf.append("-0.0") else try buf.append("0.0");
        return;
    }
    // Shortest round-trip digits come from the standard library formatter; the
    // presentation (decimal vs scientific, `+` on positive exponents, and the
    // mandatory `.0`) is then applied to match zmij exactly.
    var scratch: [64]u8 = undefined;
    const rendered = std.fmt.bufPrint(&scratch, "{e}", .{value}) catch return FloatError.FormatFailed;

    var cursor: usize = 0;
    if (rendered.len > 0 and rendered[0] == '-') cursor = 1;
    var digits_buf: [32]u8 = undefined;
    var digit_count: usize = 0;
    var exponent: i32 = 0;
    var seen_point = false;
    while (cursor < rendered.len) : (cursor += 1) {
        const byte = rendered[cursor];
        if (byte == '.') {
            seen_point = true;
            continue;
        }
        if (byte == 'e' or byte == 'E') break;
        digits_buf[digit_count] = byte;
        digit_count += 1;
        if (!seen_point) exponent += 1;
    }
    if (cursor < rendered.len) {
        // Skip 'e' and parse the exponent.
        cursor += 1;
        var sign: i32 = 1;
        if (cursor < rendered.len and (rendered[cursor] == '-' or rendered[cursor] == '+')) {
            if (rendered[cursor] == '-') sign = -1;
            cursor += 1;
        }
        var parsed: i32 = 0;
        while (cursor < rendered.len) : (cursor += 1) {
            parsed = parsed * 10 + @as(i32, rendered[cursor] - '0');
        }
        exponent = sign * parsed + (exponent - 1);
    } else {
        exponent -= 1;
    }
    // Trim trailing zeros (the standard formatter should not emit them).
    while (digit_count > 1 and digits_buf[digit_count - 1] == '0') digit_count -= 1;
    const digits = digits_buf[0..digit_count];

    if (negative) try buf.byte('-');
    if (exponent >= -5 and exponent <= 15) {
        const n: i32 = @intCast(digit_count);
        if (n - 1 <= exponent) {
            try buf.append(digits);
            try buf.repeat('0', @intCast(exponent + 1 - n));
            try buf.append(".0");
        } else if (exponent >= 0) {
            const split: usize = @intCast(exponent + 1);
            try buf.append(digits[0..split]);
            try buf.byte('.');
            try buf.append(digits[split..]);
        } else {
            try buf.append("0.");
            try buf.repeat('0', @intCast(-exponent - 1));
            try buf.append(digits);
        }
        return;
    }
    try buf.byte(digits[0]);
    if (digit_count > 1) {
        try buf.byte('.');
        try buf.append(digits[1..]);
    }
    try buf.byte('e');
    if (exponent >= 0) {
        try buf.byte('+');
        try appendU64(buf, @intCast(exponent));
    } else {
        try buf.byte('-');
        try appendU64(buf, @intCast(-exponent));
    }
}

// ---------------------------------------------------------------------------
// Serializers
// ---------------------------------------------------------------------------

fn escapeString(buf: *Buf, value: []const u8) !void {
    // A serde_json `String` can never hold invalid UTF-8, so emitting one is a
    // contract violation: the writer refuses instead of producing a document
    // that the reference implementation would reject (RL-04).
    if (!std.unicode.utf8ValidateSlice(value)) return error.InvalidUtf8;
    const hex_digits = "0123456789abcdef";
    try buf.byte('"');
    for (value) |byte| {
        switch (byte) {
            '"' => try buf.append("\\\""),
            '\\' => try buf.append("\\\\"),
            0x08 => try buf.append("\\b"),
            0x09 => try buf.append("\\t"),
            0x0A => try buf.append("\\n"),
            0x0C => try buf.append("\\f"),
            0x0D => try buf.append("\\r"),
            0x00...0x07, 0x0B, 0x0E...0x1F => {
                try buf.append("\\u00");
                try buf.byte(hex_digits[byte >> 4]);
                try buf.byte(hex_digits[byte & 0xF]);
            },
            else => try buf.byte(byte),
        }
    }
    try buf.byte('"');
}

fn sortMembers(alloc: Allocator, members: []const Member) ![]Member {
    const copy = try alloc.dupe(Member, members);
    std.mem.sort(Member, copy, {}, struct {
        fn lessThan(_: void, a: Member, b: Member) bool {
            return std.mem.order(u8, a.key, b.key) == .lt;
        }
    }.lessThan);
    return copy;
}

/// Compact, key-sorted serialization: the exact bytes the signature covers.
pub fn writeCanonical(buf: *Buf, value: Value) !void {
    switch (value) {
        .null => try buf.append("null"),
        .boolean => |v| try buf.append(if (v) "true" else "false"),
        .pos_int => |v| try appendU64(buf, v),
        .neg_int => |v| try appendI64(buf, v),
        .float => |v| try appendFloat(buf, v),
        .string => |v| try escapeString(buf, v),
        .array => |items| {
            try buf.byte('[');
            for (items, 0..) |item, index| {
                if (index > 0) try buf.byte(',');
                try writeCanonical(buf, item);
            }
            try buf.byte(']');
        },
        .object => |members| {
            const sorted = try sortMembers(buf.alloc, members);
            try buf.byte('{');
            for (sorted, 0..) |member, index| {
                if (index > 0) try buf.byte(',');
                try escapeString(buf, member.key);
                try buf.byte(':');
                try writeCanonical(buf, member.value);
            }
            try buf.byte('}');
        },
    }
}

fn indent(buf: *Buf, depth: usize) !void {
    try buf.repeat(' ', depth * 2);
}

/// `serde_json::to_vec_pretty` for a `Value` (keys sorted like a BTreeMap).
pub fn writePrettyValue(buf: *Buf, value: Value) !void {
    try writePrettyInner(buf, value, 0);
}

fn writePrettyInner(buf: *Buf, value: Value, depth: usize) !void {
    switch (value) {
        .array => |items| {
            if (items.len == 0) {
                try buf.append("[]");
                return;
            }
            try buf.append("[\n");
            for (items, 0..) |item, index| {
                if (index > 0) try buf.append(",\n");
                try indent(buf, depth + 1);
                try writePrettyInner(buf, item, depth + 1);
            }
            try buf.byte('\n');
            try indent(buf, depth);
            try buf.byte(']');
        },
        .object => |members| {
            if (members.len == 0) {
                try buf.append("{}");
                return;
            }
            const sorted = try sortMembers(buf.alloc, members);
            try buf.append("{\n");
            for (sorted, 0..) |member, index| {
                if (index > 0) try buf.append(",\n");
                try indent(buf, depth + 1);
                try escapeString(buf, member.key);
                try buf.append(": ");
                try writePrettyInner(buf, member.value, depth + 1);
            }
            try buf.byte('\n');
            try indent(buf, depth);
            try buf.byte('}');
        },
        else => try writeCanonical(buf, value),
    }
}

/// `serde_json::to_vec_pretty` for a struct: fields keep declaration order.
pub fn writePrettyOrdered(buf: *Buf, members: []const Member, depth: usize) !void {
    if (members.len == 0) {
        try buf.append("{}");
        return;
    }
    try buf.append("{\n");
    for (members, 0..) |member, index| {
        if (index > 0) try buf.append(",\n");
        try indent(buf, depth + 1);
        try escapeString(buf, member.key);
        try buf.append(": ");
        try writePrettyInner(buf, member.value, depth + 1);
    }
    try buf.byte('\n');
    try indent(buf, depth);
    try buf.byte('}');
}

// ---------------------------------------------------------------------------
// Tests (`zig build test`)
// ---------------------------------------------------------------------------

const testing = std.testing;

fn canonicalText(alloc: Allocator, input: []const u8) ![]u8 {
    const value = try parse(alloc, input);
    var buf = Buf.init(alloc);
    try writeCanonical(&buf, value);
    return buf.list.toOwnedSlice(alloc);
}

test "canonical bytes sort keys, keep last duplicate and match serde rules" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const alloc = arena_state.allocator();
    try testing.expectEqualStrings("{\"a\":1,\"b\":2}", try canonicalText(alloc, "{\"b\":2,\"a\":1}"));
    try testing.expectEqualStrings("{\"dup\":2}", try canonicalText(alloc, "{\"dup\":1,\"dup\":2}"));
    try testing.expectEqualStrings("[1,2.5,true,null]", try canonicalText(alloc, "[1,2.5,true,null]"));
    try testing.expectEqualStrings("\"\\u0001\\u0000\\u001f\"", try canonicalText(alloc, "\"\\u0001\\u0000\\u001f\""));
    try testing.expectEqualStrings("\"\u{00e9}\"", try canonicalText(alloc, "\"\\u00e9\""));
    try testing.expectEqualStrings("\"\u{1f600}\"", try canonicalText(alloc, "\"\\ud83d\\ude00\""));
}

test "typed documents reject duplicate root fields but collapse nested maps" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const alloc = arena_state.allocator();
    try testing.expectError(ParseError.DuplicateKey, parseTyped(alloc, "{\"a\":1,\"a\":2}"));
    // Nested maps are deserialised as a map, where the crate's BTreeMap keeps
    // the last value: no error, last value wins.
    const value = try parseTyped(alloc, "{\"files\":{\"k\":\"1\",\"k\":\"2\"}}");
    try testing.expectEqualStrings("2", value.get("files").?.get("k").?.string);
}

test "invalid UTF-8, lone surrogates and control characters are rejected" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const alloc = arena_state.allocator();
    try testing.expectError(ParseError.InvalidUnicode, parse(alloc, "\"\xc3\""));
    try testing.expectError(ParseError.InvalidUnicode, parse(alloc, "\"\xff\""));
    try testing.expectError(ParseError.InvalidUnicode, parse(alloc, "\"\xc0\xaf\""));
    try testing.expectError(ParseError.InvalidUnicode, parse(alloc, "\"\x80\""));
    try testing.expectError(ParseError.InvalidUnicode, parse(alloc, "\"\\ud800\""));
    try testing.expectError(ParseError.InvalidUnicode, parse(alloc, "\"\\udc00\""));
    try testing.expectError(ParseError.InvalidUnicode, parse(alloc, "\"\\ud800\\u0041\""));
    try testing.expectError(ParseError.Syntax, parse(alloc, "\"a\x01\""));
    // A valid surrogate pair still decodes.
    try testing.expect((try parse(alloc, "\"\\ud83d\\ude00\"")).string.len == 4);
}

test "number contract: integers, floats and out-of-range literals" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const alloc = arena_state.allocator();
    try testing.expectEqualStrings("18446744073709551615", try canonicalText(alloc, "18446744073709551615"));
    try testing.expectEqualStrings("-9223372036854775808", try canonicalText(alloc, "-9223372036854775808"));
    // Beyond the integer range serde_json falls back to f64.
    try testing.expectEqualStrings("1.8446744073709552e+19", try canonicalText(alloc, "18446744073709551616"));
    try testing.expectEqualStrings("0.1", try canonicalText(alloc, "0.1"));
    try testing.expectEqualStrings("-0.0", try canonicalText(alloc, "-0"));
    try testing.expectEqualStrings("1e+300", try canonicalText(alloc, "1e300"));
    try testing.expectError(ParseError.NumberOutOfRange, parse(alloc, "1e400"));
    try testing.expectEqualStrings("0.0", try canonicalText(alloc, "1e-400"));
}

test "depth limit matches the reference recursion bound" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const alloc = arena_state.allocator();
    // 127 nested arrays are accepted, 128 hit the limit: the same boundary as
    // serde_json's `recursion limit exceeded`.
    const deep = try alloc.alloc(u8, 127 * 2 + 1);
    for (0..127) |index| {
        deep[index] = '[';
        deep[deep.len - 1 - index] = ']';
    }
    deep[127] = '1';
    _ = try parse(alloc, deep);
    const deeper = try alloc.alloc(u8, 200 * 2 + 1);
    for (0..200) |index| {
        deeper[index] = '[';
        deeper[deeper.len - 1 - index] = ']';
    }
    deeper[200] = '1';
    try testing.expectError(ParseError.DepthLimitExceeded, parse(alloc, deeper));
}

test "float rendering is shortest round-trip with zmij presentation" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const alloc = arena_state.allocator();
    const cases = [_]struct { value: f64, text: []const u8 }{
        .{ .value = 0.0, .text = "0.0" },
        .{ .value = 1.0, .text = "1.0" },
        .{ .value = -1.5, .text = "-1.5" },
        .{ .value = 1e15, .text = "1000000000000000.0" },
        .{ .value = 1e16, .text = "1e+16" },
        .{ .value = 1e-6, .text = "1e-6" },
        .{ .value = 1e-7, .text = "1e-7" },
    };
    for (cases) |case| {
        var buf = Buf.init(alloc);
        try appendFloat(&buf, case.value);
        try testing.expectEqualStrings(case.text, buf.items());
    }
}
