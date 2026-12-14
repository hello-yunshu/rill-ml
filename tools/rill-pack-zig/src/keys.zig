//! Hex and Ed25519 helpers for `rill-pack`.
//!
//! `rill-pack` takes the signing seed as 32 hex-encoded bytes
//! (`RILL_SIGNING_KEY_HEX`) and the public key as hex on the command line, so
//! only hex decoding plus RFC 8032 signing/verification are needed here.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Ed25519 = std.crypto.sign.Ed25519;

pub const KeyError = error{
    InvalidHex,
    InvalidLength,
};

pub fn hexEncode(alloc: Allocator, bytes: []const u8) ![]u8 {
    const out = try alloc.alloc(u8, bytes.len * 2);
    const digits = "0123456789abcdef";
    for (bytes, 0..) |byte, index| {
        out[index * 2] = digits[byte >> 4];
        out[index * 2 + 1] = digits[byte & 0x0F];
    }
    return out;
}

pub fn decodeFixed32(text: []const u8) KeyError![32]u8 {
    var out: [32]u8 = undefined;
    if (text.len != 64) return KeyError.InvalidLength;
    for (0..32) |index| {
        const high = std.fmt.charToDigit(text[index * 2], 16) catch return KeyError.InvalidHex;
        const low = std.fmt.charToDigit(text[index * 2 + 1], 16) catch return KeyError.InvalidHex;
        out[index] = high * 16 + low;
    }
    return out;
}

pub const SigningContext = struct {
    key_pair: Ed25519.KeyPair,

    pub fn fromSeed(seed: [32]u8) !SigningContext {
        const key_pair = try Ed25519.KeyPair.generateDeterministic(seed);
        return .{ .key_pair = key_pair };
    }

    pub fn publicKeyBytes(self: SigningContext) [32]u8 {
        return self.key_pair.public_key.toBytes();
    }

    pub fn sign(self: SigningContext, message: []const u8) ![64]u8 {
        const signature = try self.key_pair.sign(message, null);
        return signature.toBytes();
    }
};

pub fn verify(public_key_bytes: [32]u8, message: []const u8, signature_bytes: [64]u8) bool {
    const public_key = Ed25519.PublicKey.fromBytes(public_key_bytes) catch return false;
    const signature = Ed25519.Signature.fromBytes(signature_bytes);
    signature.verify(message, public_key) catch return false;
    return true;
}
