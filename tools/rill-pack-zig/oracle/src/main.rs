//! Byte-level oracle for the Zig `rill-pack` implementation.
//!
//! This binary is the Rust side of the byte contracts the Zig implementation
//! must match. It deliberately re-implements the *same* calls the production
//! tools make (`serde_json::to_vec` on a recursively key-sorted `Value`,
//! `serde_json::to_vec_pretty` on structs) instead of linking the production
//! crates, so the parity suite (`scripts/rill-pack-parity.sh`) can run without
//! building the Runtime.
//!
//! Modes:
//!   canon            stdin = JSON doc      stdout = canonical JSON bytes (hex per line)
//!   pretty           stdin = JSON doc      stdout = serde_json::to_vec_pretty bytes (hex)
//!   floats           stdin = u64 hex bits  stdout = serde_json number rendering, one per line
//!   semver           stdin = "LEFT<TAB>RIGHT" lines  stdout = lt/eq/gt/invalid
//!   sha256           stdin = raw bytes     stdout = hex digest

use std::collections::BTreeMap;
use std::io::{self, Read, Write};

use serde_json::Value;
use sha2::{Digest, Sha256};

fn canonical(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let sorted: BTreeMap<String, Value> = map
                .into_iter()
                .map(|(key, value)| (key, canonical(value)))
                .collect();
            Value::Object(sorted.into_iter().collect())
        }
        Value::Array(items) => Value::Array(items.into_iter().map(canonical).collect()),
        other => other,
    }
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_default();
    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input).expect("stdin");
    let stdout = io::stdout();
    let mut out = stdout.lock();

    match mode.as_str() {
        "canon" => {
            let value: Value = serde_json::from_slice(&input).expect("parse json");
            let bytes = serde_json::to_vec(&canonical(value)).expect("serialize");
            writeln!(out, "{}", hex::encode(&bytes)).expect("write");
        }
        "pretty" => {
            let value: Value = serde_json::from_slice(&input).expect("parse json");
            let bytes = serde_json::to_vec_pretty(&value).expect("serialize");
            writeln!(out, "{}", hex::encode(&bytes)).expect("write");
            writeln!(out, "{}", String::from_utf8_lossy(&bytes)).expect("write");
        }
        "floats" => {
            let text = String::from_utf8(input).expect("utf8");
            for line in text.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let bits = u64::from_str_radix(line, 16).expect("hex bits");
                let value = f64::from_bits(bits);
                if !value.is_finite() {
                    writeln!(out, "nonfinite").expect("write");
                    continue;
                }
                // Exactly what serde_json's serializer does for Value::Number(f64).
                let number = serde_json::Number::from_f64(value).expect("finite");
                let rendered = serde_json::to_vec(&Value::Number(number)).expect("serialize");
                writeln!(out, "{}", String::from_utf8(rendered).expect("utf8")).expect("write");
            }
        }
        "semver" => {
            let text = String::from_utf8(input).expect("utf8");
            for line in text.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let mut parts = line.split(['\t', ' ']).filter(|part| !part.is_empty());
                let left = parts.next().unwrap_or_default();
                let right = parts.next().unwrap_or_default();
                let parsed = (
                    semver::Version::parse(left),
                    semver::Version::parse(right),
                );
                match parsed {
                    (Ok(a), Ok(b)) => {
                        let token = if a < b {
                            "lt"
                        } else if b < a {
                            "gt"
                        } else {
                            "eq"
                        };
                        writeln!(out, "{token}").expect("write");
                    }
                    _ => {
                        writeln!(out, "invalid").expect("write");
                    }
                }
            }
        }
        "sha256" => {
            writeln!(out, "{}", hex::encode(Sha256::digest(&input))).expect("write");
        }
        other => {
            eprintln!("unknown mode: {other}");
            std::process::exit(2);
        }
    }
}
