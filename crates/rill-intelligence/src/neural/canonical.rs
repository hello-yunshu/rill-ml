use serde::Serialize;

/// Canonical JSON: recursively sorted object keys and no whitespace.
///
/// Model/history digest entry points validate all f64 state before calling.
/// The workspace enables serde_json `float_roundtrip`, so persisted shortest
/// decimal representations restore the exact same f64 bits across restart.
pub fn canonical_json<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>, String> {
    let value = serde_json::to_value(value).map_err(|e| format!("canonical encode: {e}"))?;
    let value = sort_value(value);
    serde_json::to_vec(&value).map_err(|e| format!("canonical encode: {e}"))
}

pub fn canonical_json_string<T: Serialize + ?Sized>(value: &T) -> Result<String, String> {
    String::from_utf8(canonical_json(value)?).map_err(|e| format!("canonical utf8: {e}"))
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    crate::tensor::sha256_hex(bytes)
}

fn sort_value(value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => {
            let mut entries: Vec<_> = map.into_iter().collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            let mut sorted = serde_json::Map::with_capacity(entries.len());
            for (key, value) in entries {
                sorted.insert(key, sort_value(value));
            }
            serde_json::Value::Object(sorted)
        }
        serde_json::Value::Array(values) => {
            serde_json::Value::Array(values.into_iter().map(sort_value).collect())
        }
        scalar => scalar,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn canonical_sorts_nested_keys() {
        let bytes = canonical_json(&json!({"b": 1, "a": {"d": 2, "c": 3}})).unwrap();
        assert_eq!(
            String::from_utf8(bytes).unwrap(),
            r#"{"a":{"c":3,"d":2},"b":1}"#
        );
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn canonical_is_repeatable() {
        let value = json!({"weights": [1.0, -0.0, 0.2], "ok": true});
        assert_eq!(
            canonical_json(&value).unwrap(),
            canonical_json(&value).unwrap()
        );
        assert_eq!(sha256_hex(&canonical_json(&value).unwrap()).len(), 64);
    }
}
