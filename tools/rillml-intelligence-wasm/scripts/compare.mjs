#!/usr/bin/env node
// Compare probe evidence without re-running or replacing either model.
// All JSON numbers are inspected as IEEE-754 doubles. Digest strings are compared
// exactly and are never rounded or normalized.

import fs from "node:fs";
import crypto from "node:crypto";
import os from "node:os";

const [nativePath, wasmPath, wasmModulePath, outputPath, nativeRepeatPath, wasmRepeatPath] = process.argv.slice(2);
if (!nativePath || !wasmPath || !wasmModulePath || !outputPath) {
  console.error("usage: compare.mjs <native.json> <wasm.json> <probe.wasm> <comparison.json> [native-repeat.json wasm-repeat.json]");
  process.exit(2);
}

const nativeBytes = fs.readFileSync(nativePath);
const wasmBytes = fs.readFileSync(wasmPath);
const native = JSON.parse(nativeBytes.toString("utf8"));
const wasm = JSON.parse(wasmBytes.toString("utf8"));
const moduleBytes = fs.readFileSync(wasmModulePath);
const sha256 = (bytes) => crypto.createHash("sha256").update(bytes).digest("hex");

const viewBuffer = new ArrayBuffer(8);
const view = new DataView(viewBuffer);
function bits(value) {
  view.setFloat64(0, value, false);
  return view.getBigUint64(0, false).toString(16).padStart(16, "0");
}

const rootName = (path) => path.match(/^\$\.([^.[]+)/)?.[1] ?? "root";
const stats = {
  numeric_values: 0,
  bit_identical_numbers: 0,
  bit_different_numbers: 0,
  numeric_values_within_abs_1e_9: 0,
  max_abs_diff: 0,
  max_abs_diff_path: null,
  max_scaled_abs_diff: 0,
  by_root: {},
  by_phase: {},
};
const mismatches = [];
const structuralDifferences = [];
const countFields = [];
const digestComparisons = [];
const absoluteTolerance = 1e-9;

function ensureRoot(root) {
  stats.by_root[root] ??= {
    numeric_values: 0,
    bit_different_numbers: 0,
    max_abs_diff: 0,
  };
  return stats.by_root[root];
}

function recordNumber(path, a, b) {
  const root = rootName(path);
  const rootStats = ensureRoot(root);
  const phase = /(?:\.after\.|forward_after|prediction_after|encoding_after)/.test(path)
    ? "after_update"
    : /(?:\.before\.|forward_before|prediction_before|encoding_before|decision_values|tokens\[)/.test(path)
      ? "before_update_or_input"
      : "input_or_outcome";
  stats.by_phase[phase] ??= { numeric_values: 0, bit_different_numbers: 0, max_abs_diff: 0 };
  stats.numeric_values += 1;
  rootStats.numeric_values += 1;
  stats.by_phase[phase].numeric_values += 1;

  const key = path.split(".").pop()?.replace(/\[\d+\]$/, "") ?? "";
  if (/(?:^|\.)(?:accepted_steps|optimizer_accepted_steps|parameter_count|token_count|selected_event_count|revision|recent_len|observed_len|decision_count|steps_this_epoch|samples)$/.test(path)) {
    countFields.push({ path, native: a, wasm: b, equal: bits(a) === bits(b) });
  }

  if (bits(a) === bits(b)) {
    stats.bit_identical_numbers += 1;
    return;
  }

  stats.bit_different_numbers += 1;
  rootStats.bit_different_numbers += 1;
  stats.by_phase[phase].bit_different_numbers += 1;
  const absDiff = Math.abs(a - b);
  const scaledDiff = absDiff / Math.max(1, Math.abs(a), Math.abs(b));
  if (absDiff <= absoluteTolerance) {
    stats.numeric_values_within_abs_1e_9 += 1;
  }
  if (absDiff > stats.max_abs_diff) {
    stats.max_abs_diff = absDiff;
    stats.max_abs_diff_path = path;
  }
  stats.max_scaled_abs_diff = Math.max(stats.max_scaled_abs_diff, scaledDiff);
  rootStats.max_abs_diff = Math.max(rootStats.max_abs_diff, absDiff);
  stats.by_phase[phase].max_abs_diff = Math.max(stats.by_phase[phase].max_abs_diff, absDiff);
  if (mismatches.length < 60) {
    mismatches.push({
      path,
      native: a,
      wasm: b,
      native_bits: bits(a),
      wasm_bits: bits(b),
      abs_diff: absDiff,
    });
  }
}

function walk(a, b, path) {
  if (typeof a === "number" && typeof b === "number") {
    recordNumber(path, a, b);
    return;
  }
  if (a === null || b === null || typeof a !== "object" || typeof b !== "object") {
    // Digest strings have their own exact comparison section; differing digest
    // values are not schema/structure mismatches.
    const isDigest = typeof a === "string" && typeof b === "string"
      && /digest|sha256/.test(path.split(".").pop() ?? "");
    if (!isDigest && a !== b && !((typeof a === "number") || (typeof b === "number"))) {
      structuralDifferences.push({ path, native: a, wasm: b });
    }
    return;
  }
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) {
      structuralDifferences.push({ path, kind: "array_shape", native_length: a?.length, wasm_length: b?.length });
      return;
    }
    for (let i = 0; i < a.length; i += 1) walk(a[i], b[i], `${path}[${i}]`);
    return;
  }
  const aKeys = Object.keys(a).sort();
  const bKeys = Object.keys(b).sort();
  if (JSON.stringify(aKeys) !== JSON.stringify(bKeys)) {
    structuralDifferences.push({ path, kind: "object_keys", native_keys: aKeys, wasm_keys: bKeys });
  }
  for (const key of aKeys) {
    if (!(key in b)) continue;
    const childPath = `${path}.${key}`;
    if (typeof a[key] === "string" && /digest|sha256/.test(key)) {
      digestComparisons.push({ path: childPath, equal: a[key] === b[key], native: a[key], wasm: b[key] });
    }
    walk(a[key], b[key], childPath);
  }
}

walk(native, wasm, "$");

const sections = ["tiny_mlp_8", "multi_head_mlp", "online_head", "temporal_encoder"];
const updateOutcomes = Object.fromEntries(sections.map((section) => [
  section,
  {
    equal: JSON.stringify(native[section]?.update) === JSON.stringify(wasm[section]?.update),
    native: native[section]?.update,
    wasm: wasm[section]?.update,
  },
]));

const beforeDigests = digestComparisons.filter((entry) =>
  entry.path.includes(".before.") || /_before$/.test(entry.path));
const afterDigests = digestComparisons.filter((entry) =>
  entry.path.includes(".after.") || /_after$/.test(entry.path));
const digestSummary = (entries) => ({
  total: entries.length,
  equal: entries.filter((entry) => entry.equal).length,
  different: entries.filter((entry) => !entry.equal).length,
  all_equal: entries.every((entry) => entry.equal),
});
const onlineEncoderBefore = digestComparisons.find((entry) => entry.path.endsWith("encoder_digest_before_online_update"));
const onlineEncoderAfter = digestComparisons.find((entry) => entry.path.endsWith("encoder_digest_after_online_update"));
const onlineEncoderIsolation = {
  cross_platform_before_equal: onlineEncoderBefore?.equal ?? false,
  cross_platform_after_equal: onlineEncoderAfter?.equal ?? false,
  native_unchanged_by_online_update: native.online_head.encoder_digest_before_online_update === native.online_head.encoder_digest_after_online_update,
  wasm_unchanged_by_online_update: wasm.online_head.encoder_digest_before_online_update === wasm.online_head.encoder_digest_after_online_update,
  before: onlineEncoderBefore,
  after: onlineEncoderAfter,
};

function littleEndianBitsDigest(values) {
  const buffer = Buffer.alloc(values.length * 8);
  values.forEach((value, index) => buffer.writeDoubleLE(value, index * 8));
  return sha256(buffer);
}

const arrayIntegrity = [];
for (const platform of [["native", native], ["wasm", wasm]]) {
  const [name, evidence] = platform;
  for (const section of sections) {
    const state = evidence[section]?.after;
    if (!state) continue;
    for (const [arrayField, digestField] of [
      ["parameters", "parameter_bits_sha256"],
      ["optimizer_accumulators", "optimizer_bits_sha256"],
    ]) {
      const values = state[arrayField];
      const actual = littleEndianBitsDigest(values);
      arrayIntegrity.push({
        platform: name,
        section,
        array: arrayField,
        length: values.length,
        declared_parameter_count: arrayField === "parameters" ? state.parameter_count : null,
        expected: state[digestField],
        recomputed: actual,
        valid: actual === state[digestField]
          && (arrayField !== "parameters" || values.length === state.parameter_count)
          && values.every(Number.isFinite),
      });
    }
  }
}
const arrayIntegrityValid = arrayIntegrity.every((entry) => entry.valid);

const repeat = {};
if (nativeRepeatPath && wasmRepeatPath) {
  const nativeRepeatBytes = fs.readFileSync(nativeRepeatPath);
  const wasmRepeatBytes = fs.readFileSync(wasmRepeatPath);
  repeat.native_repeat_stdout_byte_identical = nativeRepeatBytes.equals(nativeBytes);
  repeat.wasm_repeat_stdout_byte_identical = wasmRepeatBytes.equals(wasmBytes);
  repeat.native_repeat_sha256 = sha256(nativeRepeatBytes);
  repeat.wasm_repeat_sha256 = sha256(wasmRepeatBytes);
}

const exactStdoutBytes = nativeBytes.equals(wasmBytes);
let firstDifferenceByteOffset = null;
if (!exactStdoutBytes) {
  const commonLength = Math.min(nativeBytes.length, wasmBytes.length);
  for (let offset = 0; offset < commonLength; offset += 1) {
    if (nativeBytes[offset] !== wasmBytes[offset]) {
      firstDifferenceByteOffset = offset;
      break;
    }
  }
  if (firstDifferenceByteOffset === null && nativeBytes.length !== wasmBytes.length) {
    firstDifferenceByteOffset = commonLength;
  }
}
const countsEqual = countFields.every((entry) => entry.equal);
const updatesEqual = Object.values(updateOutcomes).every((entry) => entry.equal);
const checksEqual = JSON.stringify(native.checks) === JSON.stringify(wasm.checks);
const inputDigestEqual = native.input_sha256 === wasm.input_sha256;
const numericalParity = structuralDifferences.length === 0
  && updatesEqual
  && countsEqual
  && checksEqual
  && inputDigestEqual
  && arrayIntegrityValid
  && stats.max_abs_diff <= absoluteTolerance;

const comparison = {
  schema: "rillml-intelligence-native-wasm-comparison-v1",
  generated_utc: new Date().toISOString(),
  environment: {
    node: process.version,
    v8: process.versions.v8,
    platform: process.platform,
    arch: process.arch,
    host: os.hostname(),
  },
  evidence_status: exactStdoutBytes
    ? "EXACT_BYTE_PARITY_PASS"
    : numericalParity
      ? "NUMERIC_TOLERANCE_PASS_WITH_BIT_AND_POST_UPDATE_DIGEST_DIFFERENCES"
      : "NUMERIC_OR_STRUCTURAL_PARITY_FAIL",
  exact_stdout_bytes: exactStdoutBytes,
  first_difference_byte_offset_zero_based: firstDifferenceByteOffset,
  exact_json_numbers_bits: stats.bit_different_numbers === 0,
  numeric_tolerance_consistency: numericalParity,
  tolerance: {
    absolute: absoluteTolerance,
    applies_to: "numeric values only; not to digest strings or raw stdout",
    max_observed_abs_diff: stats.max_abs_diff,
  },
  canonical_digest_parity: {
    all_digest_fields_equal: digestComparisons.every((entry) => entry.equal),
    before_update_states: digestSummary(beforeDigests),
    after_update_states: digestSummary(afterDigests),
    all_fields: digestSummary(digestComparisons),
    online_encoder_isolation: onlineEncoderIsolation,
    note: "Digests are compared exactly; no rounded-parameter digest is substituted for the model canonical SHA. The online encoder after-digest belongs to isolation, not OnlineHead parameter state.",
  },
  operation_equivalence: {
    status_equal: native.status === wasm.status,
    checks_equal: checksEqual,
    input_sha256_equal: inputDigestEqual,
    update_outcomes_equal: updatesEqual,
    count_fields_equal: countsEqual,
    structural_difference_count: structuralDifferences.length,
    update_outcomes: updateOutcomes,
    count_fields: countFields,
  },
  numeric_comparison: {
    ...stats,
    numbers_with_abs_diff_within_tolerance: stats.bit_identical_numbers + stats.numeric_values_within_abs_1e_9,
    first_or_sample_mismatches: mismatches,
    mismatch_sample_limit: 60,
    total_mismatch_count: stats.bit_different_numbers,
  },
  digest_comparisons: digestComparisons,
  structural_differences: structuralDifferences.slice(0, 100),
  full_array_integrity: {
    valid: arrayIntegrityValid,
    checked_arrays: arrayIntegrity.length,
    entries: arrayIntegrity,
  },
  repeat_determinism: repeat,
  artifacts: {
    native_stdout: { bytes: nativeBytes.length, sha256: sha256(nativeBytes) },
    wasm_stdout: { bytes: wasmBytes.length, sha256: sha256(wasmBytes) },
    wasm_module: { bytes: moduleBytes.length, sha256: sha256(moduleBytes) },
  },
  interpretation: "Initial parameters/optimizer/canonical state and all operation counters are compared separately from post-update state. Floating-point differences are reported exactly as observed; this probe does not isolate whether contraction or libm lowering caused them.",
};

fs.writeFileSync(outputPath, `${JSON.stringify(comparison, null, 2)}\n`);
console.log(JSON.stringify({
  evidence_status: comparison.evidence_status,
  exact_stdout_bytes: exactStdoutBytes,
  numeric_tolerance_consistency: numericalParity,
  differing_numbers: stats.bit_different_numbers,
  max_abs_diff: stats.max_abs_diff,
  max_abs_diff_path: stats.max_abs_diff_path,
  before_digests: comparison.canonical_digest_parity.before_update_states,
  after_digests: comparison.canonical_digest_parity.after_update_states,
  output: outputPath,
}, null, 2));

if (!numericalParity) process.exit(1);
