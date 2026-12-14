#!/usr/bin/env node
// Load the actual wasm32 module and call its C ABI. No model code or output is
// reimplemented in JavaScript; Node only moves input/output bytes and memory.

import fs from "node:fs";
import process from "node:process";
import { createHash } from "node:crypto";

function fail(message) {
  process.stderr.write(`wasm node runner: ${message}\n`);
  process.exit(1);
}

const [wasmPath, inputPath] = process.argv.slice(2);
if (!wasmPath || !inputPath) {
  fail("usage: run-node.mjs <probe.wasm> <input.json>");
}

const wasmBytes = fs.readFileSync(wasmPath);
const input = fs.readFileSync(inputPath);
const module = new WebAssembly.Module(wasmBytes);
const instance = new WebAssembly.Instance(module, {});
const exportsObject = instance.exports;

for (const name of [
  "memory",
  "probe_alloc",
  "probe_free",
  "probe_run",
  "probe_response_pointer",
  "probe_response_len",
]) {
  if (!(name in exportsObject)) fail(`missing export ${name}`);
}

const pointer = exportsObject.probe_alloc(input.length);
if (input.length !== 0 && pointer === 0) fail("probe_alloc returned null");
const memory = new Uint8Array(exportsObject.memory.buffer);
memory.set(input, pointer);
const status = exportsObject.probe_run(pointer, input.length);
if (status === 0xffffffff) {
  const errorPointer = exportsObject.probe_response_pointer();
  const errorLength = exportsObject.probe_response_len();
  const errorMemory = new Uint8Array(exportsObject.memory.buffer);
  const errorBytes = Buffer.from(errorMemory.slice(errorPointer, errorPointer + errorLength));
  exportsObject.probe_free(pointer, input.length);
  fail(`probe_run error: ${errorBytes.toString("utf8")}`);
}
if (status === 0) fail("probe_run returned zero output length");

// The Rust response is in thread-local storage and remains valid until the next
// call. Copy it before releasing the separate input allocation.
const responsePointer = exportsObject.probe_response_pointer();
const responseLength = exportsObject.probe_response_len();
if (responseLength !== status) {
  fail(`response length ${responseLength} does not match status ${status}`);
}
if (responsePointer === 0) fail("null response pointer");
const responseMemory = new Uint8Array(exportsObject.memory.buffer);
const response = Buffer.from(responseMemory.slice(responsePointer, responsePointer + responseLength));
exportsObject.probe_free(pointer, input.length);

// A real module/engine identity is useful in logs but does not enter the shared
// deterministic evidence bytes.
const info = {
  wasm_sha256: createHash("sha256").update(wasmBytes).digest("hex"),
  wasm_bytes: wasmBytes.length,
  input_sha256: createHash("sha256").update(input).digest("hex"),
  node: process.version,
  v8: process.versions.v8,
  platform: process.platform,
  arch: process.arch,
  exports: Object.keys(exportsObject).sort(),
};
process.stderr.write(`${JSON.stringify(info)}\n`);
process.stdout.write(response);
