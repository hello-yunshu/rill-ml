#!/usr/bin/env bash
# Install the pinned, official Zig toolchain and print the executable path.
#
# The Zig implementation of `rill-pack` is pinned to one exact release
# (`scripts/build-rill-pack.sh` rejects anything else), so CI must fetch that
# release from the official distribution together with its published SHA-256.
# No third-party action, no `latest`, no mirror: the digest below is the value
# listed in https://ziglang.org/download/index.json for 0.17.1.
#
# This script only provides the *native* Zig toolchain used by
# `tools/rill-pack-zig`. It is deliberately independent of any Zig install used
# as a C cross-linker for the Rust toolchain (`cargo-zigbuild`), which keeps its
# own pinned version.
#
# Usage:
#   eval "$(scripts/install-zig.sh --export)"   # sets ZIG=...
#   scripts/install-zig.sh                      # prints the zig path
#
# Environment:
#   ZIG_VERSION   default 0.17.1
#   ZIG_INSTALL_DIR  default ${RUNNER_TOOL_CACHE:-$HOME}/.zig-toolchain

set -Eeuo pipefail

ZIG_VERSION="${ZIG_VERSION:-0.17.1}"
INSTALL_ROOT="${ZIG_INSTALL_DIR:-${RUNNER_TOOL_CACHE:-$HOME}/.zig-toolchain}"
EXPORT_MODE=0
for argument in "$@"; do
  case "$argument" in
    --export) EXPORT_MODE=1 ;;
    -h|--help) sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "install-zig: unknown argument '$argument'" >&2; exit 2 ;;
  esac
done

sha256_for() { # platform-key
  case "$1" in
    x86_64-linux) echo "3581863e3cbcfd0fce0efc682ce7e9e93da96668a977791d356a26d2a7e9b17a" ;;
    aarch64-linux) echo "a1546d5646eb184437918d6635ca6b762a0e889eac09cef720ee7a1ed3fe7795" ;;
    x86_64-macos) echo "9af07b20319fbd0c92ee46ad23e81d6a782b1aaea2cfb8dcbff35f1d2c7ddbb7" ;;
    aarch64-macos) echo "75f1bc7a1e9852f17ec9a0c1895f767c4ec56d46bc8a834920eece1d0359dd8d" ;;
    x86_64-windows) echo "b03f477a1943673e02aca0f570e8030dffd536ce1f45cbc4d3326ec31159562e" ;;
    aarch64-windows) echo "4789895bdb1e312a2ea73b2a7c0a0cc8d2ab62ba6976e834a7c54cf443377c15" ;;
    *) echo "" ;;
  esac
}

case "$(uname -s)" in
  Linux) os=linux ;;
  Darwin) os=macos ;;
  MINGW*|MSYS*|CYGWIN*) os=windows ;;
  *) echo "install-zig: unsupported OS $(uname -s) for the pinned Zig toolchain" >&2; exit 1 ;;
esac
case "$(uname -m)" in
  x86_64|amd64) arch=x86_64 ;;
  arm64|aarch64) arch=aarch64 ;;
  *) echo "install-zig: unsupported architecture $(uname -m)" >&2; exit 1 ;;
esac

platform="${arch}-${os}"
digest="$(sha256_for "$platform")"
if [[ -z "$digest" ]]; then
  echo "install-zig: no pinned digest for $platform" >&2
  exit 1
fi

target_dir="$INSTALL_ROOT/zig-dist-${platform}-${ZIG_VERSION}"
zig="$target_dir/zig"
[[ "$os" == "windows" ]] && zig="$zig.exe"
identity="$target_dir/.rillml-archive-sha256"
if [[ -x "$zig" ]] && [[ -f "$identity" ]] && [[ "$(cat "$identity")" == "$digest" ]] \
  && [[ "$("$zig" version 2>/dev/null)" == "$ZIG_VERSION" ]]; then
  if [[ "$EXPORT_MODE" == "1" ]]; then echo "ZIG=$zig"; else echo "$zig"; fi
  exit 0
fi

extension="tar.xz"
[[ "$os" == "windows" ]] && extension="zip"
url="https://ziglang.org/download/${ZIG_VERSION}/zig-${platform}-${ZIG_VERSION}.${extension}"
archive="$INSTALL_ROOT/zig-${platform}-${ZIG_VERSION}.${extension}"
mkdir -p "$INSTALL_ROOT"
if [[ ! -s "$archive" ]]; then
  echo "install-zig: downloading $url" >&2
  curl -sSL --retry 5 --retry-delay 2 -o "$archive" "$url"
fi
if command -v sha256sum >/dev/null 2>&1; then
  echo "$digest  $archive" | sha256sum -c - >&2
else
  echo "$digest  $archive" | shasum -a 256 -c - >&2
fi
extract_root="$INSTALL_ROOT/extract-${platform}-${ZIG_VERSION}"
rm -rf "$extract_root" "$target_dir"
mkdir -p "$extract_root"
# Windows 10+ ships bsdtar, which extracts both .tar.xz and the official .zip
# without a third-party unzip dependency in Git Bash.
tar -xf "$archive" -C "$extract_root"
mv "$extract_root/zig-${platform}-${ZIG_VERSION}" "$target_dir"
rm -rf "$extract_root"
printf '%s\n' "$digest" > "$identity"
if [[ "$("$zig" version 2>/dev/null)" != "$ZIG_VERSION" ]]; then
  echo "install-zig: $zig does not report version $ZIG_VERSION" >&2
  exit 1
fi
if [[ "$EXPORT_MODE" == "1" ]]; then echo "ZIG=$zig"; else echo "$zig"; fi
