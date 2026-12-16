#!/usr/bin/env bash
# RillML final-published-artifact QEMU re-verification — Actions-first, no Docker.
#
# Downloads the ACTUAL GitHub Release runtime asset for a Supported Linux target
# and re-verifies that exact binary (size/SHA-256 against the signed index,
# signed model, signed handler, WASM handler invoke, IPC) by executing it under
# DIRECT user-mode QEMU on the native Actions host — no target-arch container,
# no dependency on whether upstream rust:* images publish a manifest for the
# platform. This replaces the old Docker-manifest-conditional skip for
# RISC-V64 / LoongArch64 — re-verified here instead, under direct user-mode QEMU.
#
# The runtime being re-verified is always the published release asset downloaded
# from the GitHub Release; rill-pack is built from source only because it is the
# independent pack verifier (never a substitute for the published runtime).
#
# Principle: native runner > direct QEMU > VM > Docker.
#
# Usage:
#   ./scripts/post-release-qemu-verify.sh <triple> [host_smoke args...]
#
#   triple            riscv64gc-unknown-linux-gnu | loongarch64-unknown-linux-gnu
#                    | riscv64gc-unknown-linux-musl | armv7-unknown-linux-musleabihf
#                    | i686-unknown-linux-musl
#   host_smoke args   passed through to smoke-test/host_smoke.py
#                     (--index-url --expected-version --expected-channel
#                      --runtime-id --rill-pack-bin --log ...)
#
# The script auto-injects --target-os linux, --target-arch, and --exec-prefix
# so host_smoke.py selects the foreign asset and executes it under QEMU.

set -euo pipefail

cd "$(dirname "$0")/.."

TARGET="${1:?usage: post-release-qemu-verify.sh <triple> [host_smoke args...]}"
shift

case "$TARGET" in
  riscv64gc-unknown-linux-gnu)
    TARGET_ARCH="riscv64"
    INDEX_ARCH="riscv64"
    echo "==> Installing qemu-user"
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends qemu-user python3
    # The published riscv64 gnu asset is built for the RV64GC / RVA20 baseline
    # (its .riscv.attributes say rv64imafdc_zicsr_zifencei_zmmul), and we execute
    # it with `-cpu rv64`, which models exactly that baseline. The runner's own
    # libc6-riscv64-cross follows the current Ubuntu release: on ubuntu-latest
    # (26.04) that is glibc 2.43, built for RVA23 (V + Zcb + Zba/Zbb/Zbs/Zicond).
    # Loading that ld.so under `-cpu rv64` traps with SIGILL BEFORE the first
    # syscall, so the runtime looks like it "closed stdout with empty stderr"
    # and the smoke fails at handshake. Pin a cross libc with the same RVA20
    # baseline as the asset (Debian bookworm, glibc 2.36) instead of depending
    # on whichever glibc the runner image happens to ship.
    SYSROOT_CACHE="$HOME/.rillml-riscv64-sysroot"
    LIBC_DEB="libc6-riscv64-cross_2.36-8cross1_all.deb"
    LIBC_URL="https://deb.debian.org/debian/pool/main/c/cross-toolchain-base-ports/${LIBC_DEB}"
    LIBC_SHA256="93f10d4bb0f279812121194e7dbdb61b14a70065d9cd6f25de4b08899a878195"
    SYSROOT="${SYSROOT_CACHE}/usr/riscv64-linux-gnu"
    if [[ ! -f "${SYSROOT}/lib/ld-linux-riscv64-lp64d.so.1" ]]; then
      echo "==> Downloading pinned RVA20 riscv64 sysroot (Debian bookworm glibc 2.36)"
      mkdir -p "$SYSROOT_CACHE"
      ARCHIVE="$SYSROOT_CACHE/${LIBC_DEB}"
      if [[ ! -f "$ARCHIVE" ]]; then
        curl -fL --retry 5 --retry-delay 2 -o "$ARCHIVE" "$LIBC_URL"
      fi
      echo "${LIBC_SHA256}  ${ARCHIVE}" | sha256sum -c -
      dpkg-deb -x "$ARCHIVE" "$SYSROOT_CACHE"
      rm -f "$ARCHIVE"
    fi
    ;;
  riscv64gc-unknown-linux-musl)
    TARGET_ARCH="riscv64"
    INDEX_ARCH="riscv64"
    SYSROOT=""
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends qemu-user python3
    ;;
  armv7-unknown-linux-musleabihf)
    TARGET_ARCH="arm"
    INDEX_ARCH="armv7"
    SYSROOT=""
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends qemu-user python3
    ;;
  i686-unknown-linux-musl)
    TARGET_ARCH="i386"
    INDEX_ARCH="i686"
    SYSROOT=""
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends qemu-user python3
    ;;
  loongarch64-unknown-linux-gnu)
    TARGET_ARCH="loongarch64"
    INDEX_ARCH="loongarch64"
    echo "==> Installing qemu-user + python3"
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends qemu-user python3
    command -v qemu-loongarch64 >/dev/null || { echo "qemu-loongarch64 not available" >&2; exit 1; }
    # Pinned LoongArch cross-tools sysroot (same source of truth as
    # scripts/loongarch-cross-gate.sh) so the released binary's glibc matches.
    RELEASE="20260812"
    ASSET="x86_64-cross-tools-loongarch64-unknown-linux-gnu-latest.tar.xz"
    TOOLCHAIN_URL="https://github.com/loong64/cross-tools/releases/download/${RELEASE}/${ASSET}"
    TOOLCHAIN_SHA256="adf5a3235465f936eff045a4098c7acb445370b53413fcecb41938755b093f5c"
    CACHE_DIR="$HOME/.rillml-loongarch-toolchain"
    mkdir -p "$CACHE_DIR"
    ARCHIVE="$CACHE_DIR/${ASSET}"
    if [[ ! -x "$(find "$CACHE_DIR" -type f -name 'loongarch64-unknown-linux-gnu-gcc' | head -n1)" ]]; then
      if [[ ! -f "$ARCHIVE" ]]; then
        echo "==> Downloading pinned LoongArch toolchain (release ${RELEASE})"
        curl -fL --retry 5 --retry-delay 2 -o "$ARCHIVE" "$TOOLCHAIN_URL"
      fi
      echo "==> Verifying sha256"
      echo "${TOOLCHAIN_SHA256}  ${ARCHIVE}" | sha256sum -c -
      echo "==> Extracting toolchain"
      tar -xf "$ARCHIVE" -C "$CACHE_DIR"
      rm -f "$ARCHIVE"
    fi
    CC="$(find "$CACHE_DIR" -type f -name 'loongarch64-unknown-linux-gnu-gcc' | head -n1)"
    if [[ -z "$CC" ]]; then
      echo "Could not locate loongarch64-unknown-linux-gnu-gcc under ${CACHE_DIR}" >&2
      exit 1
    fi
    SYSROOT="$("$CC" -print-sysroot)"
    if [[ -z "$SYSROOT" || ! -d "$SYSROOT" ]]; then
      echo "loongarch cross gcc did not report a usable sysroot (got '${SYSROOT}')" >&2
      exit 1
    fi
    ;;
  *)
    echo "post-release-qemu-verify.sh: unsupported triple '$TARGET'" >&2
    exit 1
    ;;
esac

echo "==> ${TARGET} sysroot: ${SYSROOT}"

# Prefer the dynamically-linked qemu user binary, fall back to the static one.
if command -v "qemu-${TARGET_ARCH}" >/dev/null 2>&1; then
  QEMU="qemu-${TARGET_ARCH}"
elif command -v "qemu-${TARGET_ARCH}-static" >/dev/null 2>&1; then
  QEMU="qemu-${TARGET_ARCH}-static"
else
  echo "qemu-${TARGET_ARCH}(-static) not found on PATH" >&2
  exit 1
fi

# Assemble the QEMU user-mode invocation: sysroot plus per-target flags.
#   riscv64: -cpu rv64 (matches scripts/qemu-cross-gate.sh)
#   loongarch64: -E LD_LIBRARY_PATH=... so libgcc_s/libstdc++ are found
#                (matches scripts/loongarch-cross-gate.sh)
PREFIX_ARGS=("$QEMU")
if [[ -n "$SYSROOT" ]]; then
  PREFIX_ARGS+=("-L" "$SYSROOT")
fi
case "$TARGET" in
  riscv64gc-unknown-linux-gnu|riscv64gc-unknown-linux-musl) PREFIX_ARGS+=("-cpu" "rv64") ;;
  loongarch64-unknown-linux-gnu) PREFIX_ARGS+=("-E" "LD_LIBRARY_PATH=${SYSROOT}/lib:${SYSROOT}/lib64") ;;
esac
EXEC_PREFIX="$(printf '%s ' "${PREFIX_ARGS[@]}")"
EXEC_PREFIX="${EXEC_PREFIX% }"

echo "==> Re-verifying published ${TARGET} release asset under direct QEMU"
echo "    exec-prefix: ${EXEC_PREFIX}"

python3 smoke-test/host_smoke.py \
  --target-os linux \
  --target-arch "$INDEX_ARCH" \
  --exec-prefix "$EXEC_PREFIX" \
  "$@"
