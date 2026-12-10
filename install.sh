#!/bin/sh
# Wisp CLI installer for Linux (x86_64) and macOS (aarch64)
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/centillex-labs/wisp/main/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/centillex-labs/wisp/main/install.sh | sh -s -- --version v0.1.0
#
# Environment variables:
#   WISP_VERSION      Pin a specific release tag (default: latest)
#   WISP_INSTALL_DIR  Override install directory (default: $HOME/.local/bin)

set -eu

REPO="centillex-labs/wisp"
VERSION="${WISP_VERSION:-}"
INSTALL_DIR="${WISP_INSTALL_DIR:-${XDG_BIN_HOME:-$HOME/.local/bin}}"

say() {
    printf '%s\n' "$*"
}

err() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

need_cmd() {
    command -v "$1" >/dev/null 2>&1 || err "required command '$1' not found"
}

usage() {
    cat <<EOF
Install wisp and wispc into a user-local bin directory.

Options:
  -v, --version <tag>   Install a specific release tag (e.g. v0.1.0)
  -d, --dir <path>      Install directory (default: \$HOME/.local/bin)
  -h, --help            Show this help message
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        -v|--version)
            [ $# -ge 2 ] || err "--version requires an argument"
            VERSION="$2"
            shift 2
            ;;
        -d|--dir)
            [ $# -ge 2 ] || err "--dir requires an argument"
            INSTALL_DIR="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            err "unknown option: $1 (use --help)"
            ;;
    esac
done

need_cmd curl
need_cmd tar
need_cmd uname
need_cmd mktemp

detect_target() {
    _os="$(uname -s)"
    _arch="$(uname -m)"
    case "${_os}:${_arch}" in
        Linux:x86_64|Linux:amd64)
            printf '%s\n' "x86_64-unknown-linux-musl"
            ;;
        Darwin:arm64|Darwin:aarch64)
            printf '%s\n' "aarch64-apple-darwin"
            ;;
        *)
            err "unsupported platform ${_os}/${_arch}. Supported prebuilt targets: Linux x86_64, macOS arm64, Windows x64 (use install.ps1)."
            ;;
    esac
}

resolve_latest_version() {
    _url="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/${REPO}/releases/latest")"
    _tag="${_url##*/}"
    [ -n "$_tag" ] && [ "$_tag" != "latest" ] || err "failed to resolve latest release tag from ${_url}"
    printf '%s\n' "$_tag"
}

verify_sha256() {
    _file="$1"
    _expected="$2"
    if command -v sha256sum >/dev/null 2>&1; then
        _actual="$(sha256sum "$_file" | awk '{print $1}')"
    elif command -v shasum >/dev/null 2>&1; then
        _actual="$(shasum -a 256 "$_file" | awk '{print $1}')"
    else
        say "warning: neither sha256sum nor shasum found; skipping checksum verification"
        return 0
    fi
    if [ "$_actual" != "$_expected" ]; then
        err "SHA-256 mismatch for ${_file}! expected=${_expected} actual=${_actual}"
    fi
}

TARGET="$(detect_target)"
if [ -z "$VERSION" ]; then
    VERSION="$(resolve_latest_version)"
fi

ARCHIVE="wisp-${VERSION}-${TARGET}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"

TMPDIR="$(mktemp -d)"
cleanup() {
    rm -rf "$TMPDIR"
}
trap cleanup EXIT INT TERM

say "Installing Wisp ${VERSION} (${TARGET}) -> ${INSTALL_DIR}"

curl -fsSL "${BASE_URL}/${ARCHIVE}" -o "${TMPDIR}/${ARCHIVE}" \
    || err "failed to download ${BASE_URL}/${ARCHIVE}"
curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMPDIR}/SHA256SUMS.txt" \
    || err "failed to download ${BASE_URL}/SHA256SUMS.txt"

EXPECTED_SHA="$(awk -v f="$ARCHIVE" '$2 == f || $2 == "*"f {print $1}' "${TMPDIR}/SHA256SUMS.txt")"
[ -n "$EXPECTED_SHA" ] || err "checksum for ${ARCHIVE} not found in SHA256SUMS.txt"
verify_sha256 "${TMPDIR}/${ARCHIVE}" "$EXPECTED_SHA"
say "Checksum verified (SHA-256: ${EXPECTED_SHA})"

tar -xzf "${TMPDIR}/${ARCHIVE}" -C "${TMPDIR}"
PKG_DIR="${TMPDIR}/wisp-${VERSION}-${TARGET}"

mkdir -p "$INSTALL_DIR"
# Atomic replace via temp files in the destination directory
for bin in wisp wispc; do
    [ -f "${PKG_DIR}/${bin}" ] || err "missing ${bin} in archive"
    cp "${PKG_DIR}/${bin}" "${INSTALL_DIR}/.${bin}.tmp.$$"
    chmod 755 "${INSTALL_DIR}/.${bin}.tmp.$$"
    mv -f "${INSTALL_DIR}/.${bin}.tmp.$$" "${INSTALL_DIR}/${bin}"
done

say "Installed:"
say "  ${INSTALL_DIR}/wisp"
say "  ${INSTALL_DIR}/wispc"

case ":${PATH}:" in
    *":${INSTALL_DIR}:"*)
        ;;
    *)
        say ""
        say "Note: ${INSTALL_DIR} is not currently in your PATH."
        say "Add it to your shell profile (~/.bashrc or ~/.zshrc):"
        say "  export PATH=\"${INSTALL_DIR}:\$PATH\""
        ;;
esac
