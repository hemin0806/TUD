#!/usr/bin/env bash
# Download the VLA-Arena simulator assets (~840 MB) into vla_arena/vla_arena/assets.
#
#   bash scripts/setup_assets.sh
#
# Only the assets directory of the pinned upstream commit is fetched (sparse checkout).
set -euo pipefail

UPSTREAM_REPO="https://github.com/PKU-Alignment/VLA-Arena.git"
UPSTREAM_COMMIT="52abcaea39ce824e7e9352c08018c268c628aea1"
ASSETS_SUBDIR="vla_arena/vla_arena/assets"

TUD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${TUD_ROOT}/${ASSETS_SUBDIR}"

if [ -e "${DEST}" ]; then
    echo "[assets] ${DEST} already exists; remove it first to re-download."
    exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

echo "[assets] fetching ${ASSETS_SUBDIR} from ${UPSTREAM_REPO}@${UPSTREAM_COMMIT:0:7}"
git clone --quiet --filter=blob:none --no-checkout --sparse "${UPSTREAM_REPO}" "${TMP}/vla-arena"
git -C "${TMP}/vla-arena" sparse-checkout set --no-cone "/${ASSETS_SUBDIR}/"
git -C "${TMP}/vla-arena" -c advice.detachedHead=false checkout --quiet "${UPSTREAM_COMMIT}"

mv "${TMP}/vla-arena/${ASSETS_SUBDIR}" "${DEST}"
echo "[assets] done: $(find "${DEST}" -type f | wc -l) files in ${DEST}"
