#!/usr/bin/env bash
# ops/fetch_assets.sh [tag] [pattern...]
# Downloads the large files (episode videos, real-robot data, calibration evidence, raw SimReady USD, results)
# from the GitHub Release and unpacks them in place. Every archive holds paths relative to the repo root.
#   ops/fetch_assets.sh                      # everything from v0.1.0-artifacts
#   ops/fetch_assets.sh v0.1.0-artifacts 'viz-*'
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=${OMARCHYBOT_REPO:-BH3GEI/omarchybot}
TAG=${1:-v0.1.0-artifacts}; shift || true
DL=${DL_DIR:-.assets/$TAG}
mkdir -p "$DL"
if command -v gh >/dev/null; then
  if [ $# -gt 0 ]; then pats=(); for p in "$@"; do pats+=(--pattern "$p"); done
  else pats=(--pattern '*'); fi
  gh release download "$TAG" -R "$REPO" -D "$DL" --skip-existing "${pats[@]}"
else
  # no gh: list assets through the public API and fetch them with curl
  curl -fsSL "https://api.github.com/repos/$REPO/releases/tags/$TAG" \
    | python3 -c 'import json,sys;[print(a["name"],a["browser_download_url"]) for a in json.load(sys.stdin)["assets"]]' \
    | while read -r name url; do
        if [ $# -gt 0 ]; then ok=; for p in "$@"; do case "$name" in $p) ok=1;; esac; done; [ -n "$ok" ] || continue; fi
        [ -s "$DL/$name" ] || curl -fL --retry 3 -o "$DL/$name" "$url"
      done
fi
for f in "$DL"/*; do
  case "$f" in
    *.tar.gz|*.tgz) echo "unpack $f"; tar -xzf "$f" -C . ;;
    *.tar.zst)      echo "unpack $f"; tar --zstd -xf "$f" -C . ;;
    *.tar)          echo "unpack $f"; tar -xf "$f" -C . ;;
    *)              echo "kept   $f" ;;
  esac
done
echo "assets in place (archives kept in $DL)"
