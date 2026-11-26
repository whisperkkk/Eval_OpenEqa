#!/usr/bin/env bash
# Download OpenEQA episode histories (RGB frames) from a Hugging Face mirror.
#
# The official instructions point at Dropbox (HM3D) and at gated ScanNet
# downloads. `AIGeeksGroup/OpenEQA` on the Hub carries the same episodes as
# one extracted tarball per episode, which is much easier to script. Pass
# HF_DATASET=... to use a different mirror.
#
# Layout produced (matches open-eqa/data/frames):
#   $OUT/hm3d-v0/000-hm3d-BFRyYbPCCPE/*-rgb.png
#   $OUT/scannet-v0/002-scannet-scene0709_00/*-rgb.png
#
# Re-runnable: finished episodes are marked with .done and skipped, so an
# interrupted download is resumed by running the script again.
#
# Usage:
#   scripts/download_frames.sh [OUT_DIR]
# Env:
#   HF_DATASET   Hub dataset id            (default AIGeeksGroup/OpenEQA)
#   SPLITS       space separated splits    (default "hm3d-v0 scannet-v0")
#   PARALLEL     concurrent episodes       (default 4)
#   http_proxy/https_proxy                   honoured if set
set -euo pipefail

OUT=${1:-data/frames}
HF_DATASET=${HF_DATASET:-AIGeeksGroup/OpenEQA}
SPLITS=${SPLITS:-"hm3d-v0 scannet-v0"}
PARALLEL=${PARALLEL:-4}
BASE="https://huggingface.co/datasets/${HF_DATASET}/resolve/main"

command -v curl >/dev/null || { echo "curl is required" >&2; exit 1; }
command -v tar >/dev/null || { echo "tar is required" >&2; exit 1; }
mkdir -p "$OUT"

list_episodes() {  # split -> "path" per line
  curl -sfL -m 120 "https://huggingface.co/api/datasets/${HF_DATASET}/tree/main/$1" |
    python3 -c 'import json,sys; [print(entry["path"]) for entry in json.load(sys.stdin)]'
}

fetch_episode() {  # path (e.g. hm3d-v0/000-hm3d-XXXX.tar)
  local path=$1 split episode dest tmp
  split=$(dirname "$path")
  episode=$(basename "$path" .tar)
  dest="$OUT/$split/$episode"
  [ -f "$dest/.done" ] && return 0

  mkdir -p "$OUT/$split"
  # Extract into a scratch directory and rename at the end: a killed download
  # must never leave a half-populated episode that looks complete.
  tmp="$OUT/$split/.incoming-$episode.$$"
  rm -rf "$tmp"
  mkdir -p "$tmp"
  for attempt in 1 2 3 4 5; do
    if curl -sfL --retry 5 "$BASE/$path" | tar -xf - -C "$tmp" && [ -d "$tmp/$episode" ]; then
      rm -rf "$dest"
      mv "$tmp/$episode" "$dest"
      touch "$dest/.done"
      rmdir "$tmp" 2>/dev/null || true
      echo "ok   $path"
      return 0
    fi
    rm -rf "$tmp" && mkdir -p "$tmp"
    echo "retry $path ($attempt)" >&2
    sleep 10
  done
  rm -rf "$tmp"
  echo "FAILED $path" >&2
  return 1
}

export -f fetch_episode
export OUT BASE

status=0
for split in $SPLITS; do
  echo "== $split"
  list_episodes "$split" | xargs -r -P "$PARALLEL" -n 1 bash -c 'fetch_episode "$0"' || status=1
done

echo "done; frames in $OUT"
exit $status
