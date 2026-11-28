#!/usr/bin/env bash
# Download NSL-KDD (original format) and verify checksums.
set -euo pipefail
cd "$(dirname "$0")/../data"
BASE="https://raw.githubusercontent.com/defcom17/NSL_KDD/master"
for f in KDDTrain+.txt KDDTest+.txt KDDTest-21.txt; do
  if [ ! -f "$f" ]; then
    echo "Downloading $f"
    curl -fsSL -o "$f" "$BASE/${f//+/%2B}"
  fi
done
md5sum -c checksums.md5
