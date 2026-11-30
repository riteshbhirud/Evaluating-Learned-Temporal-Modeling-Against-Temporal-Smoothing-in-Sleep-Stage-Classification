#!/bin/bash
# Download the Sleep-EDF Expanded sleep-cassette subset (153 nights) from the
# official PhysioNet open-data mirror and verify SHA-256 checksums.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=data/sleep-edf; BASE=https://physionet-open.s3.amazonaws.com/sleep-edfx/1.0.0
mkdir -p "$OUT"; cd "$OUT"
curl -sSf "$BASE/SHA256SUMS.txt" | grep ' sleep-cassette/.*\.edf$' > SHA256SUMS
curl -sSf -O "$BASE/SC-subjects.xls"
mkdir -p sleep-cassette
awk '{print $2}' SHA256SUMS | xargs -P 6 -I{} sh -c \
  'curl -sSf --retry 5 -C - -o "{}" "'"$BASE"'/{}"'
sha256sum -c SHA256SUMS --quiet && echo "ALL CHECKSUMS OK: $(ls sleep-cassette | wc -l) files"
