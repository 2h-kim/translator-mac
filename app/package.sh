#!/bin/bash
# Makes LiveCaption-install.zip (sources, install scripts, 2-minute test clip) to copy to another Mac.
set -euo pipefail
cd "$(dirname "$0")"
OUT=build/LiveCaption-install.zip
rm -f "$OUT"; mkdir -p build
# app built in advance, for Macs without the Xcode Command Line Tools (runs on macOS 14 or later, Apple Silicon)
rm -rf prebuilt && mkdir prebuilt && OUT="$PWD/prebuilt/LiveCaption.app" bash caption/build.sh >/dev/null
zip -qry "$OUT" INSTALL.md caption/main.swift caption/build.sh engine/engine.py engine/minutes.py engine/suggest.py install prebuilt \
  -x '*/__pycache__/*' '*.DS_Store'
echo "made $OUT ($(du -h "$OUT" | cut -f1))"
