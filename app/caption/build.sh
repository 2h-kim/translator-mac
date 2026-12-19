#!/bin/bash
# Builds LiveCaption.app (ad-hoc signed) into app/build using the Command Line Tools only.
set -euo pipefail
cd "$(dirname "$0")"
OUT="${OUT:-../build/LiveCaption.app}"
rm -rf "$OUT"
mkdir -p "$OUT/Contents/MacOS"
swiftc -swift-version 5 -O -target arm64-apple-macos14.0 -o "$OUT/Contents/MacOS/LiveCaption" main.swift \
  -framework AppKit -framework AVFoundation -framework CoreAudio -framework Carbon
cat > "$OUT/Contents/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleIdentifier</key><string>local.caption.app</string>
  <key>CFBundleName</key><string>LiveCaption</string>
  <key>CFBundleDisplayName</key><string>실시간 자막</string>
  <key>CFBundleExecutable</key><string>LiveCaption</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.3</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>LSUIElement</key><true/>
  <key>NSMicrophoneUsageDescription</key><string>선택한 입력 장치(BlackHole 또는 마이크)의 소리를 이 맥 안에서 받아 적기 위해 필요합니다. 소리는 밖으로 보내지 않습니다.</string>
</dict></plist>
EOF
codesign --force --sign - "$OUT" >/dev/null
echo "built $OUT"
