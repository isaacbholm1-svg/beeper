#!/bin/bash
# Builds the app for real devices and zips it into build/Spotter.ipa (unsigned).
set -eo pipefail
xcodebuild build -project Spotter.xcodeproj -scheme Spotter -configuration Release \
  -destination generic/platform=iOS -derivedDataPath build/dd CODE_SIGNING_ALLOWED=NO 2>&1 |
  grep -E "error|warning: |\*\*"
rm -rf build/ipa && mkdir -p build/ipa/Payload
cp -R build/dd/Build/Products/Release-iphoneos/Spotter.app build/ipa/Payload/
(cd build/ipa && zip -qry ../Spotter.ipa Payload)
ls -la build/Spotter.ipa build/ipa/Payload/Spotter.app
