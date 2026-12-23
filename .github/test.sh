#!/bin/bash
# Runs the unit tests on an iPhone Pro simulator. Extra arguments go to xcodebuild.
set -o pipefail
SIM=$(xcrun simctl list devices available -j | python3 -c "
import json, sys
print(next(d['udid'] for r, v in json.load(sys.stdin)['devices'].items() if 'iOS' in r
           for d in v if 'iPhone' in d['name'] and 'Pro' in d['name']))")
[ -n "$GITHUB_ENV" ] && echo "SIM=$SIM" >> "$GITHUB_ENV"
xcodebuild test -project Spotter.xcodeproj -scheme Spotter -destination "id=$SIM" \
  -derivedDataPath build/dd CODE_SIGNING_ALLOWED=NO "$@" 2>&1 |
  grep -E "error|PARITY|Test Case|\*\*|failed"
