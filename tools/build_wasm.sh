#!/usr/bin/env bash
# Usage: bash tools/build_wasm.sh path/to/your/engine.cpp [other sources/options]
set -euo pipefail
if (( $# == 0 )); then
  echo 'Usage: bash tools/build_wasm.sh path/to/your/engine.cpp [other sources/options]' >&2
  echo 'Your source must implement figgie::decide from cpp/interface.hpp.' >&2
  exit 1
fi
command -v em++ >/dev/null || { echo 'Activate the Emscripten SDK first (em++ is required).' >&2; exit 1; }
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$repo_root/dist"
em++ "$repo_root/cpp/wasm_bridge.cpp" "$@" -I "$repo_root/cpp" \
  -std=c++17 -O2 --bind -fexceptions -sDISABLE_EXCEPTION_CATCHING=0 \
  -sMODULARIZE=1 -sEXPORT_NAME=createFiggieEngine -sSINGLE_FILE=1 \
  -o "$repo_root/dist/engine.js"
echo "Built $repo_root/dist/engine.js"
