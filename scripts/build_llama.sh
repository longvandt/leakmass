#!/usr/bin/env bash
# Build llama.cpp (pinned) with the leakmass tool added under tools/leakmass.
#   scripts/build_llama.sh [DEST]      CUDA is turned on when nvcc is found.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$HERE/llama.cpp}"
COMMIT="${LLAMA_COMMIT:-aa16847d7c49c1094d076dc8e1cdd2413b485a98}"   # 2026-12-07, has qwen4exp and --ple
if [ ! -d "$DEST/.git" ]; then
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp "$DEST"
fi
git -C "$DEST" checkout -q "$COMMIT"
mkdir -p "$DEST/tools/leakmass"
cp "$HERE/cpp/leakmass.cpp" "$HERE/cpp/CMakeLists.txt" "$DEST/tools/leakmass/"
grep -q "add_subdirectory(leakmass)" "$DEST/tools/CMakeLists.txt" || echo "add_subdirectory(leakmass)" >> "$DEST/tools/CMakeLists.txt"
CUDA=OFF; command -v nvcc >/dev/null && CUDA=ON
ARCH=""; [ "$CUDA" = ON ] && ARCH="-DCMAKE_CUDA_ARCHITECTURES=native"
cmake -S "$DEST" -B "$DEST/build" -DGGML_CUDA=$CUDA $ARCH -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$DEST/build" -j"$(nproc)" --target leakmass llama-server
ls -la "$DEST/build/bin/leakmass" "$DEST/build/bin/llama-server"
