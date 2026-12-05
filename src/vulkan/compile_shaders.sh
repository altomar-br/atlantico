#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$DIR/spv"
for src in "$DIR"/shaders/*.comp; do
    name="$(basename "$src" .comp)"
    out="$DIR/spv/$name.spv"
    glslc --target-env=vulkan1.1 -O "$src" -o "$out"
    if command -v spirv-val >/dev/null 2>&1; then
        spirv-val --target-env vulkan1.1 "$out"
    fi
    printf "  ok: %-24s (%6d bytes)\n" "$name.spv" "$(wc -c < "$out")"
done
