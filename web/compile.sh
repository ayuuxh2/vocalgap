#!/bin/sh
set -eu
cd "$(dirname "$0")"
object=$(mktemp)
trap 'rm -f "$object"' EXIT
"${ZIG:-zig}" cc --target=wasm32-freestanding -fno-builtin -O3 -nostdlib -ffast-math -c dsp.c -o "$object"
"${ZIG:-zig}" wasm-ld --no-entry --export-dynamic --allow-undefined --strip-all -o core.wasm "$object"
