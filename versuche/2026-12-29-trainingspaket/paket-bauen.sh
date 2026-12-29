#!/bin/bash
# Baut dartpult-training.zip. Braucht zig (python -m ziglang) für die Windows-Fassung des Bildrechners.
set -euo pipefail
cd "$(dirname "$0")"
ZIG="${ZIG:-python3 -m ziglang}"; ZIEL="${1:-$PWD/dartpult-training.zip}"; T="$(mktemp -d)"
cp -r paket/. "$T/"; find "$T" -name __pycache__ -prune -exec rm -r {} +
$ZIG cc -target x86_64-windows-gnu -mcpu=x86_64_v3 -O3 -ffast-math -shared paket/teile/render2.c -o "$T/teile/renderer.dll"
find "$T/teile" \( -name '*.lib' -o -name '*.pdb' \) -delete
python3 - "$T" "$ZIEL" <<'P'
import os, sys, zipfile
q, z = sys.argv[1:]
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as a:
    for w, _, f in sorted(os.walk(q)):
        for n in sorted(f):
            p = os.path.join(w, n); a.write(p, os.path.relpath(p, q))
print(z, os.path.getsize(z) // 1024, "KB")
P
