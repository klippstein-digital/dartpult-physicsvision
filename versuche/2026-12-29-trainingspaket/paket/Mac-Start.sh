#!/bin/bash
# Dartpult PhysicsVision – Training auf dem Mac. Alles landet nur in diesem Ordner.
set -u
cd "$(dirname "$0")" || exit 1
P="$PWD"; W="$P/werkzeug"; mkdir -p "$W" "$P/arbeit"
V=0.14.0
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64)  N=uv-aarch64-apple-darwin;        H=9f29a3f22aff771cb5695eb5e3f77e359177e6d09ea0278b0aa3928ec6b63fb1 ;;
  Linux-x86_64)  N=uv-x86_64-unknown-linux-gnu;    H=5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9 ;;
  *) echo "Dieses Paket braucht einen Mac mit Apple-Chip."; exit 1 ;;
esac
pruefen() { if command -v shasum >/dev/null; then shasum -a 256 "$1"; else sha256sum "$1"; fi | cut -d' ' -f1; }
export UV_CACHE_DIR="$W/z" UV_PYTHON_INSTALL_DIR="$W/python" UV_NO_CONFIG=1 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
if [ ! -x "$W/uv" ]; then
  echo "Das Installationswerkzeug uv wird geladen …"
  curl -fL --retry 3 -o "$W/uv.tar.gz" "https://github.com/astral-sh/uv/releases/download/$V/$N.tar.gz" || { echo "Laden fehlgeschlagen. Bitte die Internetverbindung prüfen und neu starten."; exit 1; }
  if [ "$(pruefen "$W/uv.tar.gz")" != "$H" ]; then rm -f "$W/uv.tar.gz"; echo "Die Prüfsumme stimmt nicht. Bitte neu starten."; exit 1; fi
  tar -xzf "$W/uv.tar.gz" -C "$W" --strip-components 1 && rm -f "$W/uv.tar.gz"
fi
if [ ! -x "$W/umgebung/bin/python" ]; then
  echo "Python wird eingerichtet …"
  "$W/uv" venv --quiet --managed-python --python 3.12 "$W/umgebung" || { rm -rf "$W/umgebung"; echo "Python ließ sich nicht einrichten. Bitte neu starten."; exit 1; }
fi
"$W/umgebung/bin/python" teile/einrichten.py "$W/uv" || exit 1
exec "$W/umgebung/bin/python" teile/training.py "$@"
