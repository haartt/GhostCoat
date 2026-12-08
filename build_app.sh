#!/bin/zsh
# Build dist/GhostCoat.app (macOS) with PyInstaller.
# Needs: .venv with the app's packages (requirements.txt) plus pyinstaller (.venv/bin/pip install pyinstaller==6.22.3).
# Run: ./build_app.sh
set -euo pipefail
cd "$(dirname "$0")"

# Turn the 1024 px PNG into the .icns that Finder and the Dock use.
iconset=build/GhostCoat.iconset
rm -rf "$iconset" && mkdir -p "$iconset"
for size in 16 32 128 256 512; do
  sips -z $size $size icon/ghostcoat_icon.png --out "$iconset/icon_${size}x${size}.png" >/dev/null
  sips -z $((size * 2)) $((size * 2)) icon/ghostcoat_icon.png --out "$iconset/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$iconset" -o build/GhostCoat.icns

.venv/bin/pyinstaller --noconfirm --clean --windowed \
  --name GhostCoat \
  --icon build/GhostCoat.icns \
  --osx-bundle-identifier io.github.haartt.ghostcoat \
  --add-data icon/ghostcoat_icon.png:icon \
  ghostcoat_qt.py

echo "built dist/GhostCoat.app"
