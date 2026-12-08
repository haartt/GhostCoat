<p align="center">
  <img src="icon/ghostcoat_icon.png" width="128" alt="GhostCoat icon">
</p>

# GhostCoat

A small Python app for customizing the [Ghostty](https://ghostty.org) terminal with a shader. It bakes a gradient background and a faint pixel-art version of your logo (any PNG with transparency) into a Ghostty custom shader. Your terminal text stays readable on top.

The logo can react while you use the terminal: pixels hide and shimmer as you type, random pixels blink off like a broken display, and the logo flickers when the window gains focus. The live preview runs the same shader on the GPU, so it shows what Ghostty will show.

Works on macOS and Linux.

![The GhostCoat app: live preview on the left, settings on the right](screenshots/window.png)

![The result in Ghostty: pixels hide and blink as you type](screenshots/ghostty.gif)

## Run

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python ghostcoat_qt.py
```

Choose a PNG, adjust the sliders, and click **save**. Then add the line shown at the bottom of the window to your Ghostty config, for example:

```
custom-shader = ~/.config/ghostty/shaders/ghostcoat.glsl
```

Reload Ghostty with `cmd+shift+,` (macOS) or `ctrl+shift+,` (Linux).

## Build the macOS app

```
.venv/bin/pip install pyinstaller==6.22.3
./build_app.sh
```

This creates `dist/GhostCoat.app`. Drag it to `/Applications`. The app stores its settings in `~/Library/Application Support/GhostCoat/`.

## Files

- `ghostcoat_qt.py`: the app (Qt).
- `ghostcoat_engine.py`: generates the shader and stores the settings.
- `build_app.sh`: builds `dist/GhostCoat.app`.
- `requirements.txt`: the Python packages the app needs.
- `ghostty_shader_gui.py`: the older Tk version.
