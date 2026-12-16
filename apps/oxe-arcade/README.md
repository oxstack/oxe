# OXE Arcade

A native GPUI client for [oxe serve](../../docs/SERVE.md) on Apple Silicon and Linux. Build from this directory. The nested workspace owns its lockfile and target directory. The engine workspace excludes it.

```sh
cargo run --locked --release -p oxe-app
cargo test --locked --workspace
cargo clippy --locked --workspace --all-targets -- -D warnings
```

On macOS use Xcode with the Metal compiler. If `xcrun metal --version` fails, run `xcodebuild -downloadComponent MetalToolchain`. Linux uses GPUI's Wayland and X11 backends and needs `aplay` for speech. On macOS speech uses `afplay`.

## Connect and use

Start `oxe serve` separately. Home reads the model catalog on startup, on return to the window and on Refresh. Settings stores the API origin, theme, terminal and preferred update channel in `$XDG_CONFIG_HOME/oxe/arcade.json` or `~/.config/oxe/arcade.json`. The default origin is `http://127.0.0.1:8090`. Use a trusted listener. The app does not store or send bearer credentials. The channel controls the copyable CLI update check. There is no background updater, status polling or idle animation.

- **Home** opens a new terminal or copies a process-scoped command. Install Claude Code or Codex separately. The resident model can differ from your selection until the next request. The display uses the reported platform when the inference backend is unavailable. Memory shows available GiB against a labeled scale when the server omits physical capacity.
- **Models** runs the bundled `oxe` or finds it on PATH. Inspect uses `oxe pull --dry-run`. Pull writes local model files and registers them on this machine. Progress is per file when the CLI reports a total. Restart the listener to read the updated catalog. Register [image models](../../docs/IMAGES.md) separately.
- **Playground** streams chat with the base model and displays server timings when reported. Use standard model IDs and the standard mode suffixes. Custom fast and turbo aliases cannot be distinguished from strict base IDs in the current catalog. Talk requires a speech model. Create accepts an optional local edit path and uploads that image to the selected endpoint when you press Develop. Only configured image modes are usable. Export saves the returned PNG.
- **Fleet** reads `/_cluster/status` when pointed at a [cluster master](../../docs/CLUSTER.md). A standalone listener shows one local node. Transport and shared KV indicators require explicit server telemetry. Pair Node displays a QR for a reported or pasted public mesh address. Complete enrollment with `oxe cluster join` and separate credentials on the worker.

## Embed

After initializing GPUI Component, create `cx.new(|cx| oxe_gpui::OxeArcadeView::new(window, cx))` and mount it under the host's existing `gpui_component::Root`. The standalone launcher supplies `gpui_kit_assets::Assets` and a steady caret. The library leaves host globals alone.

## Apple Silicon installer

From this directory on a Mac with Python 3.12 or newer, run the following for an ad hoc local build.

```sh
python3 -m venv /tmp/arcade-packaging
source /tmp/arcade-packaging/bin/activate
pip install -r packaging/macos/requirements.txt
packaging/macos/build_dmg.sh
packaging/macos/verify_dmg.sh dist/OXE-Arcade-0.8.0-darwin-aarch64.dmg
```

Pass paths to both `oxe` and `oxe-server` as positional arguments to include the engines. No model weights are bundled. Finder layout is authored by dmgbuild without opening Finder. The verifier mounts the image read-only and checks the bundle, dynamic libraries, icon representations, backgrounds, Applications link and Finder metadata.

Only the protected tag job in [release.yml](../../.github/workflows/release.yml) performs Developer ID signing and Apple notarization. It stages the app with both release binaries before loading credentials, signs the nested tools and bundle, submits a ZIP, staples the app, then packages that same bundle. The DMG is signed, submitted, stapled and assessed separately. Both archives and the installer are covered by checksums and provenance.
