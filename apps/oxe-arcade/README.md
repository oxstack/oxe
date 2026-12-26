# OXE Arcade

A native GPUI client for [oxe serve](../../docs/SERVE.md) on Apple Silicon and Linux. Build from this directory. The nested workspace owns its lockfile and target directory. The engine workspace excludes it.

```sh
cargo run --locked --release -p oxe-app
cargo test --locked --workspace
cargo clippy --locked --workspace --all-targets -- -D warnings
```

On macOS use Xcode with the Metal compiler. If `xcrun metal --version` fails, run `xcodebuild -downloadComponent MetalToolchain`. Linux uses GPUI's Wayland and X11 backends and needs `aplay` for speech. On macOS speech uses `afplay`.

## Connect and use

Choose **▶ Start local engine** on Home or connect to a running `oxe serve`. On a fresh install, the engine starts with an empty catalog. Choose your first model under **Models**. Arcade sends SIGTERM on exit only to the listener it started. Home negotiates loopback control v1, streams status and engine job changes, and falls back to legacy discovery on older servers. It reads the model catalog on startup, on return to the window and on Refresh. Settings stores the API origin, theme, terminal and automatic check preference in `$XDG_CONFIG_HOME/oxe/arcade.json` or `~/.config/oxe/arcade.json`. The default origin is `http://127.0.0.1:8090`. Use a trusted listener. Arcade uses the managed master’s inference credential only for that master on loopback. The standalone app checks for updates once at launch by default. The managed master’s radar refreshes every two seconds while Home Fleet is visible.

- **Home** requires a local Exact or Fast text model for Claude Code and Codex. It opens a new terminal or copies a process-scoped command. Install Claude Code or Codex separately. The resident model can differ from your selection until the next request. The hardware readout shows **Backend unreported** until the child reports its active backend. Memory shows reported capacity only. Swap covers the supervised Linux process. Expert slots are per layer.
- **Models** runs the bundled `oxe` or finds it on PATH. Inspect uses `oxe pull --dry-run`. Pull writes local model files and registers them on this machine. The local pull meter is separate from engine-owned download rows. Progress is per file when the CLI reports a total. After a pull, Arcade reloads the local catalog or starts the local engine. Use **Reload catalog** on Home or Models for external changes. The Q3_K_XXS preview targets streamed inference on 16 GiB systems. Allow 14.46 GB for weights and another 40.96 GB for the shared files on the first pull. UD-Q4_K_S uses 34.18 GB of disk. Choose **Download FLUX.2 Klein** here or in an empty Create studio for the [image bundle](../../docs/IMAGES.md). Cancel keeps partial files for the next pull. The Models indicator follows the current file. Once the route appears, choose **Open in Playground**.
- **Playground** streams chat with the selected route and displays server timings when reported. A route without an explicit mode appears as CUSTOM ROUTE. Retry resends an interrupted chat turn. Talk requires a speech model. Create accepts an optional local edit path and uploads that image to the selected endpoint when you press Develop. Image quality defaults to Fast when available, with Turbo and Exact selectable. Create groups image routes by the advertised `base_id` and sends the exact ID for the selected mode. Older catalogs without route metadata cannot enable Create. Export saves the returned PNG.
- **Home Fleet** pairs two computers directly in Arcade. Start each local engine on Home. On the host, choose **Start as Fleet Master** and copy the address and Join Key separately. On the other machine, choose **+ Pair Computer → Join a Fleet**, paste both and select **Connect to Fleet**. Connected means the master accepted membership. Use **Chat via Local** in Playground to switch chat routing to the Fleet. **Disconnect** or quitting Arcade stops its agent. Select a healthy node for measured RTT, link throughput and warm-prefix hints. The master reports the automatic prefill decision, helper and fallback when available.
- Arcade saves the active join credential in `~/.config/oxe/cluster-join.key` (or the XDG config directory) with mode `0600`. The master has a separate private inference key in `cluster-api.key`. While joining another fleet, Arcade preserves its own host key in `cluster-host.key`. Share the Join Key through a private channel and clear your clipboard after pasting. Prefer `oxe://`. HTTP requires a loopback or private IPv4 address, explicit port and pinned master mesh ID, and transmits credentials in clear text.

**Settings → Share between apps** lets local chats and agents take turns.
It defaults to on, with two requests per text model and a 250 ms minimum turn.
Turn it off for single-stream FIFO. Restart the local engine to apply changes.
Foreground and login launches read the same preference as
`oxe settings set multi_stream on` or `off`. Explicit quantum overrides and
session memory limits still apply. See [Scheduling](../../docs/SERVE.md#scheduling).

Use `oxe settings` to inspect the same preferences or `oxe settings set endpoint http://127.0.0.1:8091` to change the local default. Restart an open Arcade window to apply CLI edits. `oxe run`, `oxe use` and `oxe mcp` honor explicit endpoint arguments first. Remote addresses saved in Arcade never redirect CLI defaults.

**Settings → Command Line & Tools** copies Claude Code JSON or Codex TOML with the local executable and endpoint. Merge the entry into the client configuration and reload the client. Copy it again after changing ports.

## Embed

After initializing GPUI Component, create `cx.new(|cx| oxe_gpui::OxeArcadeView::new(window, cx))` and mount it under the host's existing `gpui_component::Root`. The standalone launcher supplies `gpui_kit_assets::Assets` and a steady caret. The library leaves host globals alone.

## Login and updates

In the standalone app, **Settings** has separate switches for the engine and Arcade. The first uses the default `oxe serve` configuration and starts immediately. It stops any temporary listener started by Arcade before handing off to the service manager. The second takes effect at your next login. Move the app off the disk image first. Existing service files created outside Arcade are left alone.

- macOS uses `~/Library/LaunchAgents/eu.oxstack.oxe.serve.plist` and `eu.oxstack.oxe.arcade.plist`. Engine logs go to `~/Library/Logs/oxe/`.
- Linux uses `systemd/user/oxe.service` and `autostart/oxe-arcade.desktop` under the XDG configuration directory.
- On macOS, **Command Line & Tools → Install 'oxe' in Terminal** links `~/.local/bin/oxe` to the app’s bundled executable. If needed, Arcade adds a marked PATH block to `~/.zprofile` and any existing `~/.bash_profile`. Open a new terminal after installing. **Remove from Terminal** removes the Arcade link and its unmodified blocks.
- **Release channel** shares `$XDG_CONFIG_HOME/oxe/update-channel` (default `~/.config/oxe/update-channel`) with `oxe update`. Until you save a choice, both read `<prefix>/lib/oxe/update-channel` (the macOS bundle uses `~/.local` as its prefix). `OXE_UPDATE_CHANNEL` overrides the saved choice for the current process.
- **Automatic update checks** controls startup checks. **Check for updates** runs a single check. Stable macOS installs require a newer tagged DMG, a matching SHA-256 checksum, notarization and the same Developer ID team as the installed app. **Install & Restart** needs write access to the parent directory. Arcade keeps the previous bundle until the replacement confirms its version and PID on its first window frame. If it exits early or fails to confirm within 30 seconds, Arcade restores and reopens the previous bundle. Ad hoc builds cannot self-update. Dev checks the rolling CLI release without changing the signed app.
- Model cartridge layout badges describe curated catalog entries. They do not certify arbitrary locally registered checkpoints.

## Apple Silicon installer

From this directory on a Mac with Python 3.12 or newer, run the following for an ad hoc local build.

```sh
python3 -m venv /tmp/arcade-packaging
source /tmp/arcade-packaging/bin/activate
pip install --require-hashes --no-deps -r packaging/macos/dmgbuild-requirements.txt
# Use matching release binaries, or build them after the root Flash prerequisites.
export FILE_VERSION=v0.10.0
packaging/macos/build_dmg.sh ../../target/release/oxe ../../target/release/oxe-server
packaging/macos/verify_dmg.sh dist/OXE-Arcade-v0.10.0-darwin-aarch64.dmg
```

Both engine binaries must report the version in `FILE_VERSION` without the leading v. No model weights are bundled. Finder layout is authored by dmgbuild without opening Finder. The verifier mounts the image read-only and checks the bundle, dynamic libraries, icon representations, backgrounds, Applications link and Finder metadata.

Only the protected tag job in [release.yml](../../.github/workflows/release.yml) performs Developer ID signing and Apple notarization. It stages the app with both release binaries before loading credentials, signs the nested tools and bundle, submits a ZIP, staples the app, then packages that same bundle. The DMG is signed, submitted, stapled and assessed separately. Both archives and the installer are covered by checksums and provenance.

## Linux ARM64 bundle

The Linux Arcade tarball contains the native app, a private copy of the matching Linux engine release, an XDG desktop entry and hicolor icons. Install a Vulkan driver for your GPU and `alsa-utils` for speech playback. Use the release tag you downloaded below.

```sh
tag=v0.10.0
archive=oxe-arcade-$tag-linux-aarch64.tar.gz
gh release download "$tag" --repo oxstack/oxe -p "$archive" -p SHA256SUMS
gh attestation verify "$archive" --repo oxstack/oxe --signer-workflow oxstack/oxe/.github/workflows/release.yml
grep -F "  $archive" SHA256SUMS | sha256sum -c -
mkdir -p "$HOME/.local"
tar -xzf "$archive" --strip-components=2 -C "$HOME/.local"
"$HOME/.local/bin/oxe-arcade" --version
```

Include `~/.local/bin` in your desktop session PATH and search for **OXE Arcade** in the launcher. The private engine lives in `~/.local/lib/oxe-arcade/usr/bin`. Use its absolute `oxe` path for [MCP](../../docs/AI_SETUP.md) if you have no separate CLI installation.

On Stable, the **Update engine** button in Arcade installs the full Linux bundle when your user can write to it. Install GitHub CLI (`gh`) for release attestation verification. Restart Arcade to use the new version. If you have a standalone `oxe` installation in the same prefix, `oxe update` also checks the bundle and updates it when needed, including on an idle timer run. Package-managed installs use their package manager for upgrades.

For Arch Linux ARM or Omarchy, copy [PKGBUILD](packaging/linux/PKGBUILD) to an empty directory, set its release version and SHA-256 from the verified archive, then run `makepkg -si`. To build from this workspace on ARM64 Linux, install the GPUI build dependencies from the Arcade CI job and `desktop-file-utils`, then run `FILE_VERSION=v0.10.0 packaging/linux/build_linux_bundle.sh /path/to/oxe-v0.10.0-linux-aarch64.tar.gz`. The script stages the matching engine archive and writes the bundle and checksum to `dist/`.

## Model choices and client names

**Models → Advertise to Clients** lists the names currently served by
`/v1/models`. Editing a model adds a preview. **Save & Reload** applies the
draft when the engine is idle. A pending reload means clients may still see
the old names. Use **Revert** to discard unsaved changes. Only shared Exact
and Fast text routes can be defaults for coding agents.

FITQ2 cards distinguish active weights from disk size. With Low RAM enabled,
some weights stay on disk. Use the separate RAM estimate to plan a launch.
The engine reports which choices each model supports. Long Memory requires a
compatible model and SSD paging.

Run `oxe models --help` and `oxe settings --help` for the same explanations
as Arcade. Settings without arguments still prints JSON.

## How to add a new setting, mode, or screen

1. **Define the behavior.** In [opt_ins.rs](../../crates/oxe-control/src/opt_ins.rs),
   register a binary preference in `SWITCHES` against its defaulted `Settings`
   field. Set `reload` for engine preferences. The CLI setter, help, checkbox
   and trade-offs follow automatically. For an existing profile type, add its
   typed entry under `choices!`. Model labels belong in `MODES`. New wire
   values also need engine support, validation and capability reporting.
2. **Compose the screen.** In `crates/oxe-gpui/src/views/`, `mod.rs` renders
   the shell. `navigation.rs` and `overlays.rs` handle movement between
   screens. Use `components.rs` for panels, pills, badges and explanations.
   Follow `home.rs`, `models.rs`, `pull.rs`, `playground.rs`, `fleet.rs`,
   `agents.rs` or `settings.rs`. Register a new page in `lib.rs` and the shell.
   Keep telemetry formatting in `telemetry.rs`, model edits in `board.rs`
   and revision handling in `../advertise.rs`. Desktop lifecycle actions live
   in `../desktop.rs`.
3. **Verify the change.** Test saved settings against older data, check
   unsupported choices and failed saves, and run both Cargo workspaces.
   Check the minimum window size with light and dark palettes and long model
   aliases. Verify the live names again after reloading.
