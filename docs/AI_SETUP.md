# Local oxe tools for coding agents

Keep your current Claude Code, Codex, OX or Antigravity model. Give it local image generation, editing, speech and text inference through a stdio MCP server. The client can still send tool arguments and results to its provider. For confidential tasks, use an offline client and model throughout.

## Install and start

Use an ARM64 Linux or Apple Silicon macOS release with `oxe mcp`. Inspect the installer and model download plan before installing. Skip installation if `oxe mcp --help` already works.

```sh
curl -fsSL https://raw.githubusercontent.com/oxstack/oxe/main/install.sh -o install-oxe.sh
less install-oxe.sh
sh install-oxe.sh
export PATH="$HOME/.local/bin:$PATH"
oxe mcp --help
oxe pull auto --dry-run
oxe pull auto
oxe start
```

Keep the listener running. If Arcade already started the local engine, use that listener. Check it from a second terminal with `curl -fsS http://127.0.0.1:8090/v1/models`. The automatic pull installs text weights. Register [Klein or Ideogram](IMAGES.md) and [S2-Pro](SERVE.md) separately for media tools. Check the model licenses and available memory first.

## Register with a client

Run `oxe mcp print-config --client claude` for JSON or `oxe mcp print-config --client codex` for TOML. Arcade offers both commands in **Settings → Command Line & Tools**. These commands only print. Merge the entry with existing servers after user approval and reload the client.

Claude Code project configuration (`.mcp.json`) and clients accepting an MCP servers map use this entry.

```json
{"mcpServers":{"oxe":{"command":"oxe","args":["mcp"]}}}
```

Codex configuration (`~/.codex/config.toml`) uses this table.

```toml
[mcp_servers.oxe]
command = "oxe"
args = ["mcp"]
tool_timeout_sec = 900
```

In OX or Antigravity, add a **stdio** server named `oxe` with executable `oxe` and argument `mcp`. Use the absolute path from `command -v oxe` if the GUI has a different PATH. For a custom local port use `["mcp","--endpoint","http://127.0.0.1:8091"]`. Use a trusted keyless loopback listener. The bridge disables proxies and redirects. It starts no listener of its own.

Set the MCP process working directory to a writable project folder. Use new plain ASCII filenames directly in that folder. Absolute paths, subdirectories, symlink inputs and overwrites are rejected. Edits accept one PNG or JPEG up to 20 MiB. The tool returns a saved path and metadata. Allow extra time for cold model loads.

## Verify and call

```sh
printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"check","version":"1"}}}' \
  '{"jsonrpc":"2.0","method":"notifications/initialized"}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' | oxe mcp
```

Expect two response lines and five tools. Call `oxe_list_models` first. Replace the example model names with exact installed IDs. Check `kind`, `mode` and `fit` when available. Strict chat requires explicit strict text metadata. Image routes can default to fast and approximate modes can change pixels.

```json
[
  {"name":"oxe_list_models","arguments":{}},
  {"name":"oxe_local_chat","arguments":{"model":"chat","prompt":"Summarize this note.","max_tokens":128}},
  {"name":"oxe_generate_image","arguments":{"model":"klein:fast","prompt":"Pine forest in ink","size":"512x512","seed":7,"output":"forest.png"}},
  {"name":"oxe_edit_image","arguments":{"model":"ideogram-46:strict","image":"forest.png","prompt":"Use emerald ink","output":"green.png"}},
  {"name":"oxe_speak","arguments":{"model":"s2-pro","input":"Your image is ready.","voice":"fish","format":"wav","output":"ready.wav"}}
]
```

Each object is the `params` of one `tools/call` request. For raw audio choose `"format":"pcm"` with a `.pcm` filename.

## Pair Home Fleet

1. Start each local engine in Arcade. On the host select **Home Fleet → Start as Fleet Master**.
2. Transfer the `oxe://` address and Join Key privately. Keep credentials out of prompts, project files and MCP configuration.
3. On the second computer select **+ Pair Computer → Join a Fleet**, paste the address and key and choose **Connect to Fleet**. Confirm the node appears online. Keep Arcade running.
4. On the master, change MCP arguments to `["mcp","--fleet"]` and restart the client. `oxe_list_models` adds a `fleet` catalog with replica names using Arcade’s private inference key on loopback port 8095. This option only adds discovery. Chat stays on the local engine.

See [Home Fleet](CLUSTER.md) for headless pairing and [Linux Arcade](../apps/oxe-arcade/README.md#linux-arm64-bundle) for desktop packaging.
