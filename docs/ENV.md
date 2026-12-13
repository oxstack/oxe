# Environment settings

See the [environment registry](ENVIRONMENT.md) for the complete list.

`OXE_OXE2_SIDECAR=auto|on|off` controls [dense OXE2 serving](OXE2.md#serve-dense-weights).
The default `auto` uses a verified sibling when available. Use `on` to
require a matching v2 image or `off` to use the original GGUF alone.
