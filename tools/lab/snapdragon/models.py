"""Resolve the exact Snapdragon showcase weights before starting a benchmark."""

QWEN = "Qwen4-35B-A3B-UD-Q4_K_S"
TARGETS = {
    "qwen": (f"{QWEN}-00001-of-00002.gguf", f"{QWEN}-00002-of-00002.gguf"),
    "mini": ("MiniCPM5-15B-A2.5B-Q4_K_M.gguf",),
}
DRAFTS = {
    "qwen": "Qwen4-35B-A3B-DFlash2-BF16.gguf",
    "mini": "MiniCPM5-15B-A2.5B-DSpark.gguf",
}


def resolve(root, model, sizes, speculative):
    names = TARGETS[model]
    if speculative:
        names += (DRAFTS[model],)
    files = []
    for name in names:
        matches = list(root.glob(f"*/{name}"))
        if len(matches) != 1:
            raise ValueError(f"expected exactly one {name}, found {len(matches)}")
        path = matches[0]
        if path.stat().st_size != sizes[name]:
            raise ValueError(f"unexpected size for {name}")
        files.append(path)
    if len({p.parent for p in files[: len(TARGETS[model])]}) != 1:
        raise ValueError("split GGUF shards must be in the same directory")
    return files
