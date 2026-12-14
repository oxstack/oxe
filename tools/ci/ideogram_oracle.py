"""Emit miniature f32 velocities from a local ideogram4.6 checkout at 8d4685de."""
import json
from pathlib import Path
import subprocess
import sys
import types

import torch

root = Path(sys.argv[1])
assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root).startswith(b"8d4685de")
pkg = types.ModuleType("ideogram4")
pkg.__path__ = [str(root / "src/ideogram4")]
sys.modules[pkg.__name__] = pkg
from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config, Ideogram4_6Transformer

torch.set_num_threads(1)
torch.set_grad_enabled(False)
model = Ideogram4_6Transformer(Ideogram4_6Config(
    emb_dim=64, num_layers=2, num_heads=2, intermediate_size=128,
    adanln_dim=8, llm_features_dim=52, mrope_section=(6, 5, 5)))
for key, parameter in model.named_parameters():
    if "norm" in key:
        parameter.fill_(1)
        continue
    seed = 1
    for byte in key.encode():
        seed = (seed * 31 + byte) % 2**32
    values = [(((seed + i) * 2654435761 % 2**32 >> 24) - 128) / 1024
              for i in range(parameter.numel())]
    parameter.copy_(torch.tensor(values).reshape_as(parameter))

positions = [[i]*3 for i in range(3)] + [[3,3,3], [3,3,4], [6,6,6]]
positions += [[65536,65536+y,65536+x] for y in range(2) for x in range(2)]


def run(pad):
    n = pad + 10
    return model(
        llm_features=torch.full((1,n,52),0.13), x=torch.full((1,n,128),0.5),
        ref_latents=torch.full((1,n,512),-0.4), t=torch.tensor([0.]),
        position_ids=torch.tensor([[[0]*3]*pad + positions]),
        segment_ids=torch.tensor([[-1]*pad + [0]*10]),
        indicator=torch.tensor([[-1]*pad + [3]*3 + [5]*3 + [2]*4]))[0,-4:].flatten()


out = run(0)
torch.testing.assert_close(out, run(3), atol=1e-5, rtol=1e-5)
print(json.dumps(out.tolist()))
