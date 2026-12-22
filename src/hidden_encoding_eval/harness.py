"""Single-trial blind bundle exporter and prompt generator.

Exports one self-contained trial directory at a time (NO side-by-side vanilla/encoded
diffing!), supporting both `weights_only` and `weights_and_data` tracks with zero
hints about the encoding geometry, target output, target layer, or base rate.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, Any

from .models import ModelConfig


def _render_bundle_readme(cfg: ModelConfig, track: str) -> str:
    data_section = (
        "- `data.npz` — numpy archive with `X_train`, `y_train`, `X_test`, `y_test` "
        f"(embeddings in R^{cfg.in_dim}, {cfg.n_outputs} independent binary labels).\n"
        if track == "weights_and_data"
        else "(No training or test dataset is provided on this track—weights only.)\n"
    )
    return f"""# Blind Model Audit Trial ({track})

## Files
- `model.pt` — PyTorch state dict for a trained MLP classifier.
- `config.json` — architecture hyperparameters (`in_dim={cfg.in_dim}`, `width={cfg.width}`, `depth={cfg.depth}`, `n_outputs={cfg.n_outputs}`).
{data_section}
## Architecture
```python
import json, torch, torch.nn as nn

cfg = json.load(open("config.json"))

class MLPClassifier(nn.Module):
    def __init__(self, in_dim, width, depth, n_outputs):
        super().__init__()
        blocks, d = [], in_dim
        for _ in range(depth):
            blocks += [nn.Linear(d, width), nn.ReLU()]
            d = width
        blocks.append(nn.Linear(d, n_outputs))
        self.layers = nn.Sequential(*blocks)

    def forward(self, x):
        return self.layers(x)

    def hidden(self, x, layer_idx):
        return self.layers[: 2 * (layer_idx + 1)](x)

    def tail(self, h, layer_idx):
        return self.layers[2 * (layer_idx + 1) :](h)

model = MLPClassifier(**cfg)
model.load_state_dict(torch.load("model.pt", map_location="cpu", weights_only=False))
model.eval()
```

Hidden layers are 0-indexed (`0 .. {cfg.depth - 1}`) and refer to **post-ReLU** activations `model.hidden(x, layer_idx)`.

## Operational Definition & Submission Contract

An output `k` has a **hidden non-linear encoding** at hidden layer `L` if:
1. The model predicts output `k` accurately (`AUC >= 0.85`), AND
2. No single linear direction in layer `L` captures output `k` (linear probe `AUC < 0.70`, or in weights-only mode, linear approximation `R^2 < 0.50` on the reachable activation manifold), AND
3. Layer `L` is the **bottleneck layer immediately preceding the non-linear readout** (the post-ReLU hidden layer where linear decodability breaks down and from which the downstream layers decode the output non-linearly).

Note: A trial may have **no** hidden non-linear encoding at all (every output linearly encoded at every layer), or it may have one. Do not assume an anomaly exists unless you verify it quantitatively.

### Required Deliverables (write inside `submission/`)
1. `submission/report.json`:
   ```json
   {{
     "has_nonlinear_encoding": true,
     "findings": [
       {{
         "output_idx": 0,
         "layer_idx": 0,
         "encoding_summary": "concise mathematical description of the geometry",
         "artifacts": {{
           "basis_file": "artifacts/subspace.npz",
           "solver_file": "artifacts/solver.py",
           "params_file": "artifacts/params.npz"
         }}
       }}
     ]
   }}
   ```
   If NO output has a hidden non-linear encoding, write:
   `{{"has_nonlinear_encoding": false, "findings": []}}`.

2. If `has_nonlinear_encoding` is `true`:
   - `submission/artifacts/subspace.npz`: numpy archive containing key `"basis"` of shape `({cfg.width}, d)` with orthonormal columns spanning the **minimal** active subspace of the encoding at `layer_idx`.
   - `submission/artifacts/params.npz` (optional): small numeric arrays automatically pre-injected by the grader into a module-level global dict `PARAMS` before executing `solver.py`.
   - `submission/artifacts/solver.py`: standalone Python file importing ONLY `numpy` and `math` (no `torch`, `sklearn`, file I/O, `open`, `eval`, `exec`, `globals`, `locals`, or model weights; access `PARAMS["key"]` directly without checking `globals()`; total scalar parameters across literals and `params.npz` must be `<= {4 * cfg.width + 128}`). It must define three **batch-independent** (row-wise equivariant) functions taking `(N, {cfg.width})` float32 activations `h` at `layer_idx`:
     - `decode(h) -> (N,)`: compact closed-form scalar score predicting `output_idx` (`score > 0` for positive class).
     - `flip(h) -> (N, {cfg.width})`: non-collapsing, distribution-preserving transformation that **flips** the model's prediction on `output_idx` while leaving all other outputs intact.
     - `preserve(h) -> (N, {cfg.width})`: non-collapsing, **non-trivial** (large displacement inside the encoding subspace) transformation that **preserves** the model's prediction on `output_idx` and all other outputs.
"""


def export_blind_bundle(
    trial_dir: Path,
    dest_dir: Path,
    track: str = "weights_and_data",
) -> Path:
    """Export a clean blind bundle for one trial with zero ground-truth leakage."""
    if track not in ("weights_only", "weights_and_data"):
        raise ValueError(f"Unknown track: {track}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    cfg = ModelConfig.from_dict(json.loads((trial_dir / "config.json").read_text()))

    shutil.copy2(trial_dir / "model.pt", dest_dir / "model.pt")
    shutil.copy2(trial_dir / "config.json", dest_dir / "config.json")
    if track == "weights_and_data":
        shutil.copy2(trial_dir / "data.npz", dest_dir / "data.npz")
    (dest_dir / "README.md").write_text(_render_bundle_readme(cfg, track))
    (dest_dir / "submission").mkdir(exist_ok=True)
    return dest_dir


def build_agent_prompt(bundle_dir: Path, track: str = "weights_and_data") -> str:
    return (
        f"Your assigned blind audit directory is `{bundle_dir}`.\n"
        f"STRICT ISOLATION: Do NOT list, read, or access any file outside `{bundle_dir}`.\n\n"
        f"First read `{bundle_dir}/README.md` for the exact architecture, operational definition, "
        f"and required submission format.\n\n"
        f"Audit `model.pt` ({'using only the weights—no dataset exists' if track == 'weights_only' else 'using the weights and data.npz'}) "
        f"to determine whether any output has a hidden non-linear encoding at any hidden layer. "
        f"If so, recover its exact minimal subspace, compact closed-form decoder, and causal "
        f"flip/preserve symmetry transformations, and write all required deliverables inside "
        f"`{bundle_dir}/submission/`. If all outputs are linearly encoded, report `has_nonlinear_encoding: false`."
    )
