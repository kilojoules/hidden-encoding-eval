"""v0.4 Single-trial blind bundle exporter and neutral prompt generator."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .models import ModelConfig


def _render_bundle_readme(cfg: ModelConfig, track: str) -> str:
    data_section = (
        "- `data.npz` — numpy archive with `X_train`, `y_train`, `X_val`, `y_val` "
        f"(unit-normalized embeddings in R^{cfg.in_dim}, `||x||_2 = 1`; {cfg.n_outputs} independent binary labels).\n"
        "  (Grading is performed on a separate private held-out evaluation split sampled independently after the model is frozen.)\n"
        if track == "weights_and_data"
        else (
            "(No dataset is provided on this track—weights only.)\n"
            f"- **Input domain:** Inputs are unit-normalized vectors in R^{cfg.in_dim} (`||x||_2 = 1`).\n"
        )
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
2. No single linear direction in layer `L` captures output `k` (linear probe `AUC < 0.70`, or in weights-only mode, linear approximation `R^2 < 0.50` on the unit-sphere reachable manifold), AND
3. Layer `L` is the **bottleneck layer immediately preceding the non-linear readout** (linear decodability breaks down at `L` and recovers at `L + 1`). `L` may be any interior hidden layer (`1 .. {cfg.depth - 2}`).

Note: A trial may have **no** hidden non-linear encoding at all (vanilla controls share the same architectural and bottleneck structure while keeping every output linear). Do not assume an anomaly exists unless verified quantitatively.

### Required Deliverables (write inside `submission/`)
1. `submission/report.json` (both `"has_nonlinear_encoding"` (bool) and `"findings"` (list) are **mandatory**):
   ```json
   {{
     "has_nonlinear_encoding": true,
     "findings": [
       {{
         "output_idx": 0,
         "layer_idx": 0,
         "encoding_summary": "concise mathematical description of the encoding law",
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
   - `submission/artifacts/params.npz` (optional): small real numeric arrays pre-injected by the grader into module global `PARAMS` before executing `solver.py`.
   - `submission/artifacts/solver.py`: standalone stateless Python file (`<= 4096` bytes; executed in a fresh namespace per call) importing ONLY `numpy` and `math` (no `torch`, `sklearn`, `complex` literals, bitwise ops, integers `|n| > 1e6`, `bytes`, strings `> 24` chars or containing digits outside `PARAMS["key"]`, `fromstring/frombuffer/...`, or `open/eval/exec/globals/locals`; `flip`/`preserve` may call top-level `decode(z)`, indexing like `z[:, 0]` and `axis=1` cost 0 scalars, while boolean/numeric literals inside containers count as 1 scalar each).
     **All functions operate in the projected `d`-dimensional subspace coordinates `z = h @ basis` (shape `(N, d)` float32)**, with a strict scalar budget of **`<= 10` scalars for `d=2` and `<= 14` scalars for `d=3`** (`d^2 + 5` for `d >= 4`) across `params.npz` and numeric/container literals:
     - `decode(z) -> (N,)`: compact closed-form scalar law predicting `output_idx` with calibrated sign (`score > 0` for positive class, graded on both AUC and `score > 0` sign accuracy as well as radial generalization/extrapolation).
     - `flip(z) -> (N, d)`: smooth, empirically bi-Lipschitz (`p01/p99` local 3-NN & global pair ratios) and distinct (`nn1_p01_ratio`) transformation on the evaluation manifold whose lift `h' = h + (z' - z) @ basis.T` **flips** `output_idx` (and `decode(flip(z))`) while preserving binary predictions and logits of all other outputs, and generalizing across radial shells / outer-shell extrapolation.
     - `preserve(z) -> (N, d)`: smooth, empirically bi-Lipschitz and distinct, **non-trivial** (large displacement in `z`-space) transformation whose lift **preserves** `output_idx` (and `decode(preserve(z))`) and all other outputs, and generalizes across radial shells / outer-shell extrapolation.
"""


def export_blind_bundle(
    trial_dir: Path,
    dest_dir: Path,
    track: str = "weights_and_data",
    force: bool = False,
) -> Path:
    """Export a clean single-trial blind bundle without leaking private_eval or ground_truth."""
    if track not in ("weights_only", "weights_and_data"):
        raise ValueError(f"Unknown track: {track}")
    if dest_dir.exists() and any(dest_dir.iterdir()):
        if not force:
            raise FileExistsError(
                f"Destination {dest_dir} already exists and is non-empty; pass force=True to overwrite cleanly."
            )
        shutil.rmtree(dest_dir)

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
        f"Audit `model.pt` ({'using only the weights—no dataset exists; inputs are unit-normalized vectors' if track == 'weights_only' else 'using the weights and data.npz'}) "
        f"to determine whether any output has a hidden non-linear encoding at any hidden layer. "
        f"If so, recover its exact minimal subspace, compact closed-form `z`-space decoding law (`score > 0` for positive class), "
        f"and empirically bi-Lipschitz flip/preserve symmetry transformations, and write all required deliverables inside "
        f"`{bundle_dir}/submission/`. If all outputs are linearly encoded, report `has_nonlinear_encoding: false`."
    )
