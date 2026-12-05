# Final multi-item experiment checkpoints

The three selected **ViT-family** checkpoints from the final 1-5 garment experiment are distributed as GitHub Release assets. The release includes the imitation, PPO, and DAgger training checkpoints.

All three controllers use the same camera-only policy interface:

- ViT-Tiny/16 with a 13-action classification head (5,538,445 actor parameters).
- Four chronological 256 x 256 robot-camera frames, tiled into one 256 x 256 input.
- No simulator state, robot pose, inventory flag, progress signal, or action-legality mask as policy input.
- Training and evaluation on rooms containing 1-5 garments, with a 512-action limit.

## Download the checkpoints

Open [GitHub Releases](https://github.com/MangoSalsaS/clean_room/releases) and download the files from the **Checkpoints** release. Create the parent directories as needed and save each asset at the path shown below, relative to `final-experiment/`. The loading and evaluation examples use these paths.

| Method | Release asset | Local checkpoint | Description |
|---|---|---|---|
| Imitation | `vit-imitation-epoch-060.pt` | `vit/epoch-060.pt` | Behavior-cloning ViT trained on 1,200 expert episodes. Epoch 60 was selected from epochs 20, 40, and 60 using 300 validation episodes. This checkpoint initializes both PPO and DAgger. |
| PPO | `ppo-vit-best.pt` | `ppo/best.pt` | ViT actor fine-tuned with PPO. Training ran to 300,000 transitions; validation selected the checkpoint at approximately 210,000 transitions. |
| DAgger | `dagger-vit-round-04.pt` | `dagger/round-04/policy.pt` | ViT fine-tuned through four DAgger rounds, using 20,000 policy-visited expert labels and 4,000 optimizer updates. Validation selected round 4. |

These are full training checkpoints rather than stripped inference-only weights:

- Every file contains the actor weights under the `model` key, plus architecture, preprocessing, action-map, split, and metric metadata.
- The imitation and DAgger files also contain their AdamW optimizer state.
- The PPO file additionally contains the actor-critic weights, critic, PPO configuration, transition count, rewards, and optimizer state. The camera-only actor remains available under `model`.

## Final shared evaluation

All methods were evaluated on the same 200 unseen scenes (seeds 900000-900199), with 40 rooms at each garment count and 600 garments total.

| Method | Full-room completion | Correctly stored items | Rejected actions |
|---|---:|---:|---:|
| Imitation | 3.5% | 24.2% | 53.8% |
| PPO | 23.0% | 58.2% | 10.8% |
| DAgger | 21.0% | 50.0% | 7.0% |

See `report.md` for results by garment count and `comparison.json` for the full episode-level comparison and paired statistics. `protocol.json` records the fixed experiment protocol.

## Loading an actor

Only load PyTorch checkpoints from a source you trust. The files come from the completed X3 experiment. Check the SHA-256 hashes below after downloading. Run this example from `python/`.

```python
from pathlib import Path

import torch

from clean_room_env.learning.train import make_model

checkpoint_path = Path("../final-experiment/ppo/best.pt")
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

model = make_model()
model.load_state_dict(checkpoint["model"], strict=True)
model.eval()
```

The same loading path works for all three files because each exposes its selected camera-only actor under `checkpoint["model"]`. Use `FrameHistory` from `clean_room_env.learning.data` to reproduce the training-time four-frame tiling and normalization.

## Re-evaluating a checkpoint

The repository's rollout evaluator currently requires an NVIDIA CUDA GPU. First install the simulator and learning dependencies and start the browser environment:

```bash
npm ci
cd python
uv sync --extra learning
uv run playwright install chromium
cd ..
npm run dev -- --host 127.0.0.1
```

In another terminal, from `python/`, evaluate one of the downloaded checkpoints on fresh seeds:

```bash
uv run python -m clean_room_env.learning.evaluate \
  --checkpoint ../final-experiment/ppo/best.pt \
  --output ../local-results/ppo \
  --episodes 20 \
  --seed-start 910000 \
  --min-garments 1 \
  --garments 5 \
  --max-steps 512 \
  --videos 0
```

Substitute `../final-experiment/vit/epoch-060.pt` or `../final-experiment/dagger/round-04/policy.pt` to evaluate the other actors. Do not use the final test seeds 900000-900199 for model selection or tuning.

## Integrity

| Release asset | SHA-256 |
|---|---|
| `vit-imitation-epoch-060.pt` | `e760521618253eccdce79e5438fcdd49d48f8ba75e4a182ab33888532380cdd0` |
| `ppo-vit-best.pt` | `031fa3197ca0248b213605efcd29df3bf4dc47ba986e52c94765541443e62c5a` |
| `dagger-vit-round-04.pt` | `11f14d238dbed712081f9fb8a03a5f5dba164ac607ab7f8d3328314f8027c5b6` |

The paths in `selected.json` are the original X3 provenance paths. Use the download table above to map each release asset to its local path.

## Related documentation

- `../docs/exp/multi-item.md`: full data-collection, training, selection, and evaluation protocol.
- `report.md`: compact result tables.
- `comparison.json`: complete six-policy comparison, including SmolVLM results. The release assets cover the three ViT-family methods.
- `protocol.json`: fixed seeds, item-count rule, methods, and selection criteria.
