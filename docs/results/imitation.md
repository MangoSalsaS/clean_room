# Camera-only imitation baseline results

The first five implementation steps are complete: headless simulator validation,
expert collection, online four-frame dataset loading, ViT training and autonomous
rollout evaluation. This is an initial **one-garment, fixed-layout baseline**.

## Dataset

- 300 expert episodes, seeds 1000–1299, all successful with zero rejected actions.
- Train: 240 episodes / 3,843 examples. Validation: 60 episodes / 962 examples.
- 4,805 individual 256×256 PNG frames, approximately 100.6 MB including manifests.
- No offline test dataset. Final evaluation uses fresh simulator seeds.
- Collection took 57.0 seconds including worker startup, about 84.3 labeled decisions/second.
- Last-four-frame 2×2 composites are created online in the loader and rollout policy.

## Training and selection

- Pretrained `vit_tiny_patch16_224.augreg_in21k_ft_in1k` with resized positional embeddings and a 13-action head.
- 5,538,445 parameters; 256×256 composite input from four 128×128 tiles.
- Camera images are the only policy inputs. No coordinates, state flags, oracle,
  legal-action masks, progress, recurrent state or separate temporal model.
- AdamW, cross-entropy, bfloat16, 60 epochs, seed 42, effective batch size 256.
- One machine, all eight local NVIDIA H200 GPUs; 48.2 seconds for the measured training/validation loop, excluding installation, imports, pretrained download and dataset setup.
- Small-subset check: 100% accuracy on 64 examples after 100 updates.
- Candidate epochs 20/40/60 were compared on the same 12 validation seeds.
- Selected epoch: **40**, using validation completion, then correctness,
  then lower rejection fraction. Test outcomes did not inform selection.
- Selected offline validation accuracy: **93.76%**;
  cross-entropy 0.1589 on all 962 validation examples.

| Epoch | Validation completion | Rejected actions in validation rollouts |
|---|---:|---:|
| 20 | 0/12 | 71.8% |
| 40 | 2/12 | 76.1% |
| 60 | 2/12 | 93.1% |

## Fresh environment results

30 new seeds (100000–100029), one garment per episode, 256-decision limit,
greedy argmax actions, identical preprocessing and capture timing.

| Metric | Result |
|---|---:|
| Task completion | **5/30 (16.7%)** |
| Completion 95% Wilson interval | 7.3%–33.6% |
| Correctly stored garments | 16.7% |
| Steps per successful episode | 14.0 |
| Rejected-action fraction | 93.9% |
| Model inference latency, mean / p95 | 4.01 / 4.07 ms |

Inference timing includes model forward and argmax with CUDA synchronization,
after warmup. It excludes browser capture, image preprocessing and host-to-device
transfer. Evaluation ran on one of the same eight local H200 GPUs.

## Interpretation

High offline action accuracy did not produce reliable autonomous cleaning.
Failures include navigation loops and repeated invalid actions. Rejection counts:
`{'nothing_to_pick_up': 33, 'not_at_dresser': 1894, 'not_carrying': 17, 'no_drawer_open': 4129}`.

The audit confirms an observability problem: 29
training observation groups contain exactly identical four-frame images but
different expert labels. At least 181/3843
training labels cannot simultaneously be matched by any deterministic classifier
of those images. The oracle routes using hidden object locations, and cardinal
movement does not automatically turn the camera. Partial observability and drift
away from demonstration states are plausible contributors to rollout failures;
the experiment does not isolate their causal contributions.

This result covers one training seed, one-garment tasks and the existing layout.
It does not establish multi-garment or layout generalization. The next useful
experiment is a visually observable expert curriculum and/or on-policy expert
aggregation. Reinforcement learning has not been introduced.

## Checks and artifacts

- Production build passed; 61 JavaScript tests passed.
- 10 Python unit tests passed; the browser integration test passed separately.
- Dataset integrity checks passed: disjoint episode splits and all 4,805 accepted
  frame/label records present. Nonblank, deterministic captures verified.
- [Rerun instructions](../exp/learning.md)
- [Machine-readable combined results](../../../runtime/results.json)
- [Fresh rollout metrics](../../../runtime/runs/final/results.json)
- [Selected checkpoint](../../../runtime/runs/vit-tiny/epoch-040.pt)
- [Validation action confusion CSV](../../../runtime/runs/vit-tiny/confusion-040.csv)
- [Episode action traces and videos](../../../runtime/runs/final)
- [Representative success video](../../../runtime/runs/success-video/seed-100007.mp4)
- [Representative failure video](../../../runtime/runs/final/seed-100000.mp4)
- [Dataset metadata](../../../runtime/data/expert-300/dataset.json)
- [Dataset observation audit](../../../runtime/data/expert-300/audit.json)

All generated artifacts, caches, environments and temporary files remain under
`the experiment workspace`. Compute stayed on this machine. Downloads were
limited to software packages, Chromium and pretrained model weights.
