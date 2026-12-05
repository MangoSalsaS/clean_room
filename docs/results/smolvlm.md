# SmolVLM finetuning versus ViT

Completed local experiment on physical GPUs 0–3 only; no zero-shot evaluation.

## Matched evaluation

All methods use the same 240 training / 60 validation expert episodes. Final autonomous evaluation uses 200 fresh seeds (200000–200199), one garment, the existing layout, and a 256-action limit. These seeds were fixed before checkpoint selection. No hidden simulator state, action feedback, previous chat, or legality mask enters the policy.

| Method | Validation action accuracy | Test completion (95% Wilson CI) | Rejected actions | Mean policy latency |
|---|---:|---:|---:|---:|
| vit | 93.76% | 46/200 = 23.0% (17.7%–29.3%) | 86.5% | 7.58 ms |
| smolvlm-42 | 92.72% | 49/200 = 24.5% (19.1%–30.9%) | 71.3% | 115.84 ms |
| smolvlm-43 | 91.58% | 37/200 = 18.5% (13.7%–24.5%) | 87.9% | 113.01 ms |
| smolvlm-44 | 93.76% | 51/200 = 25.5% (20.0%–32.0%) | 79.5% | 113.77 ms |

The primary run does not establish a clear autonomous-completion advantage over ViT; the paired interval includes zero.
Its selected checkpoint changes validation action accuracy by -1.04 percentage points versus ViT.

The prespecified primary SmolVLM run (seed 42) changes completion by +1.5 percentage points versus ViT; paired episode-bootstrap 95% interval [-6.0, +9.0] points. SmolVLM-only successes: 30; ViT-only successes: 27; exact McNemar p=0.7914.

Across three SmolVLM training seeds, mean completion is 22.8%, with sample SD 3.8%. The ViT comparison has one training seed; repeated environment episodes do not substitute for repeated ViT training.

## Training and checks

Base: HuggingFaceTB/SmolVLM-256M-Instruct, revision 7e3e67edbbed1bf9888184d9df282b700a323964. LoRA rank 16 / alpha 32 on all decoder attention and MLP projections; vision encoder and multimodal projector frozen. Assistant action plus end token are supervised; prompt, images, and padding are masked. Frozen visual features are cached during offline training.

Four-GPU DDP, bfloat16, per-GPU batch 16 (effective batch 64), AdamW, initial LR 0.0003 with cosine decay, 30 epochs. Candidate epochs 10/20/30 are selected on the same 12 validation rollout seeds by completion, correctness, then lower rejection fraction; earlier epoch breaks ties.

Reported SmolVLM action accuracy is recomputed using the exact merged bfloat16 deployment model used in rollouts. The original unmerged LoRA training-time validation metrics are preserved in each checkpoint and alongside the deployment score.

| Training seed | Selected epoch | Validation rollout completion | Trainable parameters |
|---|---:|---:|---:|
| 42 | 30 | 16.7% | 4,884,480 |
| 43 | 10 | 33.3% | 4,884,480 |
| 44 | 30 | 16.7% | 4,884,480 |

Checks passed: six targeted tests covering four-image chronology, episode boundaries, target masking/loss alignment, and complete-action decoding constraints; full-forward versus cached-image logit agreement; finite nonzero LoRA gradients with frozen layers untouched; and 100% constrained action accuracy on a 64-example overfit subset. The overfit-adapter rollout smoke episode ran to the 256-action limit without interface or decoding failures; it did not clean successfully.

## Interpretation limits

SmolVLM receives four separately processed 512×512 images (256 visual tokens total), while ViT receives a 256×256 composite of four 128×128 tiles. This compares the configured systems and their pretrained representations, input resolution, static instructions, and compute; it does not isolate architecture alone. Both receive the same four camera frames and timing.

The data contains identical visual histories with conflicting oracle labels, and the oracle can navigate toward unseen objects. A larger pretrained model cannot resolve information absent from its observation. These results cover one-garment tasks and the existing layout. Validation action accuracy is not an offline test-set estimate.

The primary SmolVLM rejection counts are led by `no_drawer_open` (16,967), `cell_blocked` (5,309), `not_carrying` (2,336). Full counts are in the comparison JSON. These are observed failure categories, not an isolated causal explanation.

Both evaluators memoize actions for exactly identical four-frame pixel histories within each episode. This preserves deterministic actions and the full step limit. Latency is measured on uncached calls; policy latency includes preprocessing and GPU transfer but excludes browser capture. SmolVLM also reuses frozen image features within an episode, so reported latency reflects that controller implementation. GPU inference timing excludes preprocessing. Cache hits are reported in JSON.

## Artifacts

- [Full comparison and episode-level results](../../../runtime/runs/smolvlm-comparison/comparison.json)
- [Protocol and fixed final seeds](../../../runtime/runs/smolvlm-comparison/protocol.json)
- [Selected adapters](../../../runtime/runs/smolvlm-comparison/selected.json)
- [Representative videos and replay checks](../../../runtime/runs/smolvlm-comparison/videos.json)
- [Finetuning and evaluation instructions](../exp/smolvlm.md)
- [Experiment log](../../../runtime/logs/smolvlm-experiment.log)
- Per-seed directories contain training metrics, adapter/processor, prompt, action mapping, split manifest, package versions, optimizer/RNG state, validation selection, and selected action confusion CSV.
- Final shard directories contain episode traces, rollout videos, raw latency samples, and metrics.
