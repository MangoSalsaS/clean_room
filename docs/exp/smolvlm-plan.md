# SmolVLM baseline: supervised fine-tuning versus ViT

## Current experiment

**Completed:** [measured results and artifacts](../results/smolvlm.md). The three
SmolVLM deployment models achieved 92.72%, 91.58%, and 93.76% validation action
accuracy versus ViT's 93.76%. Their mean fresh-seed completion was 22.8% versus
ViT's 23.0%; the primary paired completion interval includes zero improvement.

Zero-shot evaluation is skipped. The implementation now lives in
`python/clean_room_env/learning/smolvlm.py` and
`smolvlm_train.py`, with the shared `evaluate.py` supporting both controllers.
See [run instructions](smolvlm.md).

The experiment uses physical GPUs **0–3 only**, the existing 240 training / 60
validation episode split, and three LoRA training seeds. Candidate checkpoints are
selected on validation rollouts. Each selected adapter and the existing ViT are
evaluated on the same 200 fresh seeds (200000–200199), fixed before selection.
The primary comparison uses SmolVLM training seed 42; the other seeds measure
training variability. No offline test split exists in the current dataset.

SmolVLM uses four separately processed 512×512 images without image splitting;
ViT uses its existing 256×256 composite. Frozen vision/projector features are
cached during training and checked against the full multimodal forward pass.
The design rationale below reflects this supervised comparison.

## Goal and scope

Compare a task-fine-tuned `HuggingFaceTB/SmolVLM-256M-Instruct` checkpoint with
the ViT on camera-only room cleaning. Reuse the expert episodes,
action labels, and train/validation episode splits from the ViT experiment.
No reinforcement learning, GRPO, or reward model is required.

This document is a separate plan alongside `docs/exp/imitation-plan.md`; it does not replace the
ViT plan. Implementation belongs in ``. The shared collector,
SmolVLM training adapter, and learned-policy evaluator are implemented.

## Inputs and outputs

At every decision, provide the last four robot-camera frames, oldest to newest.
SmolVLM supports interleaved text and multiple images. Start with four separate
images in a single user message, with explicit frame-order labels:

```text
Fixed task instruction and allowed-action definitions
Frame 1 (oldest): <image t-3>
Frame 2:          <image t-2>
Frame 3:          <image t-1>
Frame 4 (current):<image t>
Return exactly one next action.
```

Use its official processor and chat template for image placeholders, preprocessing,
and text tokenization. Pass the four RGB images in the same order as their message
placeholders. Pin compatible package versions after a multi-image inference smoke
test; do not assume that a text-only language-model example handles these inputs.
Ensure neither image tokens nor target action tokens are accidentally truncated.

Only the robot frames are dynamic inputs. Do not provide coordinates, object lists,
carrying flags, progress, rejection reasons, debug state, or global camera images.
Repeat the initial frame to fill missing history and clear the buffer on reset.
Use the same four-frame timing as the ViT. Do not carry earlier chat turns between
decisions: both baselines should receive only the agreed four-frame history.

Output one short action string, mapped deterministically to an existing action
payload. Use a stable vocabulary for all 13 actions:

```text
MOVE_NORTH, MOVE_EAST, MOVE_SOUTH, MOVE_WEST,
TURN_LEFT, TURN_RIGHT, PICKUP, DROP,
OPEN_TOP_LEFT, OPEN_TOP_RIGHT, OPEN_MIDDLE, OPEN_BOTTOM, CLOSE_DRAWER
```

Do not request explanations, reasoning traces, or multi-action plans.

## Fixed prompt

Use the same SmolVLM prompt for training, validation, and final evaluation.
Describe the task as sorting clothes into their designated drawers, with all
drawers closed at completion. Include the simulator's static category mapping:

- Headwear -> top-left drawer.
- Innerwear -> top-right drawer.
- Tops -> middle drawer.
- Bottoms -> bottom drawer.

Explain the allowed actions accurately: movement is in world-cardinal grid
directions and does not turn the robot; turning changes heading; pickup uses the
simulator's interaction rules; opening/dropping/closing drawers requires the
appropriate location. Describe these rules from the implementation rather than
assuming human interpretations of action names.

These static rules are shared task instructions, not privileged episode data.
World-cardinal actions may be difficult to infer from a short visual history;
record this as a possible failure source rather than adding hidden heading data.
If changing the environment to egocentric actions later, apply that change equally
to all methods and regenerate compatible labels.

## Step 1: prepare the shared dataset

Use the real expert (`src/sim/traces.ts`), not the random-drawer simple agent.
Capture the current robot frame before executing its expert action. Store frames
once and construct four-frame examples in a shared loader.

Split whole episodes by seed before making examples. Use the same split manifest
as the ViT so no frames or overlapping windows from one episode cross splits.
Keep hidden state, if retained for debugging, outside the model feature loader.

The expert can use simulator state to generate labels. However, labels based on
unseen objects may be impossible to predict from these four frames. Inspect examples
and begin with short, observable tasks. More pretraining does not remove this
observability limitation.

## Step 2: verify multimodal processing and action decoding

Load the pinned pretrained checkpoint and verify the official four-image processor,
chronological image order, target tokens, and frozen-feature cache against a full
multimodal forward pass. Do not run or report a zero-shot performance evaluation.

For the primary controller comparison, constrain decoding to the 13 action strings
using token-prefix constraints or an equivalent finite-choice scorer. This restricts
format only: do not mask actions using hidden state or simulator legality checks.
An action that is syntactically valid may still be rejected by the simulator.

If measuring unconstrained output formatting separately, report invalid-output
frequency and define its handling explicitly. Do not silently repair action meaning
or let parse failures create an unbounded rollout loop.

Constrained decoding is shared by offline action validation and trained-policy
rollouts. It does not supply missing visual information or simulator knowledge.

## Step 3: supervised task fine-tuning

Format each dataset example as:

```text
User: fixed instruction + four labeled robot images
Assistant: expert next-action string
```

Train with next-token cross-entropy on the assistant action response and end token.
Mask the user prompt, image placeholders, padding, and other input-only tokens in
the labels. Reuse the checkpoint's normal tokenizer; action strings may consist of
multiple tokens, so train and decode complete strings rather than assuming each is
one token.

Start with LoRA on supported language-decoder linear layers, keeping the vision
encoder frozen. Verify the architecture's actual module names, trainable parameter
count, and gradient flow. If this underfits visual recognition, consider unfreezing
the multimodal projector or additional vision layers as a separate experiment.
Use a supported mixed precision, small batches with gradient accumulation, and
checkpointing if needed. Measure actual memory usage with four images; single-image
inference memory claims do not establish fine-tuning memory requirements.

Before a full run:

1. Inspect one processed example and decode its unmasked target labels.
2. Confirm the four images appear in the intended chronological order.
3. Overfit a tiny training subset as a pipeline check.
4. Run a short autonomous validation episode with the trained adapter.

Then train on the complete training split. Choose hyperparameters and checkpoints
using validation data and rollouts, and reserve the test set for final comparisons.
Save model/adapter, processor, base checkpoint revision, package versions, prompt,
action mapping, split manifest, training config, and random seed.

## Step 4: shared headless rollout evaluation

Use the existing headless Playwright environment and a common policy interface:

```text
reset -> capture robot view -> update four-frame history
      -> preprocess -> infer one action -> execute -> repeat
```

Offline SFT does not need the simulator running. Dataset collection and closed-loop
evaluation do. Headless WebGL capture must first be verified on the server, as
described in the main README.

Use identical episode seeds, step limits, and task rules for ViT versus fine-tuned
SmolVLM. Each policy keeps its training-time preprocessing, and SmolVLM keeps its
fixed prompt and output constraints. The evaluator may
use hidden state to score completion and terminate successful episodes; none of
that state enters the policy. Start with deterministic action decoding.

Compare:

| Method | Training | Visual input |
| --- | --- | --- |
| ViT | Expert action classification | Four frames stitched into a 2x2 image |
| SmolVLM fine-tuned | Expert action SFT | Same four separate robot images |

To isolate image packaging when comparing architectures, optionally repeat
SmolVLM using the ViT's same 2x2 composite. Report processor resize/crop
settings and effective resolution; four separate images may use more visual tokens
and compute. The current experiment compares these configured systems rather than
isolating architecture alone.

Report task completion rate, correctly stored garments, steps per successful
episode, rejected-action fraction, and inference latency on specified hardware.
Include held-out action accuracy/confusion and representative rollout videos.
Use uncertainty estimates and multiple fine-tuning seeds when practical. Do not
equate next-action accuracy with autonomous task success.

## Intended outcome

Determine whether a task-fine-tuned compact pretrained VLM outperforms the ViT,
and how their success/data/compute tradeoffs compare.
With a fixed instruction, this tests visual control adaptation; it does not by
itself demonstrate generalization to different language goals.

## References

- Model card and multi-image interface:
  https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct
- Official fine-tuning example linked from the model card:
  https://github.com/huggingface/smollm/blob/main/vision/finetuning/Smol_VLM_FT.ipynb
- Supervised fine-tuning tooling:
  https://huggingface.co/docs/trl/sft_trainer
