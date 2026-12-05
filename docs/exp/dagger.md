# Single-seed ViT DAgger experiment

Run commands from the repository root. Source `tools/learning-env.sh` first.
The runtime directory defaults to `./runtime`; to reuse existing sibling artifacts,
set `export CLEAN_ROOM_RUNTIME="$(cd ../runtime && pwd)"` before sourcing it.


This run uses one training seed (42), initialized from
`$CLEAN_ROOM_RUNTIME/runs/vit-tiny/epoch-040.pt`. The 5.5M-parameter ViT, 13-action classifier,
four-frame 256×256 composite, camera timing, and one-garment simulator are unchanged.
GPU 0 handles training/collection inference. Validation and final evaluation can
use the GPUs in `CLEAN_ROOM_EXPERIMENT_GPUS` (defaulting to
`CUDA_VISIBLE_DEVICES`, or GPU 0). The recorded experiment used GPUs 0–3.

Run from the repository root with the existing simulator on port 5173:

```bash
source tools/learning-env.sh
export CUDA_VISIBLE_DEVICES=0
export CLEAN_ROOM_EXPERIMENT_GPUS=0,1,2,3
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
"$CLEAN_ROOM_RUNTIME/venv/bin/python" -m pytest python/tests/test_dagger.py python/tests/test_learning.py -q
"$CLEAN_ROOM_RUNTIME/venv/bin/python" tools/check-dagger-teacher.py \
  --output "$CLEAN_ROOM_RUNTIME/runs/dagger-seed42/teacher-recovery-cases.json"
"$CLEAN_ROOM_RUNTIME/venv/bin/python" -m clean_room_env.learning.dagger train \
  --checkpoint "$CLEAN_ROOM_RUNTIME/runs/vit-tiny/epoch-040.pt" \
  --output "$CLEAN_ROOM_RUNTIME/runs/dagger-seed42" --seed 42 \
  --queries 5000 --updates 1000 --envs 8 --final-seed-start 400000
```

Choose a fresh output directory for a new optimizer run. An existing config is
rejected to preserve prior results. Diagnostic preflights do not optimize the model.

## Collection and teacher

Four rounds use expert execution probabilities 0.8, 0.5, 0.2, and 0.0. Each round
queries the expert at exactly 5,000 visited states, including states where the
student action executes. Histories contain the actual executed trajectory and
reset at episode boundaries. Training scenes are sampled from the same fixed 240
training seeds used by imitation and PPO. Collection episodes stop at success or
256 executed actions; partial episodes remain labeled when the query budget ends.

The teacher is injected only into collection browser pages. No TypeScript simulator
source, camera geometry, or existing PPO page is changed. It uses privileged state
for supervision but restricts loose-garment target selection to garments visible
in the current or preceding three robot views. Visibility checks use camera
projection, minimum projected size at the student's resolution, and occlusion
raycasts. Hidden garment positions do not choose search directions. Search follows
a fixed itinerary of possible placement access cells and visual scans.

The teacher faces movement directions before moving, uses a central dresser
inspection pose, and looks at drawers before interacting. Occluded drawer
contents are inspected by a fixed pickup probe, independent of the hidden contents;
the held garment is then visible for sorting. Actual empty probes/deposits govern
closing, rather than incrementing teacher phases merely because labels were queried.
Wrong-drawer placement, carrying with the wrong drawer open, and closing after
correct storage have dedicated recovery checks. Sixteen training-only scenes
also check autonomous teacher execution before dataset collection.

This does not prove full observability. Static search phase and some rejected
interactions may remain ambiguous under a four-frame history. All query labels
are retained, and exact pixel-history contradictions are audited and reported.
The original demonstrations retain their original state-aware expert labels.

## Aggregation and optimization

Frames are padded/resized to the original 128×128 tile format and stored once by
pixel hash. Each recovery row explicitly identifies its four chronological frame
hashes and expert action. Student/executed actions, collection seed/episode/step,
and expert-intervention flags are saved for provenance; teacher diagnostics are
separate. Only image pixels enter the model.

Failed episodes, rejected-action states, and partial episodes are retained.
Repeated histories are grouped by their exact student input. Contradictory labels
become their empirical soft-target distribution. Each optimization batch samples
50% original histories and 50% aggregated recovery histories, uniformly over unique
histories within each pool. Thus long repeated-action loops do not dominate by
frequency, and contradictory labels are not silently discarded or arbitrarily
replaced. Audits report original, new, and combined conflict counts.

The model continues across rounds, with one AdamW optimizer maintained throughout:
LR 3e-5, weight decay 0.01, batch 128, 1,000 updates per round, bfloat16, gradient
norm clipping at 1.0. All four rounds collect from the latest student. Each saved
checkpoint retains the actor, optimizer, RNG state, preprocessing, split manifest,
action mapping, teacher hash, training metrics, and original validation accuracy.

## Selection and final evaluation

The frozen initial model and every round are evaluated student-only on all 60
validation scenes, with a 256-action cap. Select by completion, correctly stored
fraction, lower rejection fraction, then earlier checkpoint. The initial model is
eligible, preventing a worse adaptation from displacing it on validation evidence.
Neither the collection teacher nor any legality mask is present in evaluation.
For throughput, the validation evaluator distributes the original eight-scene
batches among four GPU workers without changing batch membership or scoring.
In the initial run, initial/round-1 validation used one worker; later validation
used this equivalent parallel schedule.

After selection, compare the chosen checkpoint and frozen initial ViT on the same
200 final seeds, **400000–400199**, shared with the separately planned PPO
continuation. These seeds are excluded from collection and selection. Four GPU
workers each evaluate 50 scenes, with eight independent browser environments per
worker. Each actor receives only its four camera frames. GT is used for stopping
and progress diagnostics; evaluation does not change the policy.

Results include completion with Wilson intervals, paired episode-bootstrap
differences and McNemar counts, pickup/storage/closure stages, rejected-action
fraction, successful-episode lengths, validation action confusion, and success/
failure videos. The original validation action labels come from the original
expert, whose movement/inspection convention differs from the new teacher, so
action accuracy is diagnostic and does not select the deployed controller.

Evaluation caches only decoding and stitching of exactly repeated camera images
within each episode. It still executes, captures and scores every action, and
clears history/cache on reset. Tests establish bitwise equality with uncached
preprocessing. This cache does not add policy memory or bypass inference.

Artifacts are under `$CLEAN_ROOM_RUNTIME/runs/dagger-seed42/`, with the main log at
`$CLEAN_ROOM_RUNTIME/logs/dagger-seed42.log`. This is one DAgger training seed. It omits the
matched-label ordinary-demonstration control at the user's request for one run,
so any improvement cannot isolate recovery data from the amount of extra data.
PPO has a different supervision/interaction budget and is an additional practical
comparison, rather than a budget-matched causal experiment.
