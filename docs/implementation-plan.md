# Implementation Plan and Acceptance Criteria

## Proposed repository layout

```text
clean-room-env/
├── README.md
├── package.json
├── package-lock.json
├── tsconfig.json
├── vite.config.ts
├── docs/
│   ├── overview.md
│   ├── world-and-rendering.md
│   ├── simulation-contract.md
│   ├── browser-python-api.md
│   └── implementation-plan.md
├── src/
│   ├── index.html
│   ├── main.ts
│   ├── style.css
│   ├── config.ts
│   ├── layout/
│   │   ├── types.ts
│   │   ├── default.ts
│   │   └── validate.ts
│   ├── sim/
│   │   ├── actions.ts
│   │   ├── state.ts
│   │   ├── reducer.ts
│   │   ├── selectors.ts
│   │   ├── episode.ts
│   │   └── traces.ts
│   ├── scene/
│   │   ├── environment.ts
│   │   ├── cameras.ts
│   │   ├── room.ts
│   │   ├── furniture.ts
│   │   ├── garments.ts
│   │   ├── robot.ts
│   │   ├── materials.ts
│   │   └── bindings.ts
│   ├── input/
│   │   └── keyboard.ts
│   ├── capture/
│   │   └── frame.ts
│   └── ui/
│       ├── hud.ts
│       └── debugPanel.ts
├── tools/
│   ├── shoot.mjs
│   └── nominal.mjs
└── python/
    ├── pyproject.toml
    ├── uv.lock
    ├── clean_room_env/
    │   ├── __init__.py
    │   ├── actions.py
    │   ├── browser.py
    │   ├── env.py
    │   └── demo.py
    └── tests/
        └── test_integration.py
```

The web toolchain should initially mirror the known-good reference project: Vite, TypeScript,
Three.js, Vitest, `src/` as Vite root, and `dist/` as build output. Pin versions in the lockfile.

## Phase 1 — Pure grid environment

Implement without Three.js first:

- layout types, default layout, and validation;
- seeded start-state construction;
- closed action and outcome unions;
- reducer transitions and rejection reasons;
- category-to-drawer mapping;
- progress and completion selectors;
- episode log, reset, and stable digest;
- nominal and counterexample traces.

### Exit criteria

- All unit tests run in Node with no DOM.
- A scripted nominal trace completes all seeded fixtures.
- Wrong-drawer traces remain incomplete and can be recovered.
- Same seed/actions produce the same outcomes and digest.
- An architectural test proves no file under `src/sim/` imports `three` or references DOM globals.

## Phase 2 — Three.js room and state bindings

Implement the fixed overview camera, egocentric robot camera, primitive furniture, garments, robot,
environment lighting, two renderers, and one-way bindings.

Use stable names for all stateful scene nodes. Resolve nodes once when creating bindings, capture
rest transforms, and update from read-only state. Do not query bounding boxes or mesh positions from
the reducer.

### Exit criteria

- The whole room, robot, bed, couch, and dresser access zone are visible at common desktop sizes.
- The robot view follows its cell and cardinal heading and does not clip through the robot body.
- A successful movement translates the robot without changing heading; only `turn` yaws the robot
  camera.
- Overview and robot canvases show the same authoritative world state simultaneously.
- All four drawers have the correct topology and labels.
- Opening/closing each drawer produces an unambiguous visual change.
- Every garment category is distinguishable by shape and color.
- Held, floor, surface, correctly stored, and incorrectly stored garments have visible bindings.
- A render after each action shows the authoritative post-action state immediately.
- Room layout is built from layout data rather than duplicated coordinates.

## Phase 3 — Browser control and capture

Expose `window.sim`, add keyboard input, HUD, debug panel, reset controls, resize handling, and
canvas capture.

### Exit criteria

- Arrow keys move the robot exactly one cell per keydown without changing heading; OS key repeat
  may send additional discrete actions but no frame-time integration is used.
- `Q` and `E` are the only keys that change heading (`turn` left/right without translating).
- `P/Space`, `D`, `1..4 + O`, and `C` route through `sim.act()`.
- Text-entry focus suppresses shortcuts.
- A rejected move changes only `step` and the append-only log.
- `captureFrame()` works in a background/headless tab by forcing a render on demand.
- `captureRobotFrame()` and `captureOverviewFrame()` independently return clean images from their
  corresponding canvases.
- Opening the privileged debug panel or changing DOM pane labels cannot change the bytes returned
  by either capture for the same state and render size.

## Phase 4 — Python controller

Implement the Playwright bridge, strict action validation, observation decoding, async environment,
sync adapter, action enumeration, and a small runner.

### Exit criteria

- Python can launch Chromium, wait for the page, disable keyboard input, reset a seed, submit every
  action variant, capture either RGB view, and close cleanly.
- Python and browser report matching outcomes, progress, and digests.
- A Python integration test completes at least one seeded episode with an oracle planner.
- Rejected actions and the step budget produce the documented Gym-style fields.
- RGB mode does not include ground truth in its observation or `info` object.

## Required automated tests

### Reducer and invariants

- movement succeeds on free cells;
- all four walls/out-of-bounds directions reject;
- every furniture footprint blocks movement;
- movement while carrying succeeds;
- `turn` left/right rotates heading by 90° without changing cell and is never rejected;
- pickup/drop carrying preconditions reject correctly;
- floor drop collision rejects without losing the held item;
- each drawer can be selected and opened from the access zone;
- drawer actions reject away from the access zone;
- a second open drawer rejects;
- close with no open drawer rejects;
- each garment category counts as correct only in its assigned drawer;
- wrong drawer placement is accepted but not counted correct;
- last-in-first-out drawer pickup permits recovery;
- completion requires empty hands and closed drawers;
- garment conservation holds across randomized action traces.

### Reset, replay, and layout

- same seed/layout/scenario gives the same initial digest;
- different test seeds produce at least two different valid garment placements;
- every generated episode is solvable by the oracle planner;
- layout validator detects overlaps, disconnected paths, blocked starts, and unreachable surface
  pickup slots;
- Node replay matches browser replay.

### UI and rendering

- every named bound mesh exists;
- visual binding is idempotent for the same state;
- robot camera transform is a pure mapping from robot cell and heading (plus dresser inspect);
- overview and robot renderers stay synchronized after each action;
- keyboard mappings emit the expected exact action JSON;
- both capture dimensions and MIME types are stable;
- HUD/debug DOM and pane labels are absent from both canvas captures;
- resize preserves a view of all required room landmarks.

### Python

- dict and integer action forms map identically;
- malformed Python actions fail before browser evaluation;
- reset and step result shapes match the contract;
- configured camera selects reset/step observations without changing state;
- capturing the non-selected camera consumes no step and leaves the digest unchanged;
- completion sets `terminated` once and never also sets `truncated`;
- budget exhaustion sets `truncated` when incomplete;
- browser resources close even when an action raises.

## Manual acceptance walkthrough

1. Load seed `0`; verify all furniture, eight garments, and the robot are visible.
2. Verify the overview and robot feeds are visible simultaneously and labelled correctly.
3. Move with the arrow keys and verify the robot camera heading stays put while the body translates.
4. Walk into the bed and confirm a blocked outcome changes neither position nor heading.
5. Press `Q` and `E` and confirm the robot camera yaws 90° while the cell stays put.
6. Pick up a garment from the floor, carry it across the room, and drop it elsewhere.
7. Pick up a garment from a bed and a couch interaction cell.
8. Walk to the dresser access zone, select each drawer, open it, and close it.
9. Put one garment in the wrong drawer, close it, and verify progress reports one misplaced item.
10. Reopen that drawer, retrieve the garment, and move it to the correct drawer.
11. Sort all eight garments, close the final drawer, and verify completion in both views.
12. Reset seed `0` and confirm the exact initial scene and digest return.
13. Capture each camera from Python and verify both match the browser canvases without changing the
    step or digest.
14. Run the same short action sequence from Python and verify matching outcomes and final digest.

## Definition of done for the MVP

The first milestone is done when a new developer can clone the repository, run the documented npm
and Python setup, finish an episode manually without opening the debug panel, and run a Python
oracle episode headlessly with deterministic results.

The room need not be photorealistic. It does need to be visually legible, procedurally complete,
resettable, and controlled through one shared action contract.

## Later extensions that should remain compatible

- Alternate data-defined room layouts.
- Variable garment counts and starting misplacements.
- Gymnasium registration as an optional dependency.
- A path-planning baseline and benchmark recorder.
- Mild visual domain randomization that does not alter ground truth.
- Mouse/touch controls that still emit the same actions.
- Imported GLTF furniture replacing primitives while preserving bound node names.
- Additional rooms or laundry destinations behind a versioned scenario contract.

Avoid adding continuous physics or raycast-based interaction until a concrete task requires it;
either would create a second, renderer-dependent notion of state and weaken deterministic replay.
