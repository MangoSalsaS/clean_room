# Clean Room Environment — Overview

## Goal

Build a small, resettable environment where a robot moves through a furnished room, collects loose
clothing, and sorts every garment into its assigned dresser drawer.

The environment has two equal entry points:

1. A human can operate it in a browser with the arrow keys and a few action shortcuts while seeing
   both the whole-room overview and the robot's egocentric view.
2. A Python program can reset it, submit the same actions, capture either camera, and determine
   whether the task is complete.

The browser is the renderer and runtime host. It is not the source of physical truth. The source of
truth is a pure TypeScript state machine that can also be tested headlessly.

## Task definition

Four garment categories map to four drawer compartments:

| Garment category | Examples | Required drawer |
|---|---|---|
| `headwear` | cap, scarf | `top_left` |
| `innerwear` | underwear, undershirt | `top_right` |
| `tops` | T-shirt, blouse | `middle` |
| `bottoms` | pants, shorts | `bottom` |

The dresser therefore contains four independently represented drawers: two half-width drawers on
the top level, one full-width middle drawer, and one full-width bottom drawer.

An episode is complete only when:

- every garment is inside its required drawer;
- the robot is not carrying anything; and
- all drawers are closed.

Closing the drawers is part of cleaning, not merely presentation. A state in which every garment
is sorted but a drawer is open is reported as `sorted: true, complete: false`.

## Core interaction loop

```text
keyboard ─┐
          ├─> sim.act(action) -> pure reducer -> new ground truth -> scene bindings -> render
Python ───┘                                      │
                                                 ├─> robot RGB observation
                                                 ├─> overview RGB observation
                                                 └─> privileged debug/scoring state
```

Every state-changing input goes through `sim.act()`. Keyboard handlers must never move the robot or
drawer meshes directly. The Python bridge must never assign into `window.sim.debugState()` or a
mesh. This guarantees identical collision, pickup, sorting, rejection, and logging behavior across
manual and automated runs.

## Architecture invariants

### Pure simulation layer

Files under `src/sim/` may import config and layout data, but may not import `three`, access the DOM,
or reference `window`. A test should enforce this boundary.

The reducer is deterministic:

```text
nextState, outcome = applyAction(previousState, action)
```

There are no real-time mechanics in the MVP. One accepted or rejected command is one step. Render
animation may interpolate between states, but animation time never changes the result.

### One-way scene binding

`src/scene/bindings.ts` receives read-only ground truth and writes transforms, visibility, and
materials. It never reads mesh positions to decide whether a move or pickup is legal. Layout and
state determine legality.

### Separate observation and ground truth

The browser continuously shows two cameras into the same ground-truth scene:

- `robot`: an egocentric camera attached to the robot and facing its current heading, with a
  raised cabinet view on the dresser access tiles when turned toward the dresser; and
- `overview`: a fixed elevated three-quarter camera that shows the entire room.

`sim.observe({camera})` returns pixels from exactly one selected camera plus a step count. It does
not include garment locations, collision maps, drawer contents, or the correct category mapping as
structured data. The robot camera is the default observation for visual-policy evaluation. The
overview is a privileged navigation/debugging aid unless a benchmark explicitly declares otherwise.

`sim.debugState()` exists for tests, scripted policies, debugging, and scoring. Python observation
modes that include state are explicitly privileged and must not be used when evaluating a visual
policy.

### Reproducible episodes

`reset(seed)` recreates the same robot start, garment instances, garment locations, and appearance
variants for the same layout version and seed. The state includes the seed and PRNG cursor. A stable
digest makes cross-browser replays comparable.

## MVP scope

### In scope

- One room on a flat grid.
- A bed, couch, and four-compartment dresser.
- A dot or box robot with four-direction movement and in-place 90° turns.
- Pickup, drop, open-drawer, and close-drawer interactions.
- Clothes on the floor and on reachable bed/couch surface slots.
- Collision against walls and furniture footprints.
- A deterministic robot heading and egocentric camera.
- Simultaneous overview and robot-view canvases in the browser.
- Keyboard controls and a discoverable HUD.
- JavaScript browser API and Playwright-based Python API.
- Seeded reset, action log, state digest, completion predicate, RGB capture, and tests.
- A data-driven default layout that can be replaced later.

### Out of scope for the first slice

- Continuous physics, diagonal motion, path smoothing, arm kinematics, grasp poses, or navigation
  noise.
- Multiple carried items, baskets, laundry folding, doors, or other rooms.
- Free placement on arbitrary 3D surfaces.
- Photoreal assets, Blender as the runtime, or a physics engine.
- Multiple robots or simultaneous agents.
- Online services, a backend API server, or cloud deployment.
- Time-based hazards or irreversible failure states.

## Design principle for granularity

The environment models decisions that matter to the cleaning procedure and omits motions that do
not. Choosing a facing, choosing a move, choosing a drawer, picking up, dropping, opening, and
closing affect task success. Arm trajectories and exact garment folds do not, so they remain visual
animation only.
