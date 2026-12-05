# CleanRoom Sim Environment

## Quick Start
```bash
npm run dev
uv run --directory python python -m agent.simple_agent
```

The `npm run dev` command will open browser tab at `http://localhost:5173` where you can control the robot with keyboard.
The `uv run --directory python python -m agent.simple_agent` command will run the simple agent in the Python API.

Refer to the `python/agent/simple_agent.py` file for the simple agent implementation.
You can modify the agent (or a copy of it) to implement your own robot control policy.

## Overview 
A browser-based Three.js grid environment in which a mobile robot cleans a bedroom by collecting
clothes and sorting them into the correct dresser drawers. The same simulation is controllable by
keyboard in a web page and through a Python API.

This repository should reuse the architectural choices that worked well in `sim-eng`:

- Vite + TypeScript + Three.js for the browser runtime.
- A pure, deterministic state machine under the renderer.
- One action path for keyboard users, JavaScript callers, and Python callers.
- One-way state-to-mesh bindings; rendered objects never become simulation state.
- Seeded resets, an append-only action log, stable state digests, and headless tests.
- Canvas-only RGB capture, with debug UI kept in a separate DOM layer.

It should not copy coffee-machine-specific camera controls, time simulation, faults, or task logic.
This environment is a discrete, turn-based navigation and sorting task.

## Specification index

1. [`docs/overview.md`](docs/overview.md) — goals, core loop, architecture, and scope.
2. [`docs/world-and-rendering.md`](docs/world-and-rendering.md) — room layout, furniture,
   garments, drawers, camera, and keyboard UX.
3. [`docs/clothing-assets.md`](docs/clothing-assets.md) — catalog of garment variants, colors,
   and robot-view silhouettes. [`docs/clothing-assets.html`](docs/clothing-assets.html) is a
   shape-only gallery of all 24 items.
4. [`docs/simulation-contract.md`](docs/simulation-contract.md) — ground-truth state, action
   semantics, rejections, reset rules, and success predicates.
5. [`docs/browser-python-api.md`](docs/browser-python-api.md) — `window.sim` and the Python
   `CleanRoomEnv` interface.
6. [`docs/implementation-plan.md`](docs/implementation-plan.md) — proposed source tree, build
   phases, tests, and acceptance criteria.

## Learning experiments

See [experiment guides and plans](docs/exp/README.md) and
[measured results](docs/results/README.md) for imitation learning, PPO, SmolVLM, and DAgger.

## Proposed defaults

These are implementation decisions, not facts supplied by the product brief. They are centralized
in layout/config data so they can be changed without rewriting the reducer:

- A `12 x 10` grid, with each cell rendered as `0.5 m x 0.5 m`.
- Two simultaneous browser views: a fixed elevated overview and an egocentric robot camera.
- Python captures either clean view explicitly; `robot` is the default visual-policy observation.
- Eight garments per default episode: two in each category.
- One carried garment at a time and at most one open drawer at a time.
- Primitive low-poly furniture and clothes for the first usable slice.
- A sparse task reward in Python: `1.0` only on the transition to complete, otherwise `0.0`.

The exact room arrangement was not specified. The proposed deterministic layout is documented in
`world-and-rendering.md`, and the design makes layouts data-driven so a later arrangement can be
substituted without changing simulation logic.

## Intended developer workflow

Once implemented:

```bash
npm install
npm run dev                 # interactive page at http://localhost:5173
npm test                    # pure reducer and contract tests
npm run build               # typecheck + production bundle

cd python
uv sync
uv run playwright install chromium
uv run python -m clean_room_env.demo
```

The Python controller assumes the Vite page is already running for the MVP. A later convenience
launcher may own the web server process, but that is not part of the simulation contract.
