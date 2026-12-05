# Simple Agent

A small Python policy layer on top of `CleanRoomEnv`. It does not talk to the reducer or meshes
directly. It only chooses the next action; the existing environment still owns reset, step,
rejection, and rendering.

This is a first agent, not a task-solving baseline. Random drawer choice means it will usually
not complete the episode.

## Layout

```text
python/agent/
  basic_agent.py     # base class / empty template
  simple_agent.py    # naive wander + stash
```

Keep this outside `clean_room_env/` so example policies stay separate from the Gym-style wrapper.

## BasicAgent

`BasicAgent` is a template: one episode loop, empty hooks for a later policy to fill in.

- `run_episode(env, seed)` — reset, then `step` until terminate / truncate / the agent returns no action
- `on_reset` — clear local memory
- `select_action` — one JSON action, or `None` to stop
- `explore_action` — hands empty
- `store_action` — carrying an item
- `on_step` — optional bookkeeping from `info["outcome"]`

Default `select_action`: if carrying, store; otherwise explore. A later agent replaces those two
hooks (vision search, correct category mapping, learned actions) without changing the loop.

## SimpleAgent

A naive finite-state walker with a hardcoded copy of the default bedroom:

- Grid `12 x 10`
- Blocked furniture rectangles (bed, couch, dresser)
- One dresser access cell, e.g. `(9, 2)`

Behavior:

1. Patrol walkable cells in a fixed order (row by row), not a random walk.
2. At each cell, try `pickup` toward the current heading. On `nothing_to_pick_up`, `turn` right and
   try again until all four headings have been scanned, then advance.
3. If pickup is accepted, shortest-path to the hardcoded cabinet cell.
4. Open one of the four drawers at random, `drop`, `close_drawer`.
5. Resume the patrol until the step budget is exhausted.

It tracks cell, heading, and “am I holding?” from reset state and the last accepted outcomes. It
does not read privileged garment coordinates from `env.state()`, does not use RGB to find clothes,
and does not use the category-to-drawer mapping.

Floor, bed, and couch items are picked up from the cell in front of the robot. The agent therefore
scans headings on each patrol tile instead of assuming the occupied cell is the pickup target.
Pathing still uses world-relative cardinal `move`; facing is updated only by `turn`. Drop and
drawer open/close stay position-based: the agent does not turn to face the dresser before those
actions.

## Visualization

The agent does not ship a separate viewer. Watching a run means watching the same page the
environment already renders.

Python drives the sim through Playwright Chromium, which loads `http://localhost:5173`. Vite must
already be serving that page (`npm run dev`). Playwright then calls `window.sim.act(...)` on that
tab. Keyboard control is disposed on connect so a watched run is not fighting a second writer.

| Mode | What you see |
|---|---|
| `headless=True` (env default) | No window. Canvases still render so Python can capture RGB. |
| `headless=False` | A Chromium window opens on the live page: overview camera, robot camera, HUD, debug panel. Each accepted action updates the scene before the next step returns. |

For a demo, SimpleAgent should use `headless=False` so the Chromium window is the visualization.
That is a Playwright-owned browser, not a tab attached to whatever Chrome you already had open.

The run can look instantaneous: there is no animation clock in the MVP, and Python will step as
fast as the renderer returns. A short delay between steps is a demo convenience, not part of the
simulation contract. Closing the window ends the Playwright session; it does not pause a policy
that is still looping.

## Run

Vite must already be serving the page:

```bash
npm run dev
```

Then, in another terminal:

```bash
cd python
uv run python -m agent.simple_agent
```

That opens a Playwright Chromium window (`headless=False`) and steps with a short delay so the
run is watchable. Pass `--headless` to hide the window, `--seed`, `--delay`, or `--max-steps` to
change those defaults.
