# Browser and Python APIs

## Browser API

The page exposes one handle after boot:

```ts
type CameraId = 'robot' | 'overview';

interface CleanRoomSim {
  scene: THREE.Scene;
  room: THREE.Group;
  input: { dispose(): void };

  act(action: Action): ActionOutcome;
  reset(seed?: number): void;
  observe(options?: { camera?: CameraId }): { frame: string; step: number; camera: CameraId };
  captureFrame(camera?: CameraId): string; // JPEG data URL; defaults to robot
  captureRobotFrame(): string;
  captureOverviewFrame(): string;

  task(): Progress;
  debugState(): Readonly<GroundTruth>;
  log(): readonly ActionOutcome[];
  digest(): string;
}

declare global {
  interface Window {
    sim: CleanRoomSim;
    captureFrame: () => string;
  }
}
```

`window.captureFrame` is retained as a convenience alias, following `sim-eng`.
It captures the robot view by default. Callers that want the privileged overview must request it
explicitly.

### Synchronous post-action rendering

`act()` must perform this sequence before returning:

1. Apply the pure reducer.
2. Replace episode state and append the outcome.
3. Apply state-to-mesh bindings.
4. Synchronize the egocentric camera from robot cell and heading.
5. Render both canvases once.

This makes `page.evaluate(() => window.sim.act(...))` followed immediately by `captureFrame()`
observe the new state without sleeps or animation-frame races. Cosmetic interpolation may begin
after the authoritative target frame is available, but deterministic automation should default to
snap rendering.

### Observation boundary

`observe({camera})` returns only the selected canvas JPEG, camera ID, and step. The default camera
is `robot`. `task()`, `debugState()`, `digest()`, and `log()` are privileged channels for the harness
and tests. The debug panel and pane labels are DOM around the canvases and are therefore
structurally excluded from all capture functions.

`captureRobotFrame()` and `captureOverviewFrame()` render on demand before encoding, so both work in
a throttled or background tab. They capture separate canvas elements, never a cropped screenshot of
the composite browser page.

## Python package

Place the Python controller in `python/`, with its own `pyproject.toml` and `uv.lock`. The minimal
dependencies are Python 3.11+, Playwright, NumPy, and Pillow.

The public wrapper follows the familiar Gymnasium step shape without requiring Gymnasium itself:

```py
from clean_room_env import CleanRoomEnv

env = CleanRoomEnv(
    url="http://localhost:5173",
    headless=True,
    observation_mode="rgb",  # "rgb", "state", or "rgb_state"
    camera="robot",          # "robot" or "overview"
    max_steps=300,
)

observation, info = env.reset(seed=7)
observation, reward, terminated, truncated, info = env.step(
    {"type": "move", "direction": "north"}
)
env.close()
```

An async `AsyncCleanRoomEnv` is the primary implementation. `CleanRoomEnv` may be a thin synchronous
adapter for scripts and notebooks.

### Required methods

```py
class AsyncCleanRoomEnv:
    async def start(self) -> None: ...
    async def reset(self, *, seed: int = 0) -> tuple[Observation, dict]: ...
    async def step(self, action: ActionLike) -> tuple[Observation, float, bool, bool, dict]: ...
    async def render(self, camera: str | None = None) -> np.ndarray: ...
    async def capture_robot(self) -> np.ndarray: ...
    async def capture_overview(self) -> np.ndarray: ...
    async def state(self) -> dict: ...             # privileged
    async def progress(self) -> dict: ...          # privileged/scoring
    async def close(self) -> None: ...

    async def move(self, direction: str): ...
    async def turn(self, direction: str): ...
    async def pickup(self): ...
    async def drop(self): ...
    async def open_drawer(self, drawer: str): ...
    async def close_drawer(self): ...
```

Convenience methods call `step()` and do not form a second control path.

The configured `camera` selects the observation returned by `reset()` and `step()`. `robot` is the
default. `render(camera=...)`, `capture_robot()`, and `capture_overview()` let a caller inspect the
other feed without changing simulation state or consuming a step.

### Browser ownership

The Python wrapper launches one Chromium browser and one page, navigates to the provided URL, waits
for `window.sim`, then calls `window.sim.input.dispose()` so accidental keyboard input cannot become
a second writer during a scripted run.

All actions cross the bridge as JSON and are submitted with `window.sim.act(action)`. The bridge
must not invoke internal reducer functions or mutate state directly.

### Observation modes

| Mode | Observation | Intended use |
|---|---|---|
| `rgb` | `uint8[H,W,3]` image from configured camera | visual policy and benchmark |
| `state` | JSON-compatible ground truth | oracle baseline, unit tests, symbolic policy |
| `rgb_state` | configured camera image plus state | development and representation experiments |

The selected mode is recorded in every episode record. Results from privileged state modes must not
be reported as visual-policy results.

The selected camera is also recorded. Robot-camera and overview-camera results are different
evaluation tracks and must not be aggregated as if they used the same observation. The robot view
is the primary visual-agent track; the overview view is a privileged ablation unless otherwise
declared.

Frame capture should preserve the renderer aspect ratio, strip the data-URL prefix, decode JPEG,
convert to RGB, and optionally downscale to a configured maximum dimension. It must not capture a
browser screenshot, because that would include the DOM HUD and debug panel.

### Step result

- `terminated` is true when the transition first reaches `complete`.
- `truncated` is true when `max_steps` is reached without completion.
- Default reward is `1.0` only on the transition from incomplete to complete, otherwise `0.0`.
- Rejected actions receive `0.0`; rejection is exposed in `info["outcome"]`.
- No additional shaped reward is built into the authoritative environment. Training code may wrap
  the environment and use progress deltas without changing benchmark semantics.

Recommended `info` fields:

```py
{
    "seed": 7,
    "camera": "robot",
    "step": 18,
    "digest": "...",
    "outcome": {"status": "accepted", "reason": None, "action": {...}},
    "progress": {
        "correct": 3,
        "total": 8,
        "loose": 5,
        "misplaced": 0,
        "sorted": False,
        "complete": False,
    },
}
```

Ground truth is not placed in `info` when `observation_mode="rgb"`; callers must explicitly opt
into `state` or `rgb_state`, or call the clearly privileged `state()` method.

## Python action validation

Validate JSON before it reaches the browser:

- reject unknown action types or extra keys;
- validate move directions against the four cardinals and turn directions against `left` / `right`;
- require `drawer` only for `open_drawer`;
- do not accept arbitrary JavaScript snippets as actions; and
- provide conversion to/from the stable integer enumeration in `simulation-contract.md`.

Browser-side TypeScript validation remains authoritative. Python validation improves error messages
but must not create behavior that differs from keyboard actions.

## Example scripted policy shape

The first integration test should use privileged state only to prove the bridge, not as an example
benchmark policy:

```py
async with AsyncCleanRoomEnv(observation_mode="state") as env:
    obs, info = await env.reset(seed=3)
    while not info["progress"]["complete"]:
        action = oracle.next_action(obs)
        obs, reward, terminated, truncated, info = await env.step(action)
        if terminated or truncated:
            break
```

The repository should also include a short non-oracle demo that sends a fixed few actions and saves
one returned RGB frame. It is a transport smoke test, not a task-solving baseline.

## Episode records

A Python runner may write JSONL with:

- environment and layout versions;
- seed, observation mode, and selected camera;
- initial and final digests;
- ordered action outcomes;
- per-step progress;
- termination/truncation reason; and
- optional relative frame paths.

Do not store base64 images inline in JSONL. Save frames separately only when requested.
