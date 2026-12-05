# Simulation Contract

## State model

The following TypeScript shape is normative at the semantic level; exact readonly annotations and
helper types may vary during implementation.

```ts
type Direction = 'north' | 'east' | 'south' | 'west';
type GarmentCategory = 'headwear' | 'innerwear' | 'tops' | 'bottoms';
type DrawerId = 'top_left' | 'top_right' | 'middle' | 'bottom';
type SurfaceId = 'bed' | 'couch';

type ItemLocation =
  | { kind: 'floor'; cell: Cell }
  | { kind: 'surface'; surface: SurfaceId; slot: string; pickupCell: Cell }
  | { kind: 'held' }
  | { kind: 'drawer'; drawer: DrawerId };

interface Cell { x: number; z: number }

interface GarmentState {
  id: string;
  category: GarmentCategory;
  variant: string;
  appearance: { colorId: string; color: string; rotationQuarterTurns: 0 | 1 | 2 | 3 };
  location: ItemLocation;
}

interface DrawerState {
  id: DrawerId;
  open: boolean;
  contents: string[]; // garment IDs, insertion order
}

interface GroundTruth {
  step: number;
  seed: number;
  rng: number;
  layout: { id: string; version: number };
  robot: {
    cell: Cell;
    heading: Direction;
    heldItemId: string | null;
  };
  garments: Record<string, GarmentState>;
  drawers: Record<DrawerId, DrawerState>;
}
```

Derived data such as walkability, dresser access cells, correct item count, and completion should
not be duplicated into mutable ground truth. It comes from the layout or pure selectors.

## Category mapping

```ts
const DRAWER_FOR_CATEGORY = {
  headwear: 'top_left',
  innerwear: 'top_right',
  tops: 'middle',
  bottoms: 'bottom',
} as const;
```

This is the one canonical mapping used by task predicates, scene labels, debug UI, and tests.

## Action schema

There are ten semantic controls: four move choices, two in-place turns, plus pickup, drop, open,
and close.

```ts
type Action =
  | { type: 'move'; direction: Direction }
  | { type: 'turn'; direction: 'left' | 'right' }
  | { type: 'pickup' }
  | { type: 'drop' }
  | { type: 'open_drawer'; drawer: DrawerId }
  | { type: 'close_drawer' };
```

`open_drawer` carries a drawer identifier because four vertically arranged compartments share one
floor interaction zone. This keeps the world action explicit for Python while the browser can use
number keys to choose the argument.

`turn` uses `left` / `right` relative to the current heading, not world directions. Python submits
the same JSON as the browser:

```py
env.step({"type": "turn", "direction": "left"})
env.step({"type": "turn", "direction": "right"})
```

For algorithms requiring a flat discrete action space, the Python package may expose this stable
enumeration without changing the browser schema:

```text
0 move_north       4 turn_left           8 open_top_left
1 move_east        5 turn_right          9 open_top_right
2 move_south       6 pickup             10 open_middle
3 move_west        7 drop               11 open_bottom
                                    12 close_drawer
```

## Outcomes and rejection reasons

Every `act()` call is logged and increments `step`, including rejected calls. Rejection does not
otherwise mutate state.

```ts
type RejectionReason =
  | 'out_of_bounds'
  | 'cell_blocked'
  | 'already_carrying'
  | 'nothing_to_pick_up'
  | 'not_carrying'
  | 'floor_cell_occupied'
  | 'not_at_dresser'
  | 'drawer_already_open'
  | 'another_drawer_open'
  | 'no_drawer_open';

interface ActionOutcome {
  step: number;          // step before this action was applied
  action: Action;
  status: 'accepted' | 'rejected';
  reason?: RejectionReason;
  sorted: boolean;
  complete: boolean;
}
```

Rejected actions are not task faults. There are no terminal hazards in the MVP.

## Transition rules

### Move

1. Convert the direction to a unit delta.
2. Reject `out_of_bounds` if the destination is outside the layout grid.
3. Reject `cell_blocked` if the destination is in any furniture footprint or other configured
   static obstacle.
4. Otherwise update the robot cell. Leave `robot.heading` unchanged. Garments do not block
   movement.

The robot may move while carrying an item and may leave a drawer open. Open drawers do not alter
grid occupancy in the MVP. Out-of-bounds and blocked moves leave both cell and heading unchanged.
Strafing past furniture does not rotate the robot; use `turn` to change facing.

### Turn

1. Keep `robot.cell` unchanged.
2. Rotate `robot.heading` by exactly 90°: `left` is counter-clockwise (`north → west → south →
   east`), `right` is clockwise (`north → east → south → west`).
3. Accept the action. Turns are never rejected by furniture, walls, occupancy, or interaction
   context.

A turn consumes one environment step, is appended to the action log, and immediately updates the
egocentric camera on the next binding/render. Pickup reach is heading-dependent: the target is the
cell directly in front of the robot. Drop, open, and close remain position-based in this version.

### Pickup

1. Reject `already_carrying` if `heldItemId` is non-null.
2. Resolve the context item from the front cell using the priority in `world-and-rendering.md`.
3. Reject `nothing_to_pick_up` if none exists.
4. Remove the item from its previous location, set its location to `held`, and set
   `robot.heldItemId`.

If picking from a drawer, remove the final ID in its `contents` array. This is a deliberate stack
rule and provides deterministic recovery from mistakes.

### Drop

1. Reject `not_carrying` if `heldItemId` is null.
2. If the robot is in the dresser access zone and a drawer is open, append the held item to that
   drawer and set its location accordingly.
3. Otherwise reject `floor_cell_occupied` if another garment is already on the robot cell.
4. Otherwise place the garment on that floor cell.
5. Clear `heldItemId` after a successful drop.

Dropping into the wrong drawer is accepted. It produces an incomplete but recoverable state.

### Open drawer

1. Reject `not_at_dresser` unless the robot is in a configured dresser access cell.
2. Reject `drawer_already_open` if the requested drawer is open.
3. Reject `another_drawer_open` if any other drawer is open.
4. Otherwise set the requested drawer's `open` flag.

### Close drawer

1. Reject `not_at_dresser` unless the robot is in the dresser access zone.
2. Reject `no_drawer_open` if all drawers are closed.
3. Otherwise close the single open drawer.

## State invariants

Validate after initial-state construction in development and cover with property-style tests:

- Robot cell is in bounds and walkable.
- Robot heading is one of the four cardinal directions.
- Exactly zero or one drawer is open.
- Every garment ID appears exactly once across `garments`, drawer content arrays, and held state.
- `heldItemId` is null iff no garment location is `held`.
- Drawer arrays contain no duplicate or unknown IDs.
- A garment with drawer location appears in exactly that drawer's content array.
- No two floor garments occupy the same cell.
- All surface slots and pickup cells exist in the selected layout.
- PRNG-generated starts are solvable: every initial garment is reachable and the dresser access
  zone lies in the same connected walkable component as the robot.

## Reset and randomization

`initialState(seed, layout)` uses a carried PRNG cursor, such as Mulberry32, rather than ambient
`Math.random()`.

For the default layout:

- Keep furniture fixed.
- Sample the robot from configured free start candidates.
- Initialize heading from the versioned layout/scenario; the baseline default is `north`.
- Place eight garment instances (two per category) across configured floor and furniture surface
  slots. Variant and fill color are sampled from the clothing catalog; the same variant+color pair
  never appears twice in one episode.
- Guarantee no garment begins in a drawer for the baseline task.
- Randomize cosmetic rotation plus catalog variant and color.

Future curricula may add misplaced starting garments, variable counts, alternate layouts, or open
drawers. Those require an explicit scenario ID/version so benchmark episodes remain comparable.

`reset(seed)` clears the action log and reconstructs state. The same `(layout id, layout version,
seed, scenario id)` tuple must produce the same initial digest.

## Selectors and task predicates

```ts
isCorrectlyStored(item, state): boolean
correctCount(state): number
isSorted(state): boolean
isComplete(state): boolean
```

- `isCorrectlyStored`: item location is `drawer` and the drawer equals
  `DRAWER_FOR_CATEGORY[item.category]`.
- `isSorted`: all garments are correctly stored and `heldItemId` is null.
- `isComplete`: `isSorted` and all drawers are closed.

Suggested progress object:

```ts
{
  correct: number;
  total: number;
  loose: number;       // floor, surface, or held
  misplaced: number;   // inside an incorrect drawer
  sorted: boolean;
  complete: boolean;
}
```

## Episode budget

The simulation reports but does not enforce a default action budget of `300` calls. The Python
environment returns `truncated: true` at the budget; the browser remains interactive. Keeping the
budget in the harness avoids confusing task rules with evaluation policy.

## Deterministic digest and replay

The episode stores an append-only `ActionOutcome[]`. A stable digest uses sorted JSON keys and a
documented float policy (there should be no continuous state in the MVP). It covers all ground
truth except cosmetic render-only animation state.

A replay consists of layout/scenario versions, seed, and ordered actions. Replaying it in Node and
in the browser must yield the same outcomes, progress values, and final digest.
