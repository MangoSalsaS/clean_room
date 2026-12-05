# World and Rendering Specification

## Coordinate conventions

- Three.js units: `1 unit = 1 metre`.
- Grid cell: `0.5 m x 0.5 m`.
- `+Y`: up.
- `+X`: east/right in the plan view.
- `+Z`: south/down in the plan view.
- Grid coordinates are integer `{x, z}` pairs. The centre of cell `(x, z)` renders at
  `((x + 0.5) * CELL_SIZE, 0, (z + 0.5) * CELL_SIZE)` relative to the room's northwest corner.
- The navigation state is always an integer cell. Rendering may animate between cell centres, but
  collision and actions use the destination state, never the interpolated mesh position.

## Proposed default layout

The usable grid is `12 x 10` cells (`6 m x 5 m`). Walls sit outside the usable cells. The exact
layout was not supplied, so this arrangement is a replaceable default:

```text
                      NORTH / -Z
      x=0  1  2  3  4  5  6  7  8  9 10 11
z=0    .  B  B  B  B  .  .  .  .  .  .  .
z=1    .  B  B  B  B  .  .  .  .  A  D  .
z=2    .  B  B  B  B  .  .  .  .  A  D  .
z=3    .  .  .  .  .  .  .  .  .  A  D  .
z=4    .  .  .  .  .  .  .  .  .  A  D  .
z=5    .  .  .  .  .  .  R  .  .  .  .  .
z=6    .  .  .  .  .  .  .  .  .  .  .  .
z=7    .  .  C  C  C  C  C  .  .  .  .  .
z=8    .  .  C  C  C  C  C  .  .  .  .  .
z=9    .  .  .  .  .  .  .  .  .  .  .  .
                      SOUTH / +Z

B = bed footprint      C = couch footprint
D = dresser footprint  A = dresser access zone
R = default robot cell . = walkable floor
```

Furniture footprints are blocked. The dresser access zone is walkable. `open_drawer`,
`close_drawer`, and drawer drops succeed from that zone by position. Drawer pickup additionally
requires the robot to face a dresser footprint cell.

The room arrangement lives in `src/layout/default.ts`, not inside the scene builder or reducer. A
layout definition contains:

- `id` and integer `version`;
- grid width, depth, and cell size;
- robot start candidates;
- furniture type, transform, footprint cells, and interaction cells;
- garment floor cells and furniture surface slots;
- camera pose; and
- optional cosmetic palette.

The layout validator must reject overlapping furniture, blocked robot starts, out-of-bounds cells,
surface slots without a reachable pickup cell, bed slots that are not on a walkable outer edge,
floor garment slots with no cardinally adjacent walkable stand cell, disconnected walkable regions, and dresser access
zones that cannot reach the rest of the room.

## Furniture geometry

All MVP objects are built from Three.js primitives and grouped under stable, named nodes.

### Bed

- Low frame, mattress, headboard, two pillows, and a contrasting blanket.
- Footprint: cells `x=1..4, z=0..2` in the proposed layout, flush with the north wall.
- Garments on the bed spawn only on outer-edge mattress cells that have an adjacent walkable
  `pickupCell` (south, east, or west). The north edge against the wall is not a spawn edge.
- The robot does not enter the bed footprint.

### Couch

- Base, seat cushions, back cushions, and two armrests. The backrest sits on the south row.
- Footprint: cells `x=2..6, z=7..8`.
- Garments spawn only on the front (north) seat row `z=7`, each with a walkable `pickupCell` on
  `z=6` so the robot can stand in the room and face the seat. The back row `z=8` is not a spawn
  edge.

### Dresser

- Carcass against the east wall, front facing west into the room.
- Four drawer groups with stable names:
  - `drawer_top_left`
  - `drawer_top_right`
  - `drawer_middle`
  - `drawer_bottom`
- The two top drawers each occupy half the dresser width. Middle and bottom span the full width.
- Opening translates the selected drawer along its local forward axis. Closing returns it exactly to
  its captured rest pose.
- Only one drawer can be open at a time in the MVP.
- The open drawer is a visual protrusion only; it does not modify the navigation occupancy grid.
  The access zone is sized so this simplification does not visually intersect the robot.
- Drawer fronts carry scene-rendered labels or icons for their categories. These are part of the
  canvas observation, unlike the DOM HUD.

Drawer contents render as a flattened copy of each garment's silhouette (scale Y ~0.4) inside the
open drawer. An incorrectly sorted item keeps its own shape and fill so the mistake remains visible
and recoverable.

## Robot

The robot is deliberately abstract: a rounded box or short cylinder with a bright outline and a
soft shadow. It occupies one cell and has a cardinal heading in simulation state. Its four legal
movement directions are world north, east, south, and west.

The heading is independent of translation. Arrow-key / `move` actions change cell only; they do
not yaw the robot. `turn` is the only action that changes heading. Drop, open, close, and
rejected moves also leave heading unchanged. Pickup uses heading to choose the front cell but does
not rotate the robot. The default layout provides a deterministic initial
heading of `north`; alternate scenarios may configure another initial heading as part of their
versioned layout data.

Useful visual details:

- a top marker so the robot remains legible against the floor;
- a small carried-item tray or floating held garment above it;
- a target-cell highlight during optional movement interpolation; and
- a brief red pulse on rejection, driven from the last outcome but never fed back into state.

Pickup reach is the single grid cell directly in front of the robot (`robot.cell +
DIRECTION_DELTA[heading]`). Drop, open, and close stay position-based in this version: they still
use the occupied cell and dresser access zone, not facing. Keyboard and Python callers share that
split. Do not infer reach from the camera, meshes, or rendered visibility.

## Garments

The exact variant list, 10-color palette, and robot-view silhouette recipes live in
[`clothing-assets.md`](clothing-assets.md). This section only describes how garments occupy the
world.

The default episode has eight instances, two per category:

| ID prefix | Category | Example variants | Recommended visual language |
|---|---|---|---|
| `headwear_*` | `headwear` | cap, scarf | yellow; cap/scarf silhouette |
| `innerwear_*` | `innerwear` | underwear, undershirt | lavender; small folded shape |
| `tops_*` | `tops` | T-shirt, blouse | teal; T-shaped or folded-top mesh |
| `bottoms_*` | `bottoms` | pants, shorts | coral; two-leg or folded-bottom mesh |

Color is redundant with shape so the task does not depend on color alone. Garment instance identity
matters for deterministic logs, but completion depends on category.

An item's location is exactly one of:

- a floor cell;
- a named bed/couch surface slot with a declared pickup cell;
- held by the robot; or
- inside one drawer.

No garment may exist in two locations or disappear from all locations. A state invariant test must
enforce conservation of item IDs after every action in generated traces.

## Pickup and drop context

The keyboard actions have no cursor or raycast. The reducer resolves context deterministically:

### Pickup priority

Resolve the target from `frontCell = robot.cell + DIRECTION_DELTA[heading]`. The occupied cell is
never a pickup target.

1. If the robot is in the dresser access zone, `frontCell` is a dresser footprint cell, and a
   drawer is open and non-empty, remove the most recently inserted item from that drawer.
2. Otherwise pick up a floor garment on `frontCell`.
3. Otherwise pick up a surface garment whose configured `pickupCell` equals the robot cell and
   whose layout slot cell equals `frontCell`.
4. If multiple surface garments share that reachable slot, pick the lowest lexical item ID and show
   the remaining count in the HUD.

Pickup rejects if the robot already carries an item or no item is reachable under these rules. An
out-of-bounds or blocked `frontCell` is simply empty; it is not a separate rejection reason.

### Drop destination

1. If the robot is in the dresser access zone and one drawer is open, place the held garment into
   that drawer.
2. Otherwise place it on the robot's current floor cell.

Floor drop rejects if the cell already contains a garment. Drop rejects if the robot carries
nothing. The reducer does not silently choose a closed drawer.

These rules make a wrong sort recoverable: open the wrong drawer, pick up its most recently added
item, close it, open the correct drawer, and drop again.

## Cameras and scene

The browser shows both camera feeds at all times. They render the same `THREE.Scene` and the same
authoritative post-action state; only viewpoint and camera layers differ.

### Overview camera

The overview is a fixed elevated perspective camera. Recommended initial values for the proposed
`6 m x 5 m` room:

- perspective FoV around `42°`;
- camera near the southwest corner at approximately `(-0.5, 7.3, 8.4)` metres in world space, so
  the dresser is seen in three-quarter view (west front and south side);
- look target slightly east of room centre near floor height;
- near/far planes large enough to contain walls without clipping; and
- responsive distance adjustment on resize so the full room remains visible at common aspect
  ratios.

It must show the robot, all furniture, and the entire dresser access zone without panning. It is
intended for manual control, demonstrations, debugging, and privileged navigation baselines.

### Robot camera

The robot camera is egocentric and follows `state.robot.cell` and `state.robot.heading`, with one
layout exception at the dresser.

- Mount it at approximately `0.6–0.7 m` above the floor. This is a camera pose only: the robot
  mesh stays on the ground and is hidden from this camera so the feed never includes the chassis.
- Place it at the robot cell centre with a small forward offset to avoid clipping the body.
- Use a wide perspective FoV around `88–95°` so each heading covers more of the room.
- Aim mostly forward with a slight downward pitch, around `10–14°`, so nearby floor garments and
  furniture interaction areas remain visible.
- When the robot is on a dresser access tile **and** facing the cabinet (east in the default
  layout), switch to a raised inspection pose: about `1.6 m` high, pulled slightly back from the
  carcass, looking down at the dresser front so all four drawers fill the frame, similar to a
  person standing in that zone. Other headings on those tiles, and every other cell, keep the
  normal hallway camera.
- Map headings directly to world axes: north `-Z`, east `+X`, south `+Z`, west `-X`.
- Snap position and yaw to the new authoritative pose before an automated capture. Cosmetic camera
  interpolation may be shown only when it cannot change captured observations.
- Hide the robot body from this camera with Three.js layers to prevent self-occlusion. A small
  gripper/tray and held garment may be rendered in a dedicated first-person layer at the bottom of
  the frame.

Arrow keys translate one cell in world north, east, south, or west without changing facing. To
change heading, `Q` and `E` emit in-place `turn` actions. A blocked move still does not rotate the
robot.

### Browser composition

Use two distinct canvas elements and two `THREE.WebGLRenderer` instances sharing the scene:

- `#overview-scene`: the larger pane, approximately 60–65% of the desktop width;
- `#robot-scene`: the second pane, approximately 35–40%, labelled **Robot view**.

On narrow screens the panes stack vertically. Distinct canvases make each feed independently
capturable with `canvas.toDataURL()` and guarantee that Python never has to crop a composite browser
screenshot. DOM labels, borders, HUD, and debug panels sit outside both canvases and are absent from
either capture.

Both renderers use the same color-space, tone-mapping, and lighting conventions. Rendering two
small primitive views is acceptable for the MVP; if performance later requires a single renderer,
the public capture contract must remain unchanged through offscreen render targets.

Mouse orbit may be added to the overview later, but camera movement must not consume environment
steps. The robot camera is wholly derived from robot state (cell, heading, and the dresser inspect
  exception) and is never independently draggable.

Scene requirements:

- floor plane with subtle grid or tile cues;
- two or three walls, with the near wall omitted or cut away;
- hemisphere/ambient fill plus one shadow-casting directional key light;
- sRGB output, ACES tone mapping, capped device pixel ratio, and soft shadows, matching the
  rendering setup used successfully in `sim-eng`;
- no external model assets required for the first slice.

## Browser controls and HUD

| Key | Action |
|---|---|
| `←` | move west (no rotation) |
| `→` | move east (no rotation) |
| `↑` | move north (no rotation) |
| `↓` | move south (no rotation) |
| `Q` | rotate 90° left without moving |
| `E` | rotate 90° right without moving |
| `P` or `Space` | pick up context item |
| `D` | drop held item |
| `1` | select top-left drawer (`headwear`) |
| `2` | select top-right drawer (`innerwear`) |
| `3` | select middle drawer (`tops`) |
| `4` | select bottom drawer (`bottoms`) |
| `O` | open selected drawer |
| `C` | close the currently open drawer |
| `R` | reset the current seed |
| `N` | reset with the next seed |
| `G` | toggle privileged ground-truth panel |

Number-key drawer selection is UI state, not world state and not an environment step. Pressing `O`
emits `sim.act({type: 'open_drawer', drawer: selectedDrawer})`. All other world shortcuts also emit
exactly one action. Keys are ignored while a text input, textarea, select, or editable element has
focus.

The always-visible DOM HUD shows controls, selected drawer, held category, correctly sorted count,
total count, last accepted/rejected result, seed, and step. A compact tally in the top-left shows
how many garments are in the correct drawer versus still untidy. The ground-truth panel is
separately toggled with `G`.

No DOM layer is drawn into either Three.js canvas. `captureFrame(camera)` captures only the selected
room view.

Both view canvases are clean observation surfaces. The overview HUD may report the robot heading,
but that text is not included in either camera image.
