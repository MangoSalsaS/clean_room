import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { DEFAULT_LAYOUT } from '../layout/default';
import type { Cell, Direction, Layout } from '../layout/types';
import { LayoutValidationError, validateLayout } from '../layout/validate';
import type { Action, OutcomeStatus, RejectionReason } from './actions';
import { Episode } from './episode';
import { applyAction } from './reducer';
import { isComplete, progress } from './selectors';
import {
  DRAWER_FOR_CATEGORY,
  GARMENT_TEMPLATES,
  assertInvariants,
  cloneState,
  initialState,
  type GroundTruth,
} from './state';
import { oracleTrace } from './traces';

function given(mutate: (s: GroundTruth) => void, seed = 0): GroundTruth {
  const s = initialState(seed);
  mutate(s);
  return s;
}

function act(
  state: GroundTruth,
  action: Action,
): { state: GroundTruth; status: OutcomeStatus; reason?: RejectionReason } {
  const result = applyAction(state, action);
  if (result.outcome.status === 'rejected' && result.outcome.reason) {
    return {
      state: result.state,
      status: result.outcome.status,
      reason: result.outcome.reason,
    };
  }
  return { state: result.state, status: result.outcome.status };
}

function at(cell: Cell, mutate: (s: GroundTruth) => void = () => {}): GroundTruth {
  return given((s) => {
    s.robot.cell = { ...cell };
    mutate(s);
  });
}

const ACCESS: Cell = { x: 9, z: 2 };
const FREE: Cell = { x: 6, z: 5 };

describe('layout validation', () => {
  it('accepts the default layout', () => {
    expect(() => validateLayout(DEFAULT_LAYOUT)).not.toThrow();
  });

  it('places couch garments only on the front seat row', () => {
    const couch = DEFAULT_LAYOUT.furniture.find((f) => f.type === 'couch')!;
    expect(couch.surfaceSlots.length).toBeGreaterThan(0);
    for (const slot of couch.surfaceSlots) {
      expect(slot.cell.z, slot.id).toBe(7);
      expect(slot.pickupCell.z, slot.id).toBe(6);
      expect(slot.pickupCell.x, slot.id).toBe(slot.cell.x);
    }
  });

  it('rejects overlapping furniture', () => {
    const layout: Layout = structuredClone(DEFAULT_LAYOUT);
    layout.furniture[1]!.footprint.push({ x: 2, z: 2 });
    expect(() => validateLayout(layout)).toThrow(LayoutValidationError);
  });

  it('rejects blocked robot starts', () => {
    const layout: Layout = structuredClone(DEFAULT_LAYOUT);
    layout.robotStartCandidates = [{ x: 2, z: 2 }];
    expect(() => validateLayout(layout)).toThrow(/blocked robot start/);
  });

  it('rejects unreachable surface pickup slots', () => {
    const layout: Layout = structuredClone(DEFAULT_LAYOUT);
    layout.furniture[0]!.surfaceSlots[0]!.pickupCell = { x: 2, z: 2 };
    expect(() => validateLayout(layout)).toThrow();
  });

  it('rejects bed slots that are not on a walkable outer edge', () => {
    const layout: Layout = structuredClone(DEFAULT_LAYOUT);
    layout.furniture[0]!.surfaceSlots[0] = {
      id: 'bed_interior',
      cell: { x: 2, z: 1 },
      pickupCell: { x: 2, z: 3 },
      position: { x: 0, y: 0.42, z: 0 },
    };
    expect(() => validateLayout(layout)).toThrow(/adjacent to its edge cell/);
  });

  it('rejects disconnected walkable regions', () => {
    const layout: Layout = structuredClone(DEFAULT_LAYOUT);
    layout.robotStartCandidates = [{ x: 0, z: 0 }];
    layout.garmentSlots = layout.garmentSlots.map((slot) =>
      slot.kind === 'floor' && slot.cell.x === 8 ? { ...slot, cell: { x: 0, z: 5 } } : slot,
    );
    for (let z = 0; z < layout.grid.depth; z += 1) {
      layout.furniture[0]!.footprint.push({ x: 8, z });
    }
    expect(() => validateLayout(layout)).toThrow(/disconnected|access/);
  });

  it('rejects a floor garment slot with no adjacent walkable stand cell', () => {
    const layout: Layout = structuredClone(DEFAULT_LAYOUT);
    layout.grid = { ...layout.grid, width: 3, depth: 3 };
    layout.robotStartCandidates = [{ x: 1, z: 1 }];
    layout.furniture = [
      {
        id: 'bed',
        type: 'bed',
        footprint: [
          { x: 0, z: 0 },
          { x: 1, z: 0 },
          { x: 2, z: 0 },
          { x: 0, z: 1 },
          { x: 0, z: 2 },
          { x: 1, z: 2 },
          { x: 2, z: 2 },
        ],
        interactionCells: [],
        surfaceSlots: [],
      },
      {
        id: 'dresser',
        type: 'dresser',
        footprint: [{ x: 2, z: 1 }],
        interactionCells: [{ x: 1, z: 1 }],
        surfaceSlots: [],
      },
    ];
    layout.garmentSlots = Array.from({ length: 8 }, (_, i) => ({
      id: `island_${i}`,
      kind: 'floor' as const,
      cell: { x: 1, z: 1 },
    }));
    expect(() => validateLayout(layout)).toThrow(/adjacent walkable stand cell/);
  });
});

describe('movement', () => {
  it('succeeds on a free cell without changing heading', () => {
    const start = at(FREE);
    const heading = start.robot.heading;
    const { state, status } = act(start, { type: 'move', direction: 'west' });
    expect(status).toBe('accepted');
    expect(state.robot.cell).toEqual({ x: 5, z: 5 });
    expect(state.robot.heading).toBe(heading);
    expect(state.step).toBe(1);
  });

  it('rejects out of bounds in all four directions', () => {
    const cases: Array<[Cell, Direction]> = [
      [{ x: 0, z: 5 }, 'west'],
      [{ x: 11, z: 5 }, 'east'],
      [{ x: 6, z: 0 }, 'north'],
      [{ x: 6, z: 9 }, 'south'],
    ];
    for (const [cell, direction] of cases) {
      const start = at(cell);
      const heading = start.robot.heading;
      const { state, reason, status } = act(start, { type: 'move', direction });
      expect(status).toBe('rejected');
      expect(reason).toBe('out_of_bounds');
      expect(state.robot.cell).toEqual(cell);
      expect(state.robot.heading).toBe(heading);
      expect(state.step).toBe(1);
    }
  });

  it('rejects every furniture footprint', () => {
    const start = at({ x: 5, z: 2 });
    const { reason, state } = act(start, { type: 'move', direction: 'west' });
    expect(reason).toBe('cell_blocked');
    expect(state.robot.cell).toEqual({ x: 5, z: 2 });
    expect(state.robot.heading).toBe(start.robot.heading);
  });

  it('allows movement while carrying', () => {
    const start = given((s) => {
      const id = Object.keys(s.garments)[0]!;
      s.robot.heldItemId = id;
      s.garments[id]!.location = { kind: 'held' };
      s.robot.cell = { ...FREE };
    });
    const heading = start.robot.heading;
    const { status, state } = act(start, { type: 'move', direction: 'east' });
    expect(status).toBe('accepted');
    expect(state.robot.heldItemId).not.toBeNull();
    expect(state.robot.cell).toEqual({ x: 7, z: 5 });
    expect(state.robot.heading).toBe(heading);
  });

  it('turns in place by 90° without moving and is never rejected', () => {
    const start = at({ x: 0, z: 0 }, (s) => {
      s.robot.heading = 'north';
    });
    const left = act(start, { type: 'turn', direction: 'left' });
    expect(left.status).toBe('accepted');
    expect(left.state.robot.cell).toEqual({ x: 0, z: 0 });
    expect(left.state.robot.heading).toBe('west');
    expect(left.state.step).toBe(1);

    const right = act(start, { type: 'turn', direction: 'right' });
    expect(right.status).toBe('accepted');
    expect(right.state.robot.cell).toEqual({ x: 0, z: 0 });
    expect(right.state.robot.heading).toBe('east');

    const around = ['right', 'right', 'right', 'right'] as const;
    let state = start;
    for (const direction of around) {
      const result = act(state, { type: 'turn', direction });
      expect(result.status).toBe('accepted');
      state = result.state;
    }
    expect(state.robot.heading).toBe('north');
    expect(state.robot.cell).toEqual({ x: 0, z: 0 });
    expect(state.step).toBe(4);
  });
});

function clearLooseGarments(s: GroundTruth) {
  for (const g of Object.values(s.garments)) {
    if (g.location.kind === 'floor' || g.location.kind === 'surface') {
      g.location = { kind: 'drawer', drawer: 'middle' };
      s.drawers.middle.contents.push(g.id);
    }
  }
}

function withFloorAhead(
  robot: Cell,
  heading: Direction,
  garmentCell: Cell,
  extra: (s: GroundTruth) => void = () => {},
): GroundTruth {
  return given((s) => {
    clearLooseGarments(s);
    s.robot.cell = { ...robot };
    s.robot.heading = heading;
    s.garments.headwear_0.location = { kind: 'floor', cell: { ...garmentCell } };
    s.drawers.middle.contents = s.drawers.middle.contents.filter((id) => id !== 'headwear_0');
    extra(s);
  });
}

describe('pickup and drop', () => {
  it('picks up a floor garment one cell ahead for each heading', () => {
    const cases: Array<{ heading: Direction; robot: Cell; garment: Cell }> = [
      { heading: 'north', robot: { x: 6, z: 5 }, garment: { x: 6, z: 4 } },
      { heading: 'east', robot: { x: 6, z: 5 }, garment: { x: 7, z: 5 } },
      { heading: 'south', robot: { x: 6, z: 5 }, garment: { x: 6, z: 6 } },
      { heading: 'west', robot: { x: 6, z: 5 }, garment: { x: 5, z: 5 } },
    ];
    for (const { heading, robot, garment } of cases) {
      const start = withFloorAhead(robot, heading, garment);
      const { state, status } = act(start, { type: 'pickup' });
      expect(status, heading).toBe('accepted');
      expect(state.robot.heldItemId).toBe('headwear_0');
      expect(state.garments.headwear_0.location).toEqual({ kind: 'held' });
    }
  });

  it('does not pick up a garment on the robot cell', () => {
    const start = withFloorAhead(FREE, 'north', FREE);
    expect(act(start, { type: 'pickup' }).reason).toBe('nothing_to_pick_up');
  });

  it('does not pick up garments behind or to either side', () => {
    const robot = { x: 6, z: 5 };
    const start = given((s) => {
      clearLooseGarments(s);
      s.robot.cell = { ...robot };
      s.robot.heading = 'north';
      s.garments.headwear_0.location = { kind: 'floor', cell: { x: 6, z: 6 } };
      s.garments.innerwear_0.location = { kind: 'floor', cell: { x: 5, z: 5 } };
      s.garments.tops_0.location = { kind: 'floor', cell: { x: 7, z: 5 } };
      s.drawers.middle.contents = s.drawers.middle.contents.filter(
        (id) => id !== 'headwear_0' && id !== 'innerwear_0' && id !== 'tops_0',
      );
    });
    expect(act(start, { type: 'pickup' }).reason).toBe('nothing_to_pick_up');
  });

  it('picks up an adjacent garment after turning to face it', () => {
    const start = withFloorAhead({ x: 6, z: 5 }, 'west', { x: 6, z: 4 });
    expect(act(start, { type: 'pickup' }).reason).toBe('nothing_to_pick_up');
    const turned = act(start, { type: 'turn', direction: 'right' });
    expect(turned.state.robot.heading).toBe('north');
    const picked = act(turned.state, { type: 'pickup' });
    expect(picked.status).toBe('accepted');
    expect(picked.state.robot.heldItemId).toBe('headwear_0');
  });

  it('rejects an out-of-bounds front cell without other mutation', () => {
    const start = at({ x: 0, z: 0 }, (s) => {
      s.robot.heading = 'west';
    });
    const { state, reason, status } = act(start, { type: 'pickup' });
    expect(status).toBe('rejected');
    expect(reason).toBe('nothing_to_pick_up');
    expect(state.robot.cell).toEqual({ x: 0, z: 0 });
    expect(state.robot.heading).toBe('west');
    expect(state.robot.heldItemId).toBeNull();
    expect(state.step).toBe(1);
    expect(state.garments).toEqual(start.garments);
  });

  it('picks up a surface garment only while standing on its pickup cell and facing the slot', () => {
    const start = given((s) => {
      clearLooseGarments(s);
      s.robot.cell = { x: 2, z: 3 };
      s.robot.heading = 'north';
      s.garments.headwear_0.location = {
        kind: 'surface',
        surface: 'bed',
        slot: 'bed_south_b',
        pickupCell: { x: 2, z: 3 },
      };
      s.drawers.middle.contents = s.drawers.middle.contents.filter((id) => id !== 'headwear_0');
    });
    const { state, status } = act(start, { type: 'pickup' });
    expect(status).toBe('accepted');
    expect(state.robot.heldItemId).toBe('headwear_0');
  });

  it('cannot pick up a surface garment while facing away from its slot', () => {
    const start = given((s) => {
      clearLooseGarments(s);
      s.robot.cell = { x: 2, z: 3 };
      s.robot.heading = 'south';
      s.garments.headwear_0.location = {
        kind: 'surface',
        surface: 'bed',
        slot: 'bed_south_b',
        pickupCell: { x: 2, z: 3 },
      };
      s.drawers.middle.contents = s.drawers.middle.contents.filter((id) => id !== 'headwear_0');
    });
    expect(act(start, { type: 'pickup' }).reason).toBe('nothing_to_pick_up');
  });

  it('picks the lowest lexical surface garment sharing a reachable slot', () => {
    const start = given((s) => {
      clearLooseGarments(s);
      s.robot.cell = { x: 2, z: 3 };
      s.robot.heading = 'north';
      s.garments.headwear_0.location = {
        kind: 'surface',
        surface: 'bed',
        slot: 'bed_south_b',
        pickupCell: { x: 2, z: 3 },
      };
      s.garments.innerwear_0.location = {
        kind: 'surface',
        surface: 'bed',
        slot: 'bed_south_b',
        pickupCell: { x: 2, z: 3 },
      };
      s.drawers.middle.contents = s.drawers.middle.contents.filter(
        (id) => id !== 'headwear_0' && id !== 'innerwear_0',
      );
    });
    const { state, status } = act(start, { type: 'pickup' });
    expect(status).toBe('accepted');
    expect(state.robot.heldItemId).toBe('headwear_0');
  });

  it('rejects pickup when already carrying even if a front-cell item exists', () => {
    const start = withFloorAhead(FREE, 'north', { x: 6, z: 4 }, (s) => {
      s.robot.heldItemId = 'innerwear_0';
      s.garments.innerwear_0.location = { kind: 'held' };
      s.drawers.middle.contents = s.drawers.middle.contents.filter((id) => id !== 'innerwear_0');
    });
    const { state, reason } = act(start, { type: 'pickup' });
    expect(reason).toBe('already_carrying');
    expect(state.robot.heldItemId).toBe('innerwear_0');
    expect(state.garments.headwear_0.location).toEqual({ kind: 'floor', cell: { x: 6, z: 4 } });
  });

  it('rejects pickup with nothing reachable', () => {
    const start = at({ x: 0, z: 9 }, (s) => {
      s.robot.heading = 'south';
      for (const g of Object.values(s.garments)) {
        if (g.location.kind === 'floor' && g.location.cell.x === 0 && g.location.cell.z === 9) {
          g.location = { kind: 'floor', cell: { x: 1, z: 9 } };
        }
      }
    });
    expect(act(start, { type: 'pickup' }).reason).toBe('nothing_to_pick_up');
  });

  it('rejects drop when not carrying', () => {
    expect(act(at(FREE), { type: 'drop' }).reason).toBe('not_carrying');
  });

  it('rejects floor drop onto an occupied cell without losing the item', () => {
    const occupant = GARMENT_TEMPLATES[0]!.id;
    const held = GARMENT_TEMPLATES[1]!.id;
    const start = given((s) => {
      s.robot.cell = { ...FREE };
      s.garments[occupant]!.location = { kind: 'floor', cell: { ...FREE } };
      s.garments[held]!.location = { kind: 'held' };
      s.robot.heldItemId = held;
    });
    const { state, reason } = act(start, { type: 'drop' });
    expect(reason).toBe('floor_cell_occupied');
    expect(state.robot.heldItemId).toBe(held);
    expect(state.garments[held]!.location).toEqual({ kind: 'held' });
  });
});

describe('drawers', () => {
  it('opens each drawer from the access zone', () => {
    for (const drawer of Object.keys(DRAWER_FOR_CATEGORY) as Array<keyof typeof DRAWER_FOR_CATEGORY>) {
      const id = DRAWER_FOR_CATEGORY[drawer];
      const start = at(ACCESS);
      const { state, status } = act(start, { type: 'open_drawer', drawer: id });
      expect(status).toBe('accepted');
      expect(state.drawers[id].open).toBe(true);
    }
  });

  it('rejects drawer actions away from the access zone', () => {
    expect(act(at(FREE), { type: 'open_drawer', drawer: 'middle' }).reason).toBe('not_at_dresser');
    expect(act(at(FREE), { type: 'close_drawer' }).reason).toBe('not_at_dresser');
  });

  it('rejects a second open drawer', () => {
    const start = at(ACCESS, (s) => {
      s.drawers.middle.open = true;
    });
    expect(act(start, { type: 'open_drawer', drawer: 'bottom' }).reason).toBe('another_drawer_open');
  });

  it('rejects opening an already open drawer', () => {
    const start = at(ACCESS, (s) => {
      s.drawers.middle.open = true;
    });
    expect(act(start, { type: 'open_drawer', drawer: 'middle' }).reason).toBe('drawer_already_open');
  });

  it('rejects close with no open drawer', () => {
    expect(act(at(ACCESS), { type: 'close_drawer' }).reason).toBe('no_drawer_open');
  });
});

describe('sorting and completion', () => {
  it('counts a garment correct only in its assigned drawer', () => {
    const start = given((s) => {
      const id = 'tops_0';
      s.garments[id]!.location = { kind: 'drawer', drawer: 'middle' };
      s.drawers.middle.contents = [id];
    });
    expect(progress(start).correct).toBeGreaterThanOrEqual(1);
    expect(progress(start).complete).toBe(false);
  });

  it('accepts a wrong-drawer drop but does not count it correct', () => {
    const start = at(ACCESS, (s) => {
      s.drawers.bottom.open = true;
      s.robot.heldItemId = 'headwear_0';
      s.garments.headwear_0.location = { kind: 'held' };
    });
    const { state, status } = act(start, { type: 'drop' });
    expect(status).toBe('accepted');
    expect(state.garments.headwear_0.location).toEqual({ kind: 'drawer', drawer: 'bottom' });
    expect(progress(state).misplaced).toBeGreaterThanOrEqual(1);
    expect(progress(state).sorted).toBe(false);
  });

  it('picks the last drawer item only while facing the dresser', () => {
    const facing = at(ACCESS, (s) => {
      s.robot.heading = 'east';
      s.drawers.bottom.open = true;
      s.drawers.bottom.contents = ['tops_0', 'headwear_0'];
      s.garments.tops_0.location = { kind: 'drawer', drawer: 'bottom' };
      s.garments.headwear_0.location = { kind: 'drawer', drawer: 'bottom' };
    });
    const picked = act(facing, { type: 'pickup' });
    expect(picked.status).toBe('accepted');
    expect(picked.state.robot.heldItemId).toBe('headwear_0');

    const away = at(ACCESS, (s) => {
      s.robot.heading = 'west';
      s.drawers.bottom.open = true;
      s.drawers.bottom.contents = ['tops_0', 'headwear_0'];
      s.garments.tops_0.location = { kind: 'drawer', drawer: 'bottom' };
      s.garments.headwear_0.location = { kind: 'drawer', drawer: 'bottom' };
    });
    expect(act(away, { type: 'pickup' }).reason).toBe('nothing_to_pick_up');
  });

  it('still picks a front-cell floor garment while facing away from an open drawer', () => {
    const start = at(ACCESS, (s) => {
      s.robot.heading = 'west';
      s.drawers.bottom.open = true;
      s.drawers.bottom.contents = ['tops_0'];
      s.garments.tops_0.location = { kind: 'drawer', drawer: 'bottom' };
      s.garments.headwear_0.location = { kind: 'floor', cell: { x: 8, z: 2 } };
    });
    const { state, status } = act(start, { type: 'pickup' });
    expect(status).toBe('accepted');
    expect(state.robot.heldItemId).toBe('headwear_0');
    expect(state.drawers.bottom.contents).toEqual(['tops_0']);
  });

  it('recovers a wrong sort with LIFO drawer pickup and facing turns', () => {
    const start = at(ACCESS, (s) => {
      s.robot.heading = 'north';
      s.drawers.bottom.open = true;
      s.drawers.bottom.contents = ['tops_0', 'headwear_0'];
      s.garments.tops_0.location = { kind: 'drawer', drawer: 'bottom' };
      s.garments.headwear_0.location = { kind: 'drawer', drawer: 'bottom' };
    });
    expect(act(start, { type: 'pickup' }).reason).toBe('nothing_to_pick_up');
    const turned = act(start, { type: 'turn', direction: 'right' });
    expect(turned.state.robot.heading).toBe('east');
    const picked = act(turned.state, { type: 'pickup' });
    expect(picked.state.robot.heldItemId).toBe('headwear_0');
    const closed = act(picked.state, { type: 'close_drawer' });
    const opened = act(closed.state, { type: 'open_drawer', drawer: 'top_left' });
    const dropped = act(opened.state, { type: 'drop' });
    expect(dropped.state.garments.headwear_0.location).toEqual({
      kind: 'drawer',
      drawer: 'top_left',
    });
  });

  it('requires empty hands and closed drawers for completion', () => {
    const start = given((s) => {
      for (const g of Object.values(s.garments)) {
        const drawer = DRAWER_FOR_CATEGORY[g.category];
        g.location = { kind: 'drawer', drawer };
        s.drawers[drawer].contents.push(g.id);
      }
      s.drawers.middle.open = true;
      s.robot.cell = { ...ACCESS };
    });
    expect(progress(start).sorted).toBe(true);
    expect(progress(start).complete).toBe(false);
    const { state } = act(start, { type: 'close_drawer' });
    expect(progress(state).complete).toBe(true);
  });
});

describe('reset, replay, and conservation', () => {
  it('gives the same initial digest for the same seed', () => {
    const a = new Episode(7);
    const b = new Episode(7);
    expect(a.digest()).toBe(b.digest());
    a.reset(7);
    expect(a.digest()).toBe(b.digest());
  });

  it('produces different placements across seeds', () => {
    const placements = [0, 1, 2, 3, 4].map((seed) => {
      const s = initialState(seed);
      return JSON.stringify(
        Object.values(s.garments).map((g) => [g.id, g.location]),
      );
    });
    expect(new Set(placements).size).toBeGreaterThanOrEqual(2);
  });

  it('replays the same actions to the same digest', () => {
    const actions: Action[] = [
      { type: 'move', direction: 'north' },
      { type: 'move', direction: 'east' },
      { type: 'pickup' },
      { type: 'drop' },
    ];
    const run = (seed: number) => {
      const ep = new Episode(seed);
      for (const action of actions) ep.act(action);
      return { digest: ep.digest(), log: ep.log.map((o) => o.status) };
    };
    expect(run(3)).toEqual(run(3));
  });

  it('conserves garment IDs across random action traces', () => {
    const ids = GARMENT_TEMPLATES.map((g) => g.id).sort();
    let state = initialState(11);
    const catalog: Action[] = [
      { type: 'move', direction: 'north' },
      { type: 'move', direction: 'east' },
      { type: 'move', direction: 'south' },
      { type: 'move', direction: 'west' },
      { type: 'turn', direction: 'left' },
      { type: 'turn', direction: 'right' },
      { type: 'pickup' },
      { type: 'drop' },
      { type: 'open_drawer', drawer: 'top_left' },
      { type: 'open_drawer', drawer: 'middle' },
      { type: 'close_drawer' },
    ];
    for (let i = 0; i < 80; i += 1) {
      const action = catalog[i % catalog.length]!;
      state = applyAction(state, action).state;
      assertInvariants(state);
      expect(Object.keys(state.garments).sort()).toEqual(ids);
    }
  });

  it('solves seeded episodes with the oracle planner', () => {
    for (const seed of [0, 1, 2, 7, 42]) {
      const episode = new Episode(seed);
      const actions = oracleTrace(episode.cloneCurrent());
      for (const action of actions) episode.act(action);
      expect(episode.isComplete(), `seed ${seed}`).toBe(true);
      expect(actions.every((a) => a)).toBe(true);
      expect(episode.log.every((o) => o.status === 'accepted')).toBe(true);
    }
  });
});

describe('layer isolation', () => {
  it('does not import three or DOM globals from src/sim', () => {
    const dir = join(process.cwd(), 'src/sim');
    const files = readdirSync(dir).filter((f) => f.endsWith('.ts') && !f.endsWith('.test.ts'));
    for (const file of files) {
      const src = readFileSync(join(dir, file), 'utf8');
      expect(src, file).not.toMatch(/from ['"]three['"]/);
      expect(src, file).not.toMatch(/\bwindow\b/);
      expect(src, file).not.toMatch(/\bdocument\b/);
    }
  });
});

describe('isComplete helper', () => {
  it('is false until drawers are closed', () => {
    const s = cloneState(initialState(0));
    expect(isComplete(s)).toBe(false);
  });
});
