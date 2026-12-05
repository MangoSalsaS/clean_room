import type { Direction, DrawerId } from '../layout/types';

export type { Direction, DrawerId };

export type TurnDirection = 'left' | 'right';

export type Action =
  | { type: 'move'; direction: Direction }
  | { type: 'turn'; direction: TurnDirection }
  | { type: 'pickup' }
  | { type: 'drop' }
  | { type: 'open_drawer'; drawer: DrawerId }
  | { type: 'close_drawer' };

export type ActionType = Action['type'];

export type RejectionReason =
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

export type OutcomeStatus = 'accepted' | 'rejected';

export interface ActionOutcome {
  readonly step: number;
  readonly action: Action;
  readonly status: OutcomeStatus;
  readonly reason?: RejectionReason;
  readonly sorted: boolean;
  readonly complete: boolean;
}

export const DISCRETE_ACTIONS = [
  { type: 'move', direction: 'north' },
  { type: 'move', direction: 'east' },
  { type: 'move', direction: 'south' },
  { type: 'move', direction: 'west' },
  { type: 'turn', direction: 'left' },
  { type: 'turn', direction: 'right' },
  { type: 'pickup' },
  { type: 'drop' },
  { type: 'open_drawer', drawer: 'top_left' },
  { type: 'open_drawer', drawer: 'top_right' },
  { type: 'open_drawer', drawer: 'middle' },
  { type: 'open_drawer', drawer: 'bottom' },
  { type: 'close_drawer' },
] as const satisfies readonly Action[];

const CARDINAL_ORDER: readonly Direction[] = ['north', 'east', 'south', 'west'];

export function rotateHeading(heading: Direction, turn: TurnDirection): Direction {
  const index = CARDINAL_ORDER.indexOf(heading);
  const delta = turn === 'right' ? 1 : 3;
  return CARDINAL_ORDER[(index + delta) % 4]!;
}
