import { describe, expect, it } from 'vitest';
import { DRAWER_KEYS, MOVE_KEYS, TURN_KEYS } from './keyboard';

describe('keyboard mappings', () => {
  it('emits the documented move actions', () => {
    expect(MOVE_KEYS.ArrowUp).toEqual({ type: 'move', direction: 'north' });
    expect(MOVE_KEYS.ArrowDown).toEqual({ type: 'move', direction: 'south' });
    expect(MOVE_KEYS.ArrowLeft).toEqual({ type: 'move', direction: 'west' });
    expect(MOVE_KEYS.ArrowRight).toEqual({ type: 'move', direction: 'east' });
  });

  it('emits in-place turns from Q and E', () => {
    expect(TURN_KEYS.q).toEqual({ type: 'turn', direction: 'left' });
    expect(TURN_KEYS.Q).toEqual({ type: 'turn', direction: 'left' });
    expect(TURN_KEYS.e).toEqual({ type: 'turn', direction: 'right' });
    expect(TURN_KEYS.E).toEqual({ type: 'turn', direction: 'right' });
  });

  it('maps number keys to drawers without emitting world actions', () => {
    expect(DRAWER_KEYS['1']).toBe('top_left');
    expect(DRAWER_KEYS['2']).toBe('top_right');
    expect(DRAWER_KEYS['3']).toBe('middle');
    expect(DRAWER_KEYS['4']).toBe('bottom');
  });
});
