import { describe, expect, it } from 'vitest';
import { Episode } from './episode';
import { nextOracleAction } from './traces';

describe('collection curriculum', () => {
  it('completes reproducible 1–5 garment rooms without rejected expert actions', () => {
    const episode = new Episode();
    for (let seed = 510000; seed < 510100; seed++) {
      const count = 1 + seed % 5;
      episode.reset(seed, count);
      const digest = episode.digest();
      expect(Object.keys(episode.debugState().garments)).toHaveLength(count);
      episode.reset(seed, count);
      expect(episode.digest()).toBe(digest);
      for (let step = 0; step < 512 && !episode.isComplete(); step++) {
        const action = nextOracleAction(episode.debugState());
        expect(action).not.toBeNull();
        expect(episode.act(action!).status).toBe('accepted');
      }
      expect(episode.task().correct).toBe(count);
      expect(episode.isComplete()).toBe(true);
    }
  });
  it('resets reproducibly and the shared expert completes one-garment episodes', () => {
    const episode = new Episode();
    for (let seed = 1000; seed < 1032; seed++) {
      episode.reset(seed, 1);
      const digest = episode.digest();
      expect(Object.keys(episode.debugState().garments)).toHaveLength(1);
      episode.reset(seed, 1);
      expect(episode.digest()).toBe(digest);
      for (let step = 0; step < 256 && !episode.isComplete(); step++) {
        const action = nextOracleAction(episode.debugState());
        expect(action).not.toBeNull();
        expect(episode.act(action!).status).toBe('accepted');
      }
      expect(episode.isComplete()).toBe(true);
    }
    episode.reset(1000);
    expect(Object.keys(episode.debugState().garments)).toHaveLength(8);
  });
});
