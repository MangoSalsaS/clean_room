import { describe, expect, it } from 'vitest';
import {
  COLOR_IDS,
  COLOR_HEX,
  GARMENT_SLOTS,
  GARMENT_VARIANTS,
  sampleEpisodeGarments,
} from './clothingCatalog';
import { initialState } from './state';

describe('clothing catalog', () => {
  it('has six variants in each of four categories and ten colors', () => {
    expect(Object.keys(GARMENT_VARIANTS)).toEqual(['headwear', 'innerwear', 'tops', 'bottoms']);
    for (const variants of Object.values(GARMENT_VARIANTS)) {
      expect(variants).toHaveLength(6);
      expect(new Set(variants).size).toBe(6);
    }
    expect(COLOR_IDS).toHaveLength(10);
    expect(Object.keys(COLOR_HEX)).toHaveLength(10);
  });

  it('samples two unique garments per category without repeating a variant+color pair', () => {
    const { items } = sampleEpisodeGarments(0);
    expect(items).toHaveLength(8);
    expect(items.map((g) => g.id)).toEqual(GARMENT_SLOTS.map((s) => s.id));
    const pairs = items.map((g) => `${g.variant}:${g.colorId}`);
    expect(new Set(pairs).size).toBe(8);
    for (const category of Object.keys(GARMENT_VARIANTS)) {
      expect(items.filter((g) => g.category === category)).toHaveLength(2);
    }
  });

  it('is deterministic per seed and varies across seeds', () => {
    expect(sampleEpisodeGarments(4).items).toEqual(sampleEpisodeGarments(4).items);
    const a = sampleEpisodeGarments(1).items.map((g) => `${g.variant}:${g.colorId}`).join('|');
    const b = sampleEpisodeGarments(2).items.map((g) => `${g.variant}:${g.colorId}`).join('|');
    expect(a).not.toEqual(b);
  });

  it('writes catalog appearance onto initial state', () => {
    const state = initialState(9);
    const garments = Object.values(state.garments);
    expect(garments).toHaveLength(8);
    for (const g of garments) {
      expect(COLOR_IDS).toContain(g.appearance.colorId);
      expect(g.appearance.color).toBe(COLOR_HEX[g.appearance.colorId]);
    }
    const pairs = garments.map((g) => `${g.variant}:${g.appearance.colorId}`);
    expect(new Set(pairs).size).toBe(8);
  });
});
