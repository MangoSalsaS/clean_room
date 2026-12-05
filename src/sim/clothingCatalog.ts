import type { GarmentCategory } from '../layout/types';
import { pickIndex } from './rng';

export const COLOR_IDS = [
  'crimson',
  'tangerine',
  'lemon',
  'lime',
  'cobalt',
  'violet',
  'white',
  'charcoal',
  'brown',
  'aqua',
] as const;

export type ColorId = (typeof COLOR_IDS)[number];

export const COLOR_HEX: Record<ColorId, string> = {
  crimson: '#c1121f',
  tangerine: '#f77f00',
  lemon: '#ffe94a',
  lime: '#5cb82e',
  cobalt: '#1d4ed8',
  violet: '#7b2cbf',
  white: '#f5f1ea',
  charcoal: '#2b2d31',
  brown: '#6f4e37',
  aqua: '#0d9488',
};

export const RIM_COLOR_IDS: ReadonlySet<ColorId> = new Set(['lemon', 'white', 'charcoal', 'brown']);

export const GARMENT_VARIANTS = {
  headwear: ['cap', 'beanie', 'brim_hat', 'scarf', 'visor', 'earflap_hat'],
  innerwear: ['briefs', 'boxers', 'undershirt', 'camisole', 'socks', 'long_underwear'],
  tops: ['tshirt', 'longsleeve', 'polo', 'hoodie', 'tank', 'sweater'],
  bottoms: ['pants', 'shorts', 'jeans', 'skirt', 'sweatpants', 'cargo_shorts'],
} as const satisfies Record<GarmentCategory, readonly string[]>;

export type HeadwearVariant = (typeof GARMENT_VARIANTS.headwear)[number];
export type InnerwearVariant = (typeof GARMENT_VARIANTS.innerwear)[number];
export type TopsVariant = (typeof GARMENT_VARIANTS.tops)[number];
export type BottomsVariant = (typeof GARMENT_VARIANTS.bottoms)[number];
export type GarmentVariant = HeadwearVariant | InnerwearVariant | TopsVariant | BottomsVariant;

export const GARMENT_SLOTS: readonly { id: string; category: GarmentCategory }[] = [
  { id: 'headwear_0', category: 'headwear' },
  { id: 'headwear_1', category: 'headwear' },
  { id: 'innerwear_0', category: 'innerwear' },
  { id: 'innerwear_1', category: 'innerwear' },
  { id: 'tops_0', category: 'tops' },
  { id: 'tops_1', category: 'tops' },
  { id: 'bottoms_0', category: 'bottoms' },
  { id: 'bottoms_1', category: 'bottoms' },
];

export interface SampledGarment {
  id: string;
  category: GarmentCategory;
  variant: GarmentVariant;
  colorId: ColorId;
}

export function colorHex(colorId: ColorId): string {
  return COLOR_HEX[colorId];
}

export function variantsFor(category: GarmentCategory): readonly GarmentVariant[] {
  return GARMENT_VARIANTS[category];
}

export function isGarmentVariant(value: string): value is GarmentVariant {
  return (Object.values(GARMENT_VARIANTS) as readonly (readonly string[])[]).some((list) =>
    list.includes(value),
  );
}

export function isColorId(value: string): value is ColorId {
  return (COLOR_IDS as readonly string[]).includes(value);
}

/** Dark mark on light fills; cream mark on dark fills so the category accent stays readable. */
export function markHex(colorId: ColorId): string {
  if (colorId === 'lemon' || colorId === 'white' || colorId === 'lime' || colorId === 'tangerine') {
    return '#1a1a1a';
  }
  return '#f4efe6';
}

export function sampleEpisodeGarments(rng: number): { items: SampledGarment[]; rng: number } {
  const used = new Set<string>();
  const items: SampledGarment[] = [];
  let cursor = rng;

  for (const slot of GARMENT_SLOTS) {
    const variants = GARMENT_VARIANTS[slot.category];
    let variant: GarmentVariant;
    let colorId: ColorId;
    let key: string;
    do {
      const v = pickIndex(cursor, variants.length);
      cursor = v.rng;
      variant = variants[v.index]!;
      const c = pickIndex(cursor, COLOR_IDS.length);
      cursor = c.rng;
      colorId = COLOR_IDS[c.index]!;
      key = `${variant}:${colorId}`;
    } while (used.has(key));
    used.add(key);
    items.push({ id: slot.id, category: slot.category, variant, colorId });
  }

  return { items, rng: cursor };
}
