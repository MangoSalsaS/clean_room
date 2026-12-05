export type Direction = 'north' | 'east' | 'south' | 'west';
export type GarmentCategory = 'headwear' | 'innerwear' | 'tops' | 'bottoms';
export type DrawerId = 'top_left' | 'top_right' | 'middle' | 'bottom';
export type SurfaceId = 'bed' | 'couch';
export type FurnitureType = 'bed' | 'couch' | 'dresser';

export interface Cell {
  x: number;
  z: number;
}

export interface SurfaceSlotDef {
  id: string;
  /** Footprint cell the garment sits on. Must be an outer edge with a walkable neighbor. */
  cell: Cell;
  pickupCell: Cell;
  /** Offset from the room origin, in metres, for rendering. */
  position: { x: number; y: number; z: number };
}

export interface FurnitureDef {
  id: string;
  type: FurnitureType;
  footprint: Cell[];
  interactionCells: Cell[];
  surfaceSlots: SurfaceSlotDef[];
}

export type PlacementKind = 'floor' | 'surface';

export interface FloorPlacement {
  id: string;
  kind: 'floor';
  cell: Cell;
}

export interface SurfacePlacement {
  id: string;
  kind: 'surface';
  surface: SurfaceId;
  slot: string;
  pickupCell: Cell;
}

export type GarmentPlacementSlot = FloorPlacement | SurfacePlacement;

export interface CameraLayout {
  overview: {
    position: [number, number, number];
    target: [number, number, number];
    fov: number;
    near: number;
    far: number;
  };
  robot: {
    height: number;
    forwardOffset: number;
    fov: number;
    pitchDeg: number;
    near: number;
    far: number;
  };
}

export interface Layout {
  id: string;
  version: number;
  grid: { width: number; depth: number; cellSize: number };
  initialHeading: Direction;
  robotStartCandidates: Cell[];
  furniture: FurnitureDef[];
  garmentSlots: GarmentPlacementSlot[];
  cameras: CameraLayout;
  palette: {
    floor: number;
    grid: number;
    wall: number;
    trim: number;
  };
}

export function cellKey(cell: Cell): string {
  return `${cell.x},${cell.z}`;
}

export function cellsEqual(a: Cell, b: Cell): boolean {
  return a.x === b.x && a.z === b.z;
}

export function rectCells(x0: number, x1: number, z0: number, z1: number): Cell[] {
  const cells: Cell[] = [];
  for (let z = z0; z <= z1; z += 1) {
    for (let x = x0; x <= x1; x += 1) {
      cells.push({ x, z });
    }
  }
  return cells;
}

export function inBounds(layout: Layout, cell: Cell): boolean {
  return cell.x >= 0 && cell.z >= 0 && cell.x < layout.grid.width && cell.z < layout.grid.depth;
}

export function cellCenter(cell: Cell, cellSize: number): { x: number; y: number; z: number } {
  return {
    x: (cell.x + 0.5) * cellSize,
    y: 0,
    z: (cell.z + 0.5) * cellSize,
  };
}

export const DIRECTION_DELTA: Record<Direction, Cell> = {
  north: { x: 0, z: -1 },
  east: { x: 1, z: 0 },
  south: { x: 0, z: 1 },
  west: { x: -1, z: 0 },
};

export const DIRECTIONS: readonly Direction[] = ['north', 'east', 'south', 'west'];
