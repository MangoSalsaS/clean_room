import * as THREE from 'three';
import type { Layout } from '../layout/types';
import { cellCenter } from '../layout/types';
import { materials } from './materials';

export function buildRoomShell(layout: Layout): THREE.Group {
  const room = new THREE.Group();
  room.name = 'room';

  const width = layout.grid.width * layout.grid.cellSize;
  const depth = layout.grid.depth * layout.grid.cellSize;
  const wallH = 2.2;
  const wallT = 0.08;

  const floor = new THREE.Mesh(new THREE.BoxGeometry(width, 0.04, depth), materials.floor);
  floor.name = 'floor';
  floor.position.set(width / 2, -0.02, depth / 2);
  floor.receiveShadow = true;
  room.add(floor);

  const grid = new THREE.GridHelper(
    Math.max(width, depth),
    Math.max(layout.grid.width, layout.grid.depth),
    layout.palette.grid,
    layout.palette.grid,
  );
  grid.name = 'floor_grid';
  grid.position.set(width / 2, 0.001, depth / 2);
  room.add(grid);

  const north = new THREE.Mesh(new THREE.BoxGeometry(width + wallT * 2, wallH, wallT), materials.wall);
  north.name = 'wall_north';
  north.position.set(width / 2, wallH / 2, -wallT / 2);
  north.castShadow = true;
  north.receiveShadow = true;

  const west = new THREE.Mesh(new THREE.BoxGeometry(wallT, wallH, depth), materials.wall);
  west.name = 'wall_west';
  west.position.set(-wallT / 2, wallH / 2, depth / 2);
  west.castShadow = true;

  const east = new THREE.Mesh(new THREE.BoxGeometry(wallT, wallH, depth), materials.wall);
  east.name = 'wall_east';
  east.position.set(width + wallT / 2, wallH / 2, depth / 2);
  east.castShadow = true;

  const base = new THREE.Mesh(new THREE.BoxGeometry(width + 0.4, 0.12, depth + 0.4), materials.trim);
  base.name = 'room_base';
  base.position.set(width / 2, -0.08, depth / 2);

  room.add(north, west, east, base);

  const dresser = layout.furniture.find((f) => f.type === 'dresser');
  if (dresser) {
    const zone = new THREE.Group();
    zone.name = 'dresser_access_zone';
    for (const cell of dresser.interactionCells) {
      const pad = new THREE.Mesh(new THREE.BoxGeometry(layout.grid.cellSize * 0.92, 0.01, layout.grid.cellSize * 0.92), materials.access);
      const c = cellCenter(cell, layout.grid.cellSize);
      pad.position.set(c.x, 0.005, c.z);
      pad.receiveShadow = true;
      zone.add(pad);
    }
    room.add(zone);
  }

  return room;
}
