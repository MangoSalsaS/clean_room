export const CELL_SIZE = 0.5;

export const CAPTURE = {
  mimeType: 'image/jpeg',
  quality: 0.9,
} as const;

export const EPISODE = {
  maxSteps: 300,
} as const;

export const ROBOT_CAM = {
  height: 0.65,
  forwardOffset: 0.16,
  fov: 92,
  pitchDeg: 12,
  near: 0.08,
  far: 20,
  /** Standing in the dresser access zone, facing the cabinet. */
  inspect: {
    height: 1.62,
    backOffset: 0.22,
    fov: 62,
    targetY: 0.58,
    intoCabinet: 0.14,
  },
} as const;

export const OVERVIEW_CAM = {
  fov: 42,
  near: 0.1,
  far: 40,
} as const;

export const LAYERS = {
  shared: 0,
  overviewOnly: 1,
  robotViewOnly: 2,
} as const;
