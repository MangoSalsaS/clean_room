import * as THREE from 'three';
import './style.css';
import { LAYERS } from './config';
import { createFrameCapture } from './capture/frame';
import { createKeyboardInput } from './input/keyboard';
import { DEFAULT_LAYOUT } from './layout/default';
import { validateLayout } from './layout/validate';
import type { DrawerId } from './layout/types';
import { bindScene } from './scene/bindings';
import { createOverviewCamera, createRobotCamera, fitOverviewCamera, syncRobotCamera } from './scene/cameras';
import { createRenderer, createScene } from './scene/environment';
import { buildFurniture } from './scene/furniture';
import { buildGarments, buildGarmentMesh } from './scene/garments';
import { isColorId, GARMENT_VARIANTS, COLOR_IDS } from './sim/clothingCatalog';
import { buildFirstPersonRig, buildRobot } from './scene/robot';
import { buildRoomShell } from './scene/room';
import type { Action, ActionOutcome } from './sim/actions';
import { Episode } from './sim/episode';
import { nextOracleAction } from './sim/traces';
import type { Progress } from './sim/selectors';
import type { GroundTruth } from './sim/state';
import { createDebugPanel } from './ui/debugPanel';
import { createHud } from './ui/hud';

export type CameraId = 'robot' | 'overview';

export interface CleanRoomSim {
  scene: THREE.Scene;
  room: THREE.Group;
  input: { dispose(): void };
  act(action: Action): ActionOutcome;
  reset(seed?: number, garmentCount?: number): void;
  expertAction?: () => Action | null;
  clothingCatalog?: () => { variants: typeof GARMENT_VARIANTS; colors: typeof COLOR_IDS };
  observe(options?: { camera?: CameraId }): { frame: string; step: number; camera: CameraId };
  captureFrame(camera?: CameraId): string;
  captureRobotFrame(): string;
  captureOverviewFrame(): string;
  task(): Progress;
  debugState(): Readonly<GroundTruth>;
  log(): readonly ActionOutcome[];
  digest(): string;
}

function boot(): CleanRoomSim {
  const batch = new URLSearchParams(location.search).has('batch');
  const collection = new URLSearchParams(location.search).has('collect');
  validateLayout(DEFAULT_LAYOUT);

  const overviewCanvas = document.querySelector<HTMLCanvasElement>('#overview-scene');
  const robotCanvas = document.querySelector<HTMLCanvasElement>('#robot-scene');
  const hudRoot = document.querySelector<HTMLElement>('#hud');
  if (!overviewCanvas || !robotCanvas || !hudRoot) {
    throw new Error('Missing #overview-scene, #robot-scene, or #hud');
  }

  const overviewRenderer = createRenderer(overviewCanvas);
  const robotRenderer = createRenderer(robotCanvas);
  const scene = createScene(overviewRenderer);

  const room = new THREE.Group();
  room.name = 'room_root';
  room.add(buildRoomShell(DEFAULT_LAYOUT), buildFurniture(DEFAULT_LAYOUT), buildRobot(), buildGarments());
  scene.add(room);

  const overviewCamera = createOverviewCamera(DEFAULT_LAYOUT);
  const robotCamera = createRobotCamera(DEFAULT_LAYOUT);
  scene.add(robotCamera);
  const fpRig = buildFirstPersonRig(robotCamera);
  const fpHeld = fpRig.getObjectByName('fp_held')!;

  const episode = new Episode(0, DEFAULT_LAYOUT);
  const hud = createHud(hudRoot);
  const debugPanel = createDebugPanel(document.body);

  let selectedDrawer: DrawerId = 'top_left';
  let pulseUntil = 0;
  const bind = bindScene(room, DEFAULT_LAYOUT, { pulseUntil: () => pulseUntil });

  const sizeOverview = () => {
    const w = overviewCanvas.clientWidth || window.innerWidth * 0.62;
    const h = overviewCanvas.clientHeight || window.innerHeight;
    overviewRenderer.setSize(w, h, false);
    fitOverviewCamera(overviewCamera, DEFAULT_LAYOUT, w / Math.max(h, 1));
  };
  const sizeRobot = () => {
    if (batch) {
      robotRenderer.setSize(256, 256, false);
      robotCamera.aspect = 1;
      robotCamera.updateProjectionMatrix();
      return;
    }
    const w = robotCanvas.clientWidth || window.innerWidth * 0.38;
    const h = robotCanvas.clientHeight || window.innerHeight;
    robotRenderer.setSize(w, h, false);
    robotCamera.aspect = w / Math.max(h, 1);
    robotCamera.updateProjectionMatrix();
  };

  function applyVisuals(): void {
    const state = episode.debugState();
    bind(state);
    syncRobotCamera(robotCamera, DEFAULT_LAYOUT, state.robot.cell, state.robot.heading);
    updateFirstPerson(fpHeld, state);
    hud.update({
      seed: state.seed,
      step: state.step,
      heading: state.robot.heading,
      selectedDrawer,
      held: state.robot.heldItemId ?? 'none',
      progress: episode.task(),
      last: episode.log.at(-1),
    });
    debugPanel.update(episode);
  }

  function renderBoth(): void {
    if (!batch) overviewRenderer.render(scene, overviewCamera);
    robotRenderer.render(scene, robotCamera);
  }

  function commit(): void {
    applyVisuals();
    renderBoth();
  }

  window.addEventListener('resize', () => {
    sizeOverview();
    sizeRobot();
    renderBoth();
  });
  sizeOverview();
  sizeRobot();
  commit();

  const act = (action: Action): ActionOutcome => {
    const outcome = episode.act(action);
    if (outcome.status === 'rejected') pulseUntil = performance.now() + 220;
    commit();
    return outcome;
  };

  const input = createKeyboardInput({
    act,
    reset: () => {
      episode.reset(episode.debugState().seed);
      commit();
    },
    nextSeed: () => {
      episode.reset(episode.debugState().seed + 1);
      commit();
    },
    toggleDebug: () => debugPanel.toggle(),
    selectDrawer: (drawer) => {
      selectedDrawer = drawer;
      applyVisuals();
    },
  });

  const overviewCapture = createFrameCapture(overviewCanvas, () => {
    overviewRenderer.render(scene, overviewCamera);
  });
  const robotCapture = createFrameCapture(robotCanvas, () => {
    robotRenderer.render(scene, robotCamera);
  });

  const captureFrame = (camera: CameraId = 'robot'): string =>
    camera === 'overview' ? overviewCapture.toDataURL() : robotCapture.toDataURL();

  function loop(): void {
    requestAnimationFrame(loop);
    applyVisuals();
    renderBoth();
  }
  if (!batch) loop();

  return {
    scene,
    room,
    input,
    act,
    reset: (seed, garmentCount) => {
      episode.reset(seed ?? episode.debugState().seed, garmentCount);
      commit();
    },
    ...(collection ? {
      expertAction: () => nextOracleAction(episode.debugState()),
      clothingCatalog: () => ({ variants: GARMENT_VARIANTS, colors: COLOR_IDS }),
    } : {}),
    observe: (options) => {
      const camera = options?.camera ?? 'robot';
      return { frame: captureFrame(camera), step: episode.debugState().step, camera };
    },
    captureFrame,
    captureRobotFrame: () => captureFrame('robot'),
    captureOverviewFrame: () => captureFrame('overview'),
    task: () => episode.task(),
    debugState: () => episode.debugState(),
    log: () => episode.log,
    digest: () => episode.digest(),
  };
}

function updateFirstPerson(mount: THREE.Object3D, state: Readonly<GroundTruth>): void {
  while (mount.children.length) mount.remove(mount.children[0]!);
  const id = state.robot.heldItemId;
  if (!id) return;
  const garment = state.garments[id];
  if (!garment) return;
  const colorId = isColorId(garment.appearance.colorId) ? garment.appearance.colorId : 'cobalt';
  const mesh = buildGarmentMesh(garment.variant, colorId);
  mesh.scale.setScalar(1.4);
  mount.add(mesh);
  mount.traverse((node) => {
    node.layers.set(LAYERS.robotViewOnly);
  });
}

const sim = boot();

declare global {
  interface Window {
    sim: CleanRoomSim;
    captureFrame: () => string;
  }
}

window.sim = sim;
window.captureFrame = () => sim.captureFrame('robot');
