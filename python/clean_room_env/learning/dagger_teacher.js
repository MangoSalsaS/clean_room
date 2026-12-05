// Injected only into collection pages. No simulator source or evaluation behavior changes.
async () => {
  const main = await (await fetch('/main.ts')).text();
  const threeURL = main.match(/import \* as THREE from ["']([^"']+)["']/)[1];
  const THREE = await import(threeURL);
  const { DEFAULT_LAYOUT: layout } = await import('/layout/default.ts');
  const { nextOracleAction, firstMoveToward, turnToward } = await import('/sim/traces.ts');
  const { isAtDresser, isFacingDresser, openDrawerId } = await import('/sim/selectors.ts');
  const { DRAWER_FOR_CATEGORY } = await import('/sim/state.ts');
  const directions = ['north', 'east', 'south', 'west'];
  const drawers = ['top_left', 'top_right', 'middle', 'bottom'];
  const camera = window.sim.scene.getObjectByName('robot_camera');
  const dresser = layout.furniture.find(f => f.type === 'dresser');
  const centerX=dresser.footprint.reduce((s,c)=>s+c.x,0)/dresser.footprint.length;
  const centerZ=dresser.footprint.reduce((s,c)=>s+c.z,0)/dresser.footprint.length;
  const inspectCell=[...dresser.interactionCells].sort((a,b)=>
    Math.abs(a.x-centerX)+Math.abs(a.z-centerZ)-Math.abs(b.x-centerX)-Math.abs(b.z-centerZ))[0];
  const waypointMap = new Map();
  for (const slot of layout.garmentSlots) {
    const cell = slot.kind === 'floor' ? slot.cell : slot.pickupCell;
    waypointMap.set(`${cell.x},${cell.z}`, cell);
  }
  const waypoints = [...waypointMap.values(), inspectCell];
  let seenHistory, lastStep, waypoint, scanHeadings, lastCell, drawerIndex, inspectedDrawers, lastOpen;
  function reset() {
    seenHistory = []; lastStep = -1; waypoint = 0; scanHeadings = new Set(); lastCell = null;
    drawerIndex = 0; inspectedDrawers = 0; lastOpen = null;
  }
  reset();
  function worldVisible(node) {
    for (let n = node; n; n = n.parent) if (!n.visible) return false;
    return true;
  }
  function visible(node, meshes) {
    if (!node || !worldVisible(node)) return false;
    const box = new THREE.Box3().setFromObject(node);
    if (box.isEmpty()) return false;
    const lo = box.min.clone().project(camera), hi = box.max.clone().project(camera);
    // Require at least a few pixels at the student's 128px tile resolution.
    if (Math.abs(hi.x-lo.x)*64 < 2 || Math.abs(hi.y-lo.y)*64 < 2) return false;
    for (const x of [.2,.5,.8]) for (const z of [.2,.5,.8]) {
      const point = new THREE.Vector3(
        THREE.MathUtils.lerp(box.min.x, box.max.x, x),
        THREE.MathUtils.lerp(box.min.y, box.max.y, .75),
        THREE.MathUtils.lerp(box.min.z, box.max.z, z));
      const p = point.clone().project(camera);
      if (p.z < -1 || p.z > 1 || Math.abs(p.x) > .98 || Math.abs(p.y) > .98) continue;
      const ray = new THREE.Raycaster();
      ray.layers.mask = camera.layers.mask;
      ray.setFromCamera(new THREE.Vector2(p.x,p.y),camera);
      const hit = ray.intersectObjects(meshes, false)[0];
      if (!hit) continue;
      for (let n = hit.object; n; n = n.parent) if (n === node) return true;
    }
    return false;
  }
  function face(state, heading) {
    return state.robot.heading === heading ? null : turnToward(state.robot.heading, heading);
  }
  function inspectHeading(state) {
    // The fixed dresser position is shared task geometry, not a hidden garment target.
    const cx = dresser.footprint.reduce((a,c) => a+c.x,0)/dresser.footprint.length;
    const cz = dresser.footprint.reduce((a,c) => a+c.z,0)/dresser.footprint.length;
    const dx = cx-state.robot.cell.x, dz = cz-state.robot.cell.z;
    return Math.abs(dx) >= Math.abs(dz) ? (dx >= 0 ? 'east' : 'west') : (dz >= 0 ? 'south' : 'north');
  }
  function alignMovement(state, action, reason) {
    if (action?.type === 'move') {
      const turn = face(state,action.direction);
      if (turn) return { action: turn, reason: 'look_before_move' };
    }
    return {action,reason};
  }
  function label() {
    const state = window.sim.debugState();
    const cellKey = `${state.robot.cell.x},${state.robot.cell.z}`;
    if (cellKey !== lastCell) scanHeadings.clear();
    lastCell = cellKey;
    window.sim.scene.updateMatrixWorld(true);
    camera.updateMatrixWorld(true);
    const meshes = [];
    window.sim.scene.traverse(n => {
      if (n.isMesh && worldVisible(n) && camera.layers.test(n.layers)) meshes.push(n);
    });
    const seen = Object.values(state.garments).filter(g =>
      ['floor','surface'].includes(g.location.kind) &&
      visible(window.sim.room.getObjectByName(`garment_${g.id}`),meshes)).map(g => g.id);
    if (state.step !== lastStep) {
      seenHistory.push(seen); seenHistory = seenHistory.slice(-4); lastStep = state.step;
    }
    const recent = new Set(seenHistory.flat());
    const at = isAtDresser(state,layout), facing = isFacingDresser(state,layout);
    const atInspect = state.robot.cell.x===inspectCell.x && state.robot.cell.z===inspectCell.z;
    const open = openDrawerId(state);
    const previous=window.sim.log().at(-1);
    const inspectedEmpty=previous?.action.type==='pickup' && previous.status==='rejected';
    const justDeposited=previous?.action.type==='drop' && previous.status==='accepted';
    if (lastOpen && !open && at) { drawerIndex = (drawerIndex+1)%4; inspectedDrawers++; }
    lastOpen = open;
    let result;
    if (state.robot.heldItemId) {
      if (!atInspect) {
        const direction=firstMoveToward(layout,state.robot.cell,inspectCell);
        result=alignMovement(state,{type:'move',direction},'approach_central_inspection_pose');
      } else if (!facing) result = {action:face(state,inspectHeading(state)),reason:'inspect_dresser'};
      else result = alignMovement(state,nextOracleAction(state,layout),'carried_visible_garment');
    } else {
      const known = structuredClone(state);
      const wrongVisible = at && facing && open && visible(
        window.sim.room.getObjectByName(`drawer_${open}_contents`),meshes);
      for (const [id,g] of Object.entries(known.garments)) {
        const loose = ['floor','surface'].includes(g.location.kind) && recent.has(id);
        const wrong = wrongVisible && g.location.kind === 'drawer' && g.location.drawer === open &&
          g.location.drawer !== DRAWER_FOR_CATEGORY[g.category];
        if (!loose && !wrong) delete known.garments[id];
      }
      if (at && (open || inspectedDrawers<4) && !atInspect) {
        const direction=firstMoveToward(layout,state.robot.cell,inspectCell);
        result=alignMovement(state,{type:'move',direction},'approach_central_inspection_pose');
      } else if (Object.keys(known.garments).length) {
        result = alignMovement(state,nextOracleAction(known,layout),'target_seen_in_four_frames');
      } else if (at && !facing && (open || inspectedDrawers < 4)) {
        result = {action:face(state,inspectHeading(state)),reason:'inspect_dresser'};
      } else if (at && open) {
        // Contents can be occluded even with a drawer open. Probe every unknown drawer
        // identically; inspect the visibly held garment rather than reading hidden contents.
        result = inspectedEmpty || justDeposited ?
          {action:{type:'close_drawer'},reason:'close_after_inspection_or_deposit'} :
          {action:{type:'pickup'},reason:'probe_open_drawer_for_visual_inspection'};
      } else if (at && inspectedDrawers < 4) {
        result = {action:{type:'open_drawer',drawer:drawers[drawerIndex]},reason:'fixed_order_drawer_search'};
      } else {
        let dest = waypoints[waypoint];
        if (state.robot.cell.x === dest.x && state.robot.cell.z === dest.z) {
          scanHeadings.add(state.robot.heading);
          if (scanHeadings.size < 4) {
            result = {action:{type:'turn',direction:'right'},reason:'fixed_order_visual_scan'};
          } else {
            waypoint = (waypoint+1)%waypoints.length; scanHeadings.clear();
            dest = waypoints[waypoint];
          }
        }
        if (!result) {
          const direction = firstMoveToward(layout,state.robot.cell,dest);
          result = direction ? alignMovement(state,{type:'move',direction},'static_search_route') :
            {action:{type:'turn',direction:'right'},reason:'search_scan'};
        }
      }
    }
    return {...result, visible:seen, recentVisible:[...recent],
      usesHiddenTarget:false, teacher:'visibility-gated inspection expert v3'};
  }
  window.daggerTeacher = {reset,label};
  return {installed:true, waypoints, camera:camera.name};
}
