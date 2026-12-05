"""Diagnostic recovery states: no generated data is used for model training."""
import argparse
import asyncio
import json
from pathlib import Path
from clean_room_env.browser import BrowserSession


async def check(args,name):
    session=BrowserSession(args.url+'/?batch=1&collect=1')
    await session.start()
    try:
        teacher=Path(__file__).resolve().parents[1]/'python/clean_room_env/learning/dagger_teacher.js'
        await session.evaluate(teacher.read_text())
        setup=await session.evaluate('''async name=>{
          const {DEFAULT_LAYOUT:l}=await import('/layout/default.ts');
          const {DRAWER_FOR_CATEGORY:m}=await import('/sim/state.ts');
          window.sim.reset(1050,1);window.daggerTeacher.reset();
          const s=window.sim.debugState(),g=Object.values(s.garments)[0];
          s.robot.cell={...l.furniture.find(f=>f.type==='dresser').interactionCells[0]};
          s.robot.heading='north';
          const needed=m[g.category],wrong=['top_left','top_right','middle','bottom'].find(d=>d!==needed);
          if(name==='carrying_wrong_drawer_open') {
            g.location={kind:'held'};s.robot.heldItemId=g.id;s.drawers[wrong].open=true;
          } else {
            const d=name==='wrong_drawer_storage'?wrong:needed;
            g.location={kind:'drawer',drawer:d};s.drawers[d].contents=[g.id];s.drawers[d].open=true;
          }
          window.sim.act({type:'turn',direction:'right'});
          return {needed,wrong};
        }''',name)
        records=[]
        for _ in range(256):
            result=await session.evaluate('''()=>{
              const teacher=window.daggerTeacher.label();
              const outcome=window.sim.act(teacher.action);
              return {teacher,outcome,progress:window.sim.task()};
            }''')
            records.append(result)
            if result['progress']['complete']:break
        return dict(name=name,setup=setup,success=records[-1]['progress']['complete'],steps=len(records),records=records)
    finally:
        await session.close()


async def main(args):
    reports=await asyncio.gather(*(check(args,name) for name in
             ['carrying_wrong_drawer_open','wrong_drawer_storage','stored_correctly_drawer_open']))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(reports,indent=2)+'\n')
    print([(r['name'],r['success'],r['steps']) for r in reports],flush=True)
    assert all(r['success'] for r in reports), 'recovery teacher check failed'


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--url',default='http://127.0.0.1:5173')
    p.add_argument('--output',type=Path,required=True)
    asyncio.run(main(p.parse_args()))
