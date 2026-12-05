"""Replay one success and failure for the primary SmolVLM and ViT, if available."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import importlib.util
from experiment_paths import RUNTIME
spec = importlib.util.spec_from_file_location('smolvlm_runner', Path(__file__).with_name('run-smolvlm-experiment.py'))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
RUN = RUNTIME/'runs/smolvlm-comparison'


def main(args):
    global RUN
    runner.configure(args)
    RUN = args.run
    tasks = []
    for label in ['smolvlm-42','vit']:
        folder = RUN/'final'/label
        shards = sorted(folder.glob('shard-*/results.json'))
        reports = [json.loads(p.read_text()) for p in shards]
        assert reports, f'no final shards in {folder}'
        for success,name in [(True,'success'),(False,'failure')]:
            candidates = [(p.parent,e) for p,r in zip(shards,reports) for e in r['results'] if e['success'] == success]
            if not candidates:
                continue
            # Reuse an existing representative video whenever one is available.
            recorded = [(path,e) for path,e in candidates if (path/f'seed-{e["seed"]}.mp4').exists()]
            path,episode = (recorded or candidates)[0]
            tasks.append(dict(label=label,outcome=name,checkpoint=reports[0]['checkpoint'],
                              source=str(path/f'seed-{episode["seed"]}.json'), episode=episode,
                              existing_video=str(path/f'seed-{episode["seed"]}.mp4') if recorded else None))

    def replay(gpu,task):
        if task['existing_video']:
            return dict(**task,video=task['existing_video'],validation='existing scored final-episode video')
        output = RUN/'videos'/f'{task["label"]}-{task["outcome"]}'
        runner.evaluate(task['checkpoint'],output,gpu,1,seed_start=task['episode']['seed'],videos=1)
        actual=json.loads((output/f'seed-{task["episode"]["seed"]}.json').read_text())
        expected=json.loads(Path(task['source']).read_text())
        assert actual == expected, f'deterministic replay changed: {output}'
        return dict(**task,video=str(output/f'seed-{task["episode"]["seed"]}.mp4'),
                    validation='replayed episode matches every scored action and outcome exactly')

    def replay_on_gpu(index,gpu):
        return [replay(gpu,task) for task in tasks[index::len(runner.GPUS)]]

    with ThreadPoolExecutor(max_workers=len(runner.GPUS)) as pool:
        futures=[pool.submit(replay_on_gpu,i,gpu) for i,gpu in enumerate(runner.GPUS)]
        records=[record for future in futures for record in future.result()]
    (RUN/'videos.json').write_text(json.dumps(records,indent=2)+'\n')
    for r in records:
        print(r['label'],r['outcome'],r['video'],flush=True)


if __name__ == '__main__':
    main(runner.parser(description=__doc__))
