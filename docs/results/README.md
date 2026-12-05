# Measured experiment results

- [Imitation baseline](imitation.md)
- [PPO at 100k transitions](ppo.md)
- [PPO continuation to 300k transitions](ppo-continuation.md)
- [SmolVLM versus ViT](smolvlm.md)
- [DAgger recovery training](dagger.md)

These reports preserve the measurements and hardware settings of the original runs.
Raw datasets, logs, checkpoints, and videos remain in the local runtime directory;
they are not committed. Existing artifact links point to the original sibling
`runtime/` directory and require those files to be present locally.

Report generators live in `tools/`: `make-report.py`, `make-ppo-report.py`,
`make-ppo-300k-report.py`, `summarize-smolvlm.py`, and `summarize-dagger.py`.
They accept `--runtime`, `--run`, and `--output`. Outputs default to this directory;
links are calculated relative to the output location. Source
`tools/learning-env.sh` before running them so the Python package is available.
For example, with the existing runtime directory configured:

```bash
"$CLEAN_ROOM_RUNTIME/venv/bin/python" tools/summarize-dagger.py
```

See the [experiment guides](../exp/README.md) for reproduction instructions.
