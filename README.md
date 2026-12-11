# pagedbench

> pagedbench tells you the cheapest GPU you can serve your MoE model on, and the exact flags to do it.

Mechanically: it picks `--paged-experts-num-resident` (K) for SGLang Paged Experts by
measuring your model on your hardware, then prints a copy-pasteable launch command.

```
pip install -e .
pagedbench --help
```

Three commands: `sweep` (measure), `advise` (recommend K + launch command), `check`
(fail CI on regression).

Under construction toward v0.1.0 — see the [v0.1.0 milestone](https://github.com/vivedly-labs/moefit/milestone/1).
