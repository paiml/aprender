## What `apr` does

| Stage | Commands |
|---|---|
| Inference | `apr run`, `apr chat`, `apr serve` |
| Training | `apr finetune`, `apr train`, `apr pretrain`, `apr distill` |
| Model operations | `apr convert`, `apr quantize`, `apr merge`, `apr export`, `apr compile` |
| Inspection | `apr inspect`, `apr validate`, `apr tensors`, `apr diff`, `apr trace`, `apr lint` |
| Profiling | `apr profile`, `apr bench`, `apr qa` |
| Registry | `apr pull`, `apr list`, `apr rm`, `apr publish`, `apr registry` |
| GPU | `apr gpu`, `apr parity`, `apr ptx` |
| Observability | `apr tui`, `apr monitor`, `apr cbtop` |

`apr --help` lists every command, and the [book](book/src/SUMMARY.md) has a chapter for each. The [command tour](docs/command-tour.md) takes one model through them.
