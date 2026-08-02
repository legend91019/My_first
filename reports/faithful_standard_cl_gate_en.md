# SFOR Official Standard CL Gate Report

Updated: 2026-08-02

## Current Decision

The new main protocol is `official_cl_benchmark_v2`, with run/log namespace
`faithful_standard_cl_v2`. Version 2 reuses the exact read-only v1 official
asset, hash `2479ca9a8868ac70167faa8317dd6742e99c5a51ddcfbf17dcf84e3c025e716b`.
Its only protocol change is manifest-Option prefix-constrained greedy decoding.

The official O-LoRA code performs free generation, extracts strings, and uses
exact/ROUGE-style scoring; it does not guarantee that predictions belong to
Options. This caused the five illegal v1 LwF outputs. It was not a label-table,
parser, or test-reference leak. The v2 trie reads only `TaskConfig.labels` and
EOS, never the reference. All 33 label paths are unique under the actual
Qwen3-4B tokenizer, terminate in EOS, and are at most 5 tokens long. A real
Qwen3-4B/PEFT one-example anchor emitted the legal label `Office Holder`.

Verification status: `220 passed, 1336 subtests passed`; ruff passes; official
asset verification, five-method config dry-runs, shared-protocol equality, and
the real-model constrained-generation anchor all pass.

## v1 Diagnostic Results (Excluded From The v2 Main Table)

| Method | AA | LA | BWT | FM | Illegal labels | Training wall | Peak allocated / reserved |
|---|---:|---:|---:|---:|---:|---:|---:|
| seq_lora | 0.80125 | 0.81625 | -0.02000 | 0.023333 | 0/2000 | 2586.09s | 59,973,825,024 / 69,807,898,624 |
| replay_5pct | 0.81375 | 0.81500 | -0.001667 | 0.003333 | 0/2000 | 2614.97s | 59,973,825,024 / 69,805,801,472 |
| lwf | 0.80000 | 0.80500 | -0.006667 | 0.006667 | 5/2000 | 3265.28s | 59,985,622,016 / 69,837,258,752 |

```text
seq_lora
[0.990]
[0.990, 0.630]
[0.980, 0.640, 0.725]
[0.985, 0.610, 0.690, 0.920]

replay_5pct
[0.985]
[0.990, 0.630]
[0.990, 0.620, 0.725]
[0.995, 0.605, 0.735, 0.920]

lwf
[0.990]
[0.990, 0.635]
[0.990, 0.615, 0.710]
[0.990, 0.625, 0.700, 0.885]
```

All three used optimizer steps `1250/625/1250/500` and training examples
`10000/5000/10000/4000`. Replay replacements were `0/250/500/200`; LwF
auxiliary forwards were `0/5000/10000/4000`. The v1 manifest stored CE only.
Version 2 also records per-stage raw KL, weighted KL, total loss, and the
weighted-KL/CE ratio.

## Paths And Gate State

- v1 Seq: `/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v1/faithful_standard_cl_v1-s42-7b581871aa`
- v1 Replay: `/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v1/faithful_standard_cl_v1-s42-4c053f9d32`
- v1 LwF: `/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v1/faithful_standard_cl_v1-s42-b1dfcf53de`
- New run root: `/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v2`
- New log root: `/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v2`

Only `seq_lora -> replay_5pct -> lwf` may now rerun on idle GPU 3. EWC and
O-LoRA remain blocked until all three pass strict cell audit. Groups A/B/C and
the 288-cell main grid are not authorized.
