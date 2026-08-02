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

Fresh verification on 2026-08-02 used the remote training environment and
reported `220 passed in 10.48s`. The official asset verifier reproduced source
commit `07117e1fc4a5f5ad9308a815a42cee8f46502dc8` and asset hash
`2479ca9a8868ac70167faa8317dd6742e99c5a51ddcfbf17dcf84e3c025e716b`.
Ruff is not installed in the remote environment; `uvx ruff check src tests`
passed in the local linked worktree at commit `26131e1`.

## v2 Order-1 / Seed-42 Gate Results

These are single-cell gate results, not three-seed order aggregates and not a
main-table comparison. The strict auditor recomputed AA/LA/BWT/FM from each
four-stage matrix and checked all 2,000 saved predictions against the task's
manifest Options.

| Method | AA | LA | BWT | FM | Illegal | Train / total cell wall | Peak allocated / reserved |
|---|---:|---:|---:|---:|---:|---:|---:|
| seq_lora | 0.79750 | 0.81750 | -0.026667 | 0.026667 | 0/2000 | 2581.11 / 2878.69s | 59,973,825,024 / 69,807,898,624 |
| replay_5pct | 0.81125 | 0.81125 | 0.000000 | 0.000000 | 0/2000 | 2544.71 / 2844.72s | 59,973,825,024 / 69,805,801,472 |
| lwf | 0.79625 | 0.80125 | -0.006667 | 0.008333 | 0/2000 | 3373.48 / 3648.51s | 59,985,622,016 / 69,837,258,752 |
| ewc | 0.80375 | 0.81375 | -0.013333 | 0.013333 | 0/2000 | 3356.29 / 3658.04s | 59,973,825,024 / 69,860,327,424 |
| olora | 0.79125 | 0.80750 | -0.021667 | 0.021667 | 0/2000 | 2884.00 / 3174.09s | 60,138,975,744 / 70,042,779,648 |

```text
seq_lora
[0.990]
[0.990, 0.640]
[0.980, 0.620, 0.725]
[0.985, 0.585, 0.705, 0.915]

replay_5pct
[0.990]
[0.990, 0.630]
[0.985, 0.630, 0.715]
[0.995, 0.605, 0.735, 0.910]

lwf
[0.990]
[0.990, 0.610]
[0.990, 0.615, 0.710]
[0.990, 0.595, 0.705, 0.895]

ewc
[0.990]
[0.990, 0.640]
[0.990, 0.585, 0.715]
[0.990, 0.620, 0.695, 0.910]

olora
[0.990]
[0.990, 0.635]
[0.985, 0.570, 0.695]
[0.985, 0.590, 0.680, 0.910]
```

Every gate cell used `3625` optimizer steps and `29000` training
examples, with per-stage counts `1250/625/1250/500` and
`10000/5000/10000/4000`. Historical parameters were unchanged after every
stage and every recorded loss was finite. All 20 stage checkpoints were also
loaded on CPU: every model/runtime tensor and every Adam moment was finite.
The common model/data/trainer/evaluation/seed/protocol signature matched across
all five cells (SHA-256
`b38da7e66e4c8aa776739c21fae6102f1b7e093ad678d29437dff2c5a413629d`).
Replay replacements were
`0/250/500/200`; LwF auxiliary teacher forwards were
`0/5000/10000/4000`; EWC Fisher examples were `100/100/100/100`. LwF's
recorded total equals CE plus weighted KL at each stage. On a single A100,
total cell wall (training plus generation evaluation) is the available GPU
occupancy proxy; the runner does not sample GPU active cycles, so this report
does not invent a separate hardware GPU-time counter.

O-LoRA capacity grew exactly by one rank-8 Q/V block per task: stored parameter
counts were `2,949,120 -> 5,898,240 -> 8,847,360 -> 11,796,480`, with 1/2/3/4
block spans in every one of the 72 adapted layers. Endpoint lambda-weighted A
orthogonality penalties for stages 2/3/4 were `0.286497`, `0.407755`, and
`0.492200`, all finite. O-LoRA did not exceed Replay-5% in this gate
(`0.79125` versus `0.81125` AA); no hyperparameter was changed to force a
preferred ranking.

## Fidelity Verdicts

| Verdict | Methods |
|---|---|
| pass | `seq_lora` (protocol control); `sfor` (frozen method definition, empirical gate pending) |
| adapted | `inc_lora`, `replay_5pct`, `lwf`, `ewc`, `projected_lora`, `olora`, `n_lora`, `sd_lora`, `inflora`, `cl_lora`, `gorp`, `mature_sfor`, `olora_bsr`, `sd_lora_bsr` |
| blocked / fail | none at documentation audit; empirical release remains gated per method |

`inflora` and `cl_lora` are explicitly LLM adaptations of vision methods.
`projected_lora` is the projection-only ablation; Projected LoRA plus BSR is
`sfor` and is not counted as a second method. Method-specific limitations and
official commit evidence remain in `reports/baseline_fidelity/<method>.md`.

An official numerical O-LoRA reference anchor is not available in the declared
environment: the remote model root contains only Qwen3-4B (7.6 GiB), while the
official repository targets T5/LLaMA. Porting that script to Qwen would itself
be an adaptation, not an official-code/official-model anchor. The v2 O-LoRA
cell therefore tests implementation behavior and trend only; it cannot upgrade
the `adapted` verdict to an exact numerical reproduction.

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
- v2 Seq run: `/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v2/faithful_standard_cl_v2-s42-add2b19141`
- v2 Replay run: `/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v2/faithful_standard_cl_v2-s42-b8191ab54b`
- v2 LwF run: `/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v2/faithful_standard_cl_v2-s42-808fa21373`
- v2 EWC run: `/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v2/faithful_standard_cl_v2-s42-caccd0a008`
- v2 O-LoRA run: `/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v2/faithful_standard_cl_v2-s42-23c8f2c468`
- v2 Seq log: `/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v2/seq_lora_qwen3_4b_order1_seed42_eosfix1.log`
- v2 Replay log: `/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v2/replay_5pct_qwen3_4b_order1_seed42_eosfix1.log`
- v2 LwF log: `/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v2/lwf_qwen3_4b_order1_seed42_eosfix1.log`
- v2 EWC log: `/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v2/ewc_qwen3_4b_order1_seed42_eosfix1.log`
- v2 O-LoRA log: `/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v2/olora_qwen3_4b_order1_seed42_eosfix1.log`

All five closure cells passed strict v2 cell audit and GPU 3 is idle. The next
recommended gate is one `projected_lora` Qwen3-4B/Order-1/seed-42 cell, then
one `sfor` cell only if the first passes. Based on the observed 47-61 minute
total walls plus feature-SVD/BSR overhead, budget roughly 60-90 minutes per
cell. GPU 0 is currently occupied by another user's PID `4070156`, so the
initial pair must remain sequential on GPU 3. Groups B/C and the 288-cell main
grid remain unauthorized pending user confirmation and Group-A single-cell
audits.
