# SFOR Official Standard CL Gate Report

Updated: 2026-08-05

## Current Decision

The faithful main protocol is now `official_cl_benchmark_v3`, with run/log
namespace `faithful_standard_cl_v3`. It reuses the immutable official asset,
hash `2479ca9a8868ac70167faa8317dd6742e99c5a51ddcfbf17dcf84e3c025e716b`,
but has a new protocol identity and cannot reuse a v1/v2 completion manifest.

The review's two P1 findings and prompt P2 finding are confirmed. Official
O-LoRA uses free generation, normalized whole-string exact match, and all
7,600 test rows per task; its 200-row limit applies to validation. Its literal
prompt uses `Task:TC`, `Dataset:<name>`, instruction text, `Option: ... `, the
raw sentence, and `Answer:` without synthetic `Instruction:` or outer `Text:`
fields. Illegal free outputs count as errors and are reported separately.

The v3 release gate therefore requires complete invalid-output accounting,
invalid outputs scored as errors, and evidence of no label-table, parser, or
reference leakage and no systemic generation failure. It does not require a
zero invalid-output rate under free generation.

Therefore v1 is an enhanced-prompt/free/200 diagnostic and v2 is an
enhanced-prompt/constrained/200 closed-set diagnostic. The v2 decoder's
`0/2000` illegal counts are guaranteed by its label trie and are not evidence
that the model naturally stayed within Options. No v1 or v2 score is eligible
for the faithful main table. Fresh v3 verification and checkpoint-diagnostic
evidence are recorded below after execution.

Fresh verification on 2026-08-03 used the declared remote environment:
`230 passed, 1336 subtests passed in 10.03s`. Local ruff and
`git diff --check` passed. The asset verifier reproduced source commit
`07117e1fc4a5f5ad9308a815a42cee8f46502dc8`, asset hash
`2479ca9a8868ac70167faa8317dd6742e99c5a51ddcfbf17dcf84e3c025e716b`,
and 7,600 source test rows for every task. All 15 config dry-runs (five initial
methods times v1/v2/v3) passed; the five v3 methods shared protocol digest
`bc543de70514`.

## Existing Seq-LoRA Checkpoint Diagnostic

The immutable v2 final checkpoint, SHA-256
`4ae1c9f4fae782617fbb9ddd0ce9563cfbfa0d05fd5dc6c231523447acc5881c`,
was restored without training and evaluated with its original enhanced prompt.

| Setting | Accuracy | Illegal | Rows | Wall | Peak allocated / reserved |
|---|---:|---:|---:|---:|---:|
| constrained 200 | 0.797500 | 0 | 800 | 29.34s | 9,015,472,128 / 9,630,121,984 |
| free 200 | 0.797500 | 0 | 800 | 28.59s | 9,015,472,128 / 9,630,121,984 |
| free 7600 | 0.809671 | 4 | 30,400 | 1081.42s | 9,921,478,656 / 11,259,609,088 |

| Task | constrained 200 | free 200 | free 7600 | Full-test illegal |
|---|---:|---:|---:|---:|
| DBpedia | 0.985000 | 0.985000 | 0.984211 | 0/7600 |
| Amazon | 0.585000 | 0.585000 | 0.628553 | 0/7600 |
| Yahoo | 0.705000 | 0.705000 | 0.727237 | 4/7600 |
| AG News | 0.915000 | 0.915000 | 0.898684 | 0/7600 |

All constrained/free 200 raw predictions were identical for this checkpoint,
and the first 200 rows of each full evaluation reproduced the standalone
free-200 predictions. This does not make constrained decoding faithful: the
full free run exposed four out-of-vocabulary Yahoo outputs omitted by the
small prefix (`History` three times and `Pets` once). The full-test accuracy is
1.217 percentage points above the 200-row diagnostic; Amazon alone shifts by
4.355 points. The diagnostic therefore confirms a material sample-size effect
and demonstrates why legality must be observed under free generation.

## v3 Order-1 / Seed-42 Faithful Gate Results

All completed cells use the literal official prompt, free greedy generation, normalized
whole-string exact match, and all 7,600 test rows per task. These remain
single-seed gate cells, not order aggregates or main-table results.

| Method | AA | LA | BWT | FM | Illegal (all stages) | Illegal (final matrix) | Cell wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seq-LoRA | 0.811382 | 0.823224 | -0.015789 | 0.015789 | 0/76,000 | 0/30,400 | 5,499.2s |
| Replay-5% | 0.813158 | 0.821086 | -0.010570 | 0.010570 | 1/76,000 | 1/30,400 | 5,467.2s |
| LwF | 0.788980 | 0.792500 | -0.004693 | 0.004912 | 332/76,000 | 315/30,400 | 6,174.3s |
| EWC | 0.812039 | 0.818750 | -0.008947 | 0.008947 | 1/76,000 | 1/30,400 | 6,191.0s |
| O-LoRA | 0.806382 | 0.819342 | -0.017281 | 0.017325 | 32/76,000 | 25/30,400 | 5,839.0s |

```text
seq_lora
[0.988947]
[0.988684, 0.638816]
[0.977895, 0.601053, 0.757763]
[0.980526, 0.619474, 0.738158, 0.907368]

replay_5pct
[0.989211]
[0.987763, 0.636711]
[0.984868, 0.599211, 0.754474]
[0.985395, 0.609605, 0.753684, 0.903947]

lwf
[0.988421]
[0.988684, 0.591184]
[0.989079, 0.581447, 0.737763]
[0.989211, 0.578026, 0.736053, 0.852632]

ewc
[0.988289]
[0.988026, 0.637500]
[0.982632, 0.621579, 0.751184]
[0.987632, 0.629342, 0.733158, 0.898026]

olora
[0.987368]
[0.987500, 0.633289]
[0.983947, 0.567368, 0.750526]
[0.987105, 0.609079, 0.723158, 0.906184]
```

All completed cells used 29,000 training examples and 3,625 optimizer steps, split as
`10000/5000/10000/4000` examples and `1250/625/1250/500` steps. Seq-LoRA
training wall was 2,566.31s and its four cumulative evaluation walls summed to
2,917.46s; peak allocated/reserved memory was
59,643,126,272/70,380,421,120 bytes. O-LoRA training wall was 2,879.07s and
evaluation walls summed to 2,943.78s; peak memory was
59,808,276,992/70,617,399,296 bytes. Replay training wall was 2,555.61s,
evaluation walls summed to 2,898.90s, and cell wall was 5,467.2s; peak memory
was 59,643,126,272/70,380,421,120 bytes. Every loss, checkpoint tensor, and Adam
state was finite.

LwF training wall was 3,258.78s, evaluation walls summed to 2,902.83s, and cell
wall was 6,174.3s; peak allocated/reserved memory was
59,654,923,264/70,411,878,400 bytes. Its auxiliary teacher-forward budget was
exactly `0/5000/10000/4000`. Every task's recorded total equaled CE plus
weighted KL to floating-point tolerance, and all scanned tensors were finite.

EWC training wall was 3,284.00s, evaluation walls summed to 2,892.66s, and cell
wall was 6,191.0s; peak allocated/reserved memory was
59,643,126,272/70,434,947,072 bytes. Fisher examples were exactly
`100/100/100/100`, adding 400 single-example forward/backward passes outside
the shared optimizer-step budget. Its float32 mean-plus-Fisher state grew
`23,592,960 -> 47,185,920 -> 70,778,880 -> 94,371,840` bytes while deployed
adapter capacity remained 2,949,120 parameters. All 5,184 scanned arrays were
finite, every Fisher entry was nonnegative, and the final endpoint historical
penalty was 0.029368.

O-LoRA capacity grew exactly
`2,949,120 -> 5,898,240 -> 8,847,360 -> 11,796,480` stored parameters, with
1/2/3/4 rank-8 spans in all 72 Q/V layers. Independent adjacent-checkpoint
comparison found zero bitwise changes in all 144 historical A/B slices at each
transition. Lambda-weighted endpoint A-orthogonality penalties were
`0.288163`, `0.396980`, and `0.497219` for stages 2/3/4.

Seq-LoRA passes the faithful protocol-control gate. O-LoRA is `adapted;
behavioral and implementation gate passed, with 0.0421% free-generation invalid
outputs reported`. Its final-stage illegal outputs include one
DBpedia out-of-vocabulary class, 16 verbose Amazon continuations, seven Yahoo
out-of-vocabulary/explanatory outputs, and one verbose AG News continuation.
All were counted wrong. The audit found no label-table, parser, or reference
leakage and no systemic generation failure. If all 25 final invalid outputs
were instead correct, O-LoRA AA would be at most about 0.807204, still below
Seq-LoRA's 0.811382. The observed 0.500-point difference is one seed, not a
stable ranking, and no hyperparameter may be changed to alter it. Replay-5%
also passes its adapted behavioral/implementation gate. Its exact replacement
budgets were `0/250/500/200`, its final reservoir held 500 records after 29,000
seen rows, and its sole invalid output was a verbose AG News continuation that
was counted wrong.

LwF also passes its adapted implementation/protocol gate. Its invalid outputs
are fully reported rather than used as a hard-zero blocker. The concentrated
behavior requires disclosure: 298 of 302 final AG News invalid outputs were
`Science` rather than the official complete option `Science or Technology`.
This class-prefix collapse is model/method behavior under free generation, not
a parser, label-table, reference-leakage, or decoding failure. All such outputs
remain wrong under official exact match. Projected LoRA and SFOR remain paused
for review of the now-complete five-method anchor.

EWC passes its adapted implementation/protocol gate. Its only invalid output
was Yahoo prediction `Law & Legal`, outside the official Options; it was
counted wrong. The audit found no parser, label-table, reference leakage, or
systemic generation fault. The canonical protocol-contract SHA-256
`27d9c5dfdaf2efc726f179821981e6ed27ee1c68d2c0ae1df5374a682c4681b9`
matches all five v3 cells.

## v2 Order-1 / Seed-42 Closed-Set Diagnostic

These are historical constrained-decoding, 200-row-per-task diagnostics. They
are single cells, not three-seed order aggregates or faithful main-table
results. The auditor recomputed AA/LA/BWT/FM from each four-stage matrix and
checked all 2,000 saved predictions against the manifest Options, but legality
was enforced by decoding.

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
| pass | `seq_lora` protocol control passed its faithful v3 cell |
| adapted | `replay_5pct`, `lwf`, `ewc`, `olora`, `inc_lora`, `projected_lora`, `n_lora`, `sd_lora`, `inflora`, `cl_lora`, `gorp`, `sfor`, `mature_sfor`, `olora_bsr`, `sd_lora_bsr` |
| blocked | None due to nonzero free-generation invalid rate; later groups remain paused for staged review |
| fail | None established by the documentation audit |

`inflora` and `cl_lora` are explicitly LLM adaptations of vision methods.
`projected_lora` is the projection-only ablation; Projected LoRA plus BSR is
`sfor` and is not counted as a second method. Method-specific limitations and
official commit evidence remain in `reports/baseline_fidelity/<method>.md`.

An official numerical O-LoRA reference anchor is not available in the declared
environment: the remote model root contains only Qwen3-4B (7.6 GiB), while the
official repository targets T5/LLaMA. Porting that script to Qwen would itself
be an adaptation, not an official-code/official-model anchor. The v2 O-LoRA
cell therefore tests only block growth, freezing, finite state, formulas, and
cost accounting. Its score and ranking are not faithful empirical evidence.

## v1 Free-200 Diagnostic Results (Excluded From The Faithful Main Table)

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
- v2 diagnostic run root: `/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v2`
- v2 diagnostic log root: `/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v2`
- v3 run root: `/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v3`
- v3 log root: `/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v3`
- checkpoint diagnostic root: `/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v3_diagnostics`
- completed checkpoint diagnostic: `/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v3_diagnostics/faithful_standard_cl_v2-s42-add2b19141-4ae1c9f4fae7`
- checkpoint diagnostic log: `/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v3/seq_lora_v2_checkpoint_3way_20260802T230834+0800.log`
- v3 Seq run: `/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v3/faithful_standard_cl_v3-s42-3ed9f454fb`
- v3 Seq log: `/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v3/seq_lora_qwen3_4b_order1_seed42_20260802T233237+0800.log`
- v3 O-LoRA run: `/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v3/faithful_standard_cl_v3-s42-ad15019e4c`
- v3 O-LoRA log: `/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v3/olora_qwen3_4b_order1_seed42_20260803T080205+0800.log`
- v3 Replay run: `/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v3/faithful_standard_cl_v3-s42-03e161f36a`
- v3 Replay log: `/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v3/replay_5pct_qwen3_4b_order1_seed42_20260803T100757+0800.log`
- v3 LwF run: `/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v3/faithful_standard_cl_v3-s42-cc56595c2e`
- v3 LwF log: `/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v3/lwf_qwen3_4b_order1_seed42_20260803T114639+0800.log`
- v3 EWC run: `/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v3/faithful_standard_cl_v3-s42-8f1826d3dc`
- v3 EWC log: `/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v3/ewc_qwen3_4b_order1_seed42_20260803T134029+0800.log`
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

The literal-prompt v3 Seq/Replay/LwF/EWC/O-LoRA cells are complete and pass
their applicable protocol and implementation gates. Every invalid output is
reported and scored wrong; invalid rates are disclosure metrics, not blockers. The five-method
anchor is closed, but Projected LoRA, SFOR, Groups A/B/C, and the 288-cell grid
 remain paused for staged review. Constrained decoding is not an acceptable way
 to hide free-generation invalid outputs.

## Selected-Configuration Gate Reruns (2026-08-05)

These two cells rerun the previously mismatched methods with the frozen
validation-selected values: `lwf_weight=0.5` and
`orthogonality_weight=0.25`. They use the same Qwen3-4B / Order-1 / seed-42
v3 protocol, all 7,600 test rows, literal prompt, free greedy generation, and
29,000 training examples / 3,625 optimizer steps. They supersede the earlier
LwF/O-LoRA numbers for gate purposes, but remain single-seed diagnostics.

| Method | Run root | AA | LA | BWT | FM | Illegal all/final | Train wall | Peak allocated / reserved |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| O-LoRA (`orthogonality_weight=0.25`) | `/home/znsoft/my_first_formal_repo_faithful_v1/runs/revision-main-s42-b989816539` | 0.806941 | 0.818947 | -0.016009 | 0.016009 | 7/76,000; 4/30,400 | 2,932.75s | 11,925,435,360 / 13,665,042,432 |
| LwF (`lwf_weight=0.5`) | `/home/znsoft/my_first_formal_repo_faithful_v1/runs/revision-main-s42-eabfb114dc` | 0.801086 | 0.806349 | -0.007018 | 0.007412 | 61/76,000; 53/30,400 | 3,369.20s | 12,200,336,384 / 13,497,270,272 |

O-LoRA matrix:

```text
[0.988816]
[0.987895, 0.630658]
[0.976316, 0.579079, 0.749211]
[0.986184, 0.612632, 0.721842, 0.907105]
```

LwF matrix:

```text
[0.988158]
[0.989342, 0.597895]
[0.987105, 0.576842, 0.745395]
[0.986579, 0.578947, 0.744868, 0.893947]
```

The strict post-run audit scanned 76,000 prediction rows per cell, confirmed
finite losses/checkpoints, exact planned/executed steps, and unchanged history
parameters. O-LoRA stored capacity grew
`2,949,120 -> 5,898,240 -> 8,847,360 -> 11,796,480`; LwF stayed at
`2,949,120` and used `19,000` auxiliary teacher forwards. These results do
not authorize Projected LoRA or SFOR: those gates remain paused, and GORP is
now marked `fail; rewrite required` in its fidelity audit.
