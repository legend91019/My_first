# Official Standard CL Protocol Matrix

Version: `official_cl_benchmark_v3`

Asset layer: immutable `official_cl_benchmark_v1` files, asset hash `2479ca9a8868ac70167faa8317dd6742e99c5a51ddcfbf17dcf84e3c025e716b`

Status: protocol repaired and code-tested. The Qwen3-4B Seq-LoRA, Replay-5%,
LwF, EWC, and O-LoRA faithful cells passed their applicable protocol and
implementation gates, closing the five-method Order-1/seed-42 anchor.
The staged gates for 13 methods are complete. CL-LoRA is excluded after its
v3 causal-LM adaptation produced `AA=0.460625`, `BWT=-0.467000`, and
`946/7900` invalid validation outputs. The released grid therefore contains
15 methods and 270 cells; it still requires one deployment-bound selection lock.

Legacy namespace: `standard_cl_4` remains historical only and is excluded from every new report.

`official_cl_benchmark_v1` is the historical enhanced-prompt/free-generation
200-row diagnostic. `official_cl_benchmark_v2` is the historical
enhanced-prompt/constrained-generation 200-row closed-set diagnostic. Neither
is a faithful main result. Version 3 uses the literal official prompt, free
greedy generation, normalized whole-string exact match, and all 7,600 test
rows per task. All three identities remain readable and use distinct run IDs.

## Frozen Protocol / 冻结协议

| Item | Frozen value | Evidence and decision |
|---|---|---|
| Tasks | DBpedia, Amazon Review, Yahoo Answers, AG News | O-LoRA p.5 and Appendix A.2/A.3 p.13; official `CL_Benchmark/` assets |
| Order 1 | DBpedia -> Amazon -> Yahoo -> AG News | O-LoRA p.13; GORP p.13; OLieRA p.13; PS-LoRA p.13; SLAO p.30 |
| Order 2 | DBpedia -> Amazon -> AG News -> Yahoo | Same five sources |
| Order 3 | Yahoo -> Amazon -> AG News -> DBpedia | Same five sources |
| Seeds | 42, 2026, 38 | New shared Qwen protocol; papers usually say “three runs” without fixing identical seeds. PS-LoRA explicitly uses 42, 1121, 3407 (p.15), so numbers are not silently claimed as official seed identities. |
| Aggregation | For each order, mean +/- std over the three seeds; report Order-1, Order-2, Order-3, Avg | O-LoRA p.6; GORP p.6; OLieRA p.8; SLAO p.10. Never pool nine cells before order aggregation. |
| Models | Qwen3-4B Base and Qwen3-8B Base | User-approved adaptation. Absolute T5/LLaMA paper scores are not numerically comparable. |
| LoRA rank/targets | rank 8; `q_proj`, `v_proj` | O-LoRA official LLaMA script `src/run_uie_lora.py:115-120` and PEFT mapping; PS-LoRA p.14; SLAO p.22. |
| LoRA scale/dropout | alpha 32, dropout 0.1 | O-LoRA official `src/run_uie_lora.py:380-395`; PS-LoRA p.14 uses scaling 1 at rank 8, and SLAO papers do not give one shared alpha. The frozen value follows the O-LoRA reference implementation and is recorded as a protocol choice. |
| Training | 1 epoch; micro batch 1; accumulation 8; weight decay 0; constant scheduler; warmup 0 | O-LoRA LLaMA script `scripts_llama/order_1.sh:21-36`; SLAO p.22. |
| Learning rate | 1e-4 for every task and method | SLAO p.22 and its SeqLoRA sensitivity p.27 show 1e-4 is stable; O-LoRA code uses 1e-3 only on task 1 and 1e-4 later (`scripts_llama/order_1.sh:21-60`), which is a documented paper/code difference not copied into the shared protocol. |
| Length/generation | max input 512; max output 50; generation max 50; greedy/beam 1 | O-LoRA `scripts_llama/order_1.sh:28-36`, `src/run_uie_lora.py:175-186`; shared unchanged for Qwen. |
| Data cap | DBpedia 10,000, Amazon 5,000, Yahoo 10,000, AG News 4,000 train rows; 7,600 test rows per task | Official builder passes the configured cap only to validation (`src/uie_dataset_lora.py:216-223`) and passes `None` to test (`:224-231`). The old 200-row interpretation confused dev with test. |
| Prompt | Literal official collator serialization: `Task:TC`, `Dataset:dbpedia`, instruction text, `Option: ... `, raw sentence, `Answer:` | `src/uie_collator.py:53-68` plus `src/uie_dataset_lora.py:297-318`. No synthetic `Instruction:` or outer `Text:` field is inserted. Four real first-row prompt SHA-256 values are golden-tested. |
| Evaluation | Free greedy generation; normalized whole-string exact match; non-option output is incorrect and separately reported as illegal | `src/uie_trainer_lora.py:325-369` calls unconstrained `model.generate`; `src/compute_metrics.py:34-49,78-96` applies normalized exact match. Constrained decoding remains only the named v2 auxiliary diagnostic. |
| Run namespace | `runs/faithful_standard_cl_v3/` and `logs/faithful_standard_cl_v3/` | The v3 benchmark, prompt identity, metrics, test caps, protocol hash, and resolved config change stable run IDs; no v1/v2/`standard_cl_4` manifest can satisfy v3 completion checks. |

## Evaluation Compatibility Note / 评估兼容性说明

The official repository deliberately allows illegal free outputs and counts
them wrong. The v1 LwF cell's 5/2,000 illegal outputs are therefore evidence to
report, not a reason to change decoding. v2's label trie is technically valid
as a closed-set ablation but changes the task and makes zero illegal labels a
decoder invariant. All v1 and v2 scores are diagnostic only.

The v3 release criterion is not a zero-invalid-output requirement. Every
invalid output must be counted and reported, invalid outputs must score as
errors, and the audit must find no label-table, parser, or reference leakage
and no systemic generation failure. 等价中文门槛：非法输出必须完整统计，
不存在标签表、parser、reference 泄漏或系统性生成故障，非法输出按错误计分。

## Implementation Gate Evidence / 实现门禁证据

Historical v2 execution commits are `26131e1` and `7b0b146`. Seq-LoRA,
Replay-5%, LwF, EWC, and O-LoRA completed on Qwen3-4B/Order-1/seed-42, but those
numbers are closed-set 200-row diagnostics, not a passed faithful gate. Their
historical common model/data/trainer/evaluation/seed/protocol signature is
`b38da7e66e4c8aa776739c21fae6102f1b7e093ad678d29437dff2c5a413629d`.
All 20 stage checkpoints had finite model/runtime tensors and finite Adam
moments. Full matrices, costs, run IDs, and log paths are in the bilingual gate
reports `reports/faithful_standard_cl_gate_{en,zh}.md`.

Fresh repaired-protocol verification: `230 passed, 1336 subtests passed`; all
15 initial-method v1/v2/v3 config dry-runs and the immutable asset verifier
passed. An evaluation-only restore of the v2 Seq-LoRA checkpoint found
`0.797500` on both constrained-200 and free-200, but `0.809671` on free-7600.
The complete test produced four illegal Yahoo outputs among 30,400 predictions,
all counted wrong. Thus the 200-row prefix materially changes accuracy and can
hide illegal free outputs even when constrained/free happen to agree on that
prefix. Literal-prompt v3 Seq-LoRA and O-LoRA retraining were the next empirical
release gate; their completed results follow.

The v3 Qwen3-4B/Order-1/seed-42 cells are now complete. Seq-LoRA reports
`AA=0.811382`, `LA=0.823224`, `BWT=-0.015789`, `FM=0.015789`, and zero illegal
outputs among 76,000 stage predictions. O-LoRA reports `AA=0.806382`,
`LA=0.819342`, `BWT=-0.017281`, `FM=0.017325`, and 32 illegal outputs among
76,000 stage predictions (25/30,400 in the final matrix). O-LoRA's 72-layer
rank-8 block growth, historical A/B bitwise freezing, finite checkpoints, and
lambda-weighted endpoint penalties all passed. The nonzero free-generation
invalid rate is reported as model behavior: 32/76,000 (0.0421%) across all
stages and 25/30,400 (0.0822%) in the final matrix. It does not block O-LoRA;
constrained decoding is not used to erase it. Even if every final invalid
output were corrected, AA would be at most about 0.807204 and would remain
below Seq-LoRA's 0.811382. This one-seed difference is not a stable ranking and
must not trigger hyperparameter changes. Replay-5% also passed its v3 gate with
`AA=0.813158`, `LA=0.821086`, `BWT=-0.010570`, and `FM=0.010570`. Its one
invalid free-generation output among 76,000 predictions was reported and
counted wrong. The exact replacement budgets were `0/250/500/200`, total
training remained 29,000 examples and 3,625 steps, and all checkpoint/runtime
tensors were finite. LwF passed its implementation/protocol gate with
`AA=0.788980`, `LA=0.792500`, `BWT=-0.004693`, and `FM=0.004912`; it used the
exact `0/5000/10000/4000` teacher-forward budget and all KL/loss identities and
tensors were finite. Its 332/76,000 invalid outputs were counted wrong and
reported. Of these, 298 were final AG News predictions of `Science` instead of
the official full option `Science or Technology`: a method-specific class-prefix
collapse, not a parser, label-table, reference-leakage, or decoding failure.
EWC passed its adapted implementation/protocol gate with `AA=0.812039`,
`LA=0.818750`, `BWT=-0.008947`, and `FM=0.008947`. It used the exact
`100/100/100/100` Fisher budget; all 5,184 scanned state arrays were finite,
all Fisher entries were nonnegative, and its endpoint historical penalties
were nonzero. Its single invalid prediction among 76,000 was reported and
counted wrong. The canonical protocol-contract hash
`27d9c5dfdaf2efc726f179821981e6ed27ee1c68d2c0ae1df5374a682c4681b9`
matches all five v3 cells. Group A remains paused for review of the closed
five-method anchor.

## Official Asset Lock / 官方数据锁

Source repository: `D:/Desktop/Research/my_first/my_first_research/officially_benchmark/O_LoRA/O-LoRA`  
Source commit: `07117e1fc4a5f5ad9308a815a42cee8f46502dc8`  
Source layout: `CL_Benchmark/SC/amazon` and `CL_Benchmark/TC/{dbpedia,yahoo,agnews}`  
Source code license: MIT (repository `LICENSE`).

| Task | Labels | Train rows | Test rows | Train SHA-256 | Test SHA-256 |
|---|---|---:|---:|---|---|
| amazon | very negative; negative; neutral; positive; very positive | 5,000 | 7,600 | `a77b7a84773ea16b...60306e02c05f` | `0e3337b659505456...35154e783fdb6a2` |
| dbpedia | Company; Educational Institution; Artist; Athlete; Office Holder; Mean of Transportation; Building; Natural Place; Village; Animal; Plant; Album; Film; Written Work | 14,000 | 7,600 | `fc5154160947f0c6...dc4d5073` | `971c1a2986683850...2bbe7c255` |
| yahoo | Society & Culture; Science & Mathematics; Health; Education & Reference; Computers & Internet; Sports; Business & Finance; Entertainment & Music; Family & Relationships; Politics & Government | 10,000 | 7,600 | `1debade5e795f4a3...42718fd` | `ef13a28c0e998019...c1c692b` |
| agnews | World; Sports; Business; Science or Technology | 4,000 | 7,600 | `935fe86eb687d3d0...45d7a2a` | `4cbed43bd30eb284...778849` |

The official `dev.json` and `test.json` files are byte-identical for these four tasks (same SHA-256). The new loader never trains on either file and records this provenance explicitly. Official code limits validation to 200 rows but passes `None` for test, so v3 evaluates all 7,600 test rows per task.

### Prompt example / Prompt 示例

The following shows the formatted input for row 1 of the immutable Amazon test
asset (`label = negative`). `<U+0020>` makes the otherwise invisible trailing
space on the `Option:` line explicit; the serialized prompt contains the actual
space, not the marker. The reference is shown below the prompt only for audit
readability; it is not available to generation or scoring setup.

```text
Task:SC
Dataset:amazon
What is the sentiment of the following paragraph? Choose one from the option.
Option: very negative, negative, neutral, positive, very positive<U+0020>
Title: Very fragile...arrived broken
Text: The set is cute, but refrigerator door was broken on arrival and not repairable. The table top and hutch had come apart and required regluing. This set will not stand up to play.

Answer:
```

Reference / 参考答案: `negative`.

## Paper-Specific Differences / 论文差异

| Paper | Relevant evidence | Difference that must remain visible |
|---|---|---|
| O-LoRA | pp.5-6, 12-13; official LLaMA script `scripts_llama/order_1.sh:21-72` | T5: 1 epoch, constant 1e-3, batch 8, dropout 0.1, weight decay 0. LLaMA: task 1 uses 1e-3 then later tasks 1e-4, batch 1/accumulation 8, eval batch 4, alpha 32 in code. |
| GORP | pp.5-8, 12-15 | Trains full-rank and LoRA parameters together; T5 full/LoRA gradient projection is not parameter-matched to PEFT baselines. T5 uses rank 8/full-rank k 8, intermittent update gap 10; LLaMA uses different LR and full-rank gates. |
| OLieRA | pp.6-9, 11-13 | T5 appendix uses 2 epochs, 1e-3, dropout 0.1, weight decay 0; LLaMA order-specific LR/batch/epoch tuples. Multiplicative Lie-group update is method-defining and is not equivalent to additive Qwen LoRA. |
| PS-LoRA | pp.5-8, 12-15 | T5 rank 8/dropout 0.1/scale 1/LR 1e-3/batch 8; LLaMA LR 3e-4/batch 4; standard stability lambda 0.001; post-training magnitude merge is part of the method. Seeds are 42/1121/3407. |
| SLAO | pp.9-12, 22, 27-30 | Uses last fine-tuning point for new B, merges B into a shared adapter, rank 8; LLaMA standard CL uses 1e-4, batch 1/accumulation 8, one epoch. It reports 3 random seeds but does not specify the exact IDs. |

## Interpretation / 解释

The frozen Qwen v3 protocol is an adapted common training contract and a literal reproduction of the official data/prompt/evaluation path, not a claim of numeric equivalence to T5-large, LLaMA-2, or LLaMA-3 tables. Method-specific losses and capacity growth remain documented in `reports/baseline_fidelity/`.

旧 `standard_cl_4` runs 使用 HF 原始数据、`amazon_polarity` 二分类、通用 prompt 和自行抽样，今后只能标记为 `task-identity-free numeric-label stress test`，不得进入本矩阵或新主表。
