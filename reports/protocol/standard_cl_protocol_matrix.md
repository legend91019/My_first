# Official Standard CL Protocol Matrix

Version: `official_cl_benchmark_v2`

Asset layer: immutable `official_cl_benchmark_v1` files, asset hash `2479ca9a8868ac70167faa8317dd6742e99c5a51ddcfbf17dcf84e3c025e716b`

Status: frozen; the Qwen3-4B/Order-1/seed-42 five-cell implementation gate
passed. Groups A/B/C and the 288-cell grid are not released.

Legacy namespace: `standard_cl_4` remains historical only and is excluded from every new report.

`official_cl_benchmark_v1` used free greedy generation. It remains readable for
historical diagnosis, but is superseded because free generation cannot satisfy
the zero-illegal-label gate. Version 2 changes only the shared evaluation
decoding contract and run namespace; data bytes, prompts, training settings,
labels, task orders, and metrics are unchanged.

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
| Data cap | At most 10,000 train rows/task and 200 test rows/task, preserving official file order | O-LoRA `src/run_uie_lora.py:181-186` defaults and `src/uie_dataset_lora.py:278,305` prefix slicing. Actual source counts are recorded below. This is not the old 2,000/500 HF sampling. |
| Prompt | Literal `Task`, `Dataset`, `Instruction`, `Option`, `Text`, `Answer` fields; options are the fixed task vocabulary | Official collator adds Task/Dataset and builds `Option ... {0} Answer:` (`src/uie_collator.py:54-67`; dataset templates `src/uie_dataset_lora.py:270-315`). The explicit `Instruction:` and `Text:` field names are a Qwen adapter required by this protocol and are golden-tested. |
| Evaluation | Greedy generation constrained to token paths for the fixed manifest Options, ending in EOS; no reference-derived candidates | Official O-LoRA is unconstrained: `src/uie_trainer_lora.py:350-353` calls `generate`, `src/uie_trainer_lora.py:11-30` extracts free text, and `src/run_uie_lora.py:478-500` scores/saves it. `src/evaluation/evaluator.py:487-495` extracts Options only for evaluator/audit utilities. The v2 Qwen adapter supplies `prefix_allowed_tokens_fn` using only `TaskConfig.labels`. |
| Run namespace | `runs/faithful_standard_cl_v2/` and `logs/faithful_standard_cl_v2/` | The v2 protocol hash and resolved decoding field change stable run IDs; neither `standard_cl_4` nor v1 manifests can satisfy completion checks. |

## Evaluation Compatibility Note / 评估兼容性说明

The official O-LoRA repository does not guarantee a legal class label: it uses
unconstrained generation and exact/ROUGE-style string evaluation. The v1 LwF
cell produced 5 illegal outputs among 2,000 evaluated predictions, including
free Hebrew text for a Yahoo example. The parser correctly rejected those
outputs; the failure was at the generation-policy boundary.

Version 2 constrains each generated token to a trie built from that task's
manifest labels plus EOS. It never reads the row reference when constructing
the trie. With the actual Qwen3-4B tokenizer, all 33 label paths are unique,
end in EOS, and use at most 5 tokens, below the frozen 50-token limit. A real
Qwen3-4B/PEFT single-example anchor returned `Office Holder` with zero parse
failures. Because this is an evaluation protocol change, all v1 scores are
diagnostic only and Seq/Replay/LwF restart in the v2 namespace.

## Implementation Gate Evidence / 实现门禁证据

Execution code commit: `26131e1` (`fix: allow eos padding in constrained batches`),
including `7b0b146` (`fix: constrain official CL label generation`). The strict
post-run auditor passed Seq-LoRA, Replay-5%, LwF, EWC, and O-LoRA on
Qwen3-4B/Order-1/seed-42 with zero illegal labels across 2,000 predictions per
cell. Their common model/data/trainer/evaluation/seed/protocol signature is
`b38da7e66e4c8aa776739c21fae6102f1b7e093ad678d29437dff2c5a413629d`.
All 20 stage checkpoints had finite model/runtime tensors and finite Adam
moments. Full matrices, costs, run IDs, and log paths are in the bilingual gate
reports `reports/faithful_standard_cl_gate_{en,zh}.md`.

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

The official `dev.json` and `test.json` files are byte-identical for these four tasks (same SHA-256). The new loader never trains on either file and records this provenance explicitly. The official source’s default evaluation cap is 200 rows, so the frozen run uses the first 200 test rows rather than silently treating all 7,600 rows as a paper-equivalent test set.

### Prompt example / Prompt 示例

The following is the exact formatted input for row 1 of the immutable Amazon
test asset (`label = negative`). The reference is shown below the prompt only
for audit readability; it is not available to the decoding trie.

```text
Task: SC
Dataset: amazon
Instruction: What is the sentiment of the following paragraph? Choose one from the option.
Option: very negative, negative, neutral, positive, very positive
Text: Title: Very fragile...arrived broken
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

The frozen Qwen protocol is an adapted common evaluation contract, not a claim of exact numeric reproduction of T5-large, LLaMA-2, or LLaMA-3 tables. Official data, semantic labels, order definitions, and prompt structure are shared across all methods; method-specific losses and capacity growth remain method-specific and are documented in `reports/baseline_fidelity/`.

旧 `standard_cl_4` runs 使用 HF 原始数据、`amazon_polarity` 二分类、通用 prompt 和自行抽样，今后只能标记为 `task-identity-free numeric-label stress test`，不得进入本矩阵或新主表。
