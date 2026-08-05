# Faithful Standard CL Gate Rerun Addendum / Standard CL 阶段重跑附录

Date: 2026-08-05

## English

The selected-configuration LwF and O-LoRA cells completed on Qwen3-4B Base,
Order-1, seed 42, `official_cl_benchmark_v3`. Both used the literal official
prompt, free greedy generation, the complete 7,600-row test set for each task,
29,000 training examples, and 3,625 optimizer steps. The validation lock values
were `lwf_weight=0.5` and `orthogonality_weight=0.25`.

| Method | Run root | AA | LA | BWT | FM | Illegal all/final | Train wall |
|---|---|---:|---:|---:|---:|---:|---:|
| O-LoRA | `/home/znsoft/my_first_formal_repo_faithful_v1/runs/revision-main-s42-b989816539` | 0.806941 | 0.818947 | -0.016009 | 0.016009 | 7/76000; 4/30400 | 2932.75s |
| LwF | `/home/znsoft/my_first_formal_repo_faithful_v1/runs/revision-main-s42-eabfb114dc` | 0.801086 | 0.806349 | -0.007018 | 0.007412 | 61/76000; 53/30400 | 3369.20s |

Both strict audits passed: 76,000 prediction rows, finite losses and
checkpoints, planned steps equal executed steps, and unchanged historical
parameters. O-LoRA capacity grew from 2,949,120 to 11,796,480 stored
parameters. LwF used 19,000 auxiliary teacher forwards. These are single-seed
gate results, not main-table aggregates. Projected LoRA and SFOR remain paused;
GORP is marked `fail; rewrite required`.

## 中文

选定超参数后的 LwF 与 O-LoRA 单 cell 已完成：Qwen3-4B Base、Order-1、seed 42、
`official_cl_benchmark_v3`，使用官方字面 prompt、free greedy、每个任务完整 7600 条
测试集、29000 条训练样本和 3625 个 optimizer steps。selection lock 选中的参数为
`lwf_weight=0.5` 与 `orthogonality_weight=0.25`。

两项严格审计均通过：每个 cell 扫描 76000 条预测，loss/checkpoint 有限，计划与实际
steps 一致，历史参数没有变化。非法输出按错误计分并完整披露，不作为 hard-zero 阻塞条件。
这两个结果仍是单 seed gate，不是主表聚合结果。Projected LoRA 与 SFOR 继续暂停；GORP
已标记为 `fail; rewrite required`，需要按官方生命周期重写后才能再测。
