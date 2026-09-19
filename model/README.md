# 模型资产 / Model Assets

## 中文说明

模型权重不会提交到 Git，训练也不会自动下载。可用 Qwen3 Dense Base alias，以及用于第二骨干对比的公开 Mistral Base alias：

| Alias | Hugging Face repository | 主协议 |
| --- | --- | --- |
| `qwen3_0_6b_base` | `Qwen/Qwen3-0.6B-Base` | unquantized |
| `qwen3_1_7b_base` | `Qwen/Qwen3-1.7B-Base` | unquantized |
| `qwen3_4b_base` | `Qwen/Qwen3-4B-Base` | unquantized |
| `qwen3_8b_base` | `Qwen/Qwen3-8B-Base` | unquantized |
| `qwen3_14b_base` | `Qwen/Qwen3-14B-Base` | unquantized |
| `qwen3_32b_base` | `Qwen/Qwen3-32B-Base` | optional 4-bit stress test |
| `mistral_7b_base` | `mistralai/Mistral-7B-v0.3` | public, unquantized bf16 second backbone |

逐个下载与校验：

```powershell
python model/download.py qwen3_4b_base
python model/verify.py qwen3_4b_base
```

如果没有显式给 `--revision`，下载器查询当前官方 revision，解析为不可变 commit
后再下载。实际 commit、文件大小与 SHA-256 写入本地 `model/lock.json`。训练只用
本地 snapshot 和 lock，不跟随远端 `main`。本地 revision 不需要与第一次投稿时
完全相同，但同一个三 seed 实验组必须使用同一 lock。

`qwen3_32b_base` 使用 4-bit，不能与 0.6B-14B 的非量化 scaling 曲线混合。
当前第二 backbone 对比使用公开的 `mistral_7b_base`，对应
`mistralai/Mistral-7B-v0.3` Base，使用 unquantized bf16。LLaMA-2 与 Qwen2.5 alias 仅为
`paper/*` 兼容保留。

## English

Weights are Git-ignored and are never downloaded by training. The table above
defines the Qwen3 Dense Base aliases and the public Mistral second-backbone alias.
Download and verify only the snapshots needed for a scheduled recipe.

Without `--revision`, the downloader resolves the current official revision to
an immutable commit and records the commit, file sizes, and SHA-256 hashes in
`model/lock.json`. All seeds in one comparison must use the same lock. Exact
identity with the first-submission snapshot is not claimed or required.

Qwen3-32B is an optional 4-bit stress model and must not be aggregated with the
unquantized 0.6B-14B scaling family. The current second-backbone comparison uses the public `mistral_7b_base`
alias for `mistralai/Mistral-7B-v0.3` Base with unquantized bf16 weights. Legacy
LLaMA-2/Qwen2.5 aliases remain only for the preserved `paper/*` recipes.
