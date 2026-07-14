# 模型资产 / Model Assets

## 中文说明

模型权重不会提交到 Git，训练命令也不会隐式下载权重。安装仓库并在需要时登录
Hugging Face，然后执行：

```powershell
$env:HF_TOKEN = "your-token"
python model/download.py llama2_7b_hf
python model/verify.py llama2_7b_hf
```

可用别名为 `llama2_7b_hf`、`qwen2_5_1_5b`、
`qwen2_5_3b_instruct` 和 `qwen2_5_32b`。下载器只解析一次官方 revision，
并把 commit 与文件校验和写入本地 `model/lock.json`。校验器还检查架构、
hidden size、层数和 tokenizer。LLaMA-2 需要预先接受 Meta 许可证。

## English

Model weights are not committed to Git and are never downloaded implicitly by
a training command. Install the repository, authenticate with Hugging Face
when needed, and run:

```powershell
$env:HF_TOKEN = "your-token"
python model/download.py llama2_7b_hf
python model/verify.py llama2_7b_hf
```

Available aliases are `llama2_7b_hf`, `qwen2_5_1_5b`,
`qwen2_5_3b_instruct`, and `qwen2_5_32b`. The downloader resolves the official
revision once and records its commit and file checksums in local
`model/lock.json`. Verification also checks architecture, hidden size, layer
count, and tokenizer files. LLaMA-2 requires prior acceptance of Meta's
license.
