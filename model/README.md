# Model Assets

Weights are intentionally absent from Git and are never downloaded by a
training command. Install the project, authenticate with Hugging Face when
needed, then run:

```powershell
$env:HF_TOKEN = "your-token"
python model/download.py llama2_7b_hf
python model/verify.py llama2_7b_hf
```

Available aliases are `llama2_7b_hf`, `qwen2_5_1_5b`,
`qwen2_5_3b_instruct`, and `qwen2_5_32b`. The downloader resolves the chosen
official revision once and writes its commit plus file checksums to
`model/lock.json`. LLaMA-2 requires prior acceptance of Meta's license.
