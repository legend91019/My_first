import json
from pathlib import Path
from typing import Any

from sfor_cl.config.schema import MethodConfig, ModelConfig
from sfor_cl.runtime.assets import verify_snapshot_lock


def load_model_and_tokenizer(
    model_config: ModelConfig, method_config: MethodConfig
) -> tuple[Any, Any]:
    root = Path(model_config.local_root)
    snapshot = root / model_config.alias
    lock_path = root.parent / "lock.json"
    if not lock_path.exists():
        raise FileNotFoundError(
            f"model is not locked; run python model/download.py {model_config.alias}"
        )
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    try:
        verify_snapshot_lock(snapshot, lock["assets"][model_config.alias])
    except KeyError as exc:
        raise FileNotFoundError(
            f"model is not locked; run python model/download.py {model_config.alias}"
        ) from exc
    try:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Install the ML dependencies before loading a model"
        ) from exc
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    load_options: dict[str, Any] = {
        "local_files_only": True,
        "torch_dtype": "auto",
    }
    if torch.cuda.is_available():
        load_options["device_map"] = "auto"
    if model_config.quantization == "4bit":
        load_options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
    elif model_config.quantization == "8bit":
        load_options["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForCausalLM.from_pretrained(snapshot, **load_options)
    if model_config.quantization != "none":
        model = prepare_model_for_kbit_training(model)
    peft_config = LoraConfig(
        r=method_config.rank,
        lora_alpha=method_config.alpha,
        lora_dropout=method_config.dropout,
        target_modules=list(method_config.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, peft_config), tokenizer
