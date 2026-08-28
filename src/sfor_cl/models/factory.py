import json
from pathlib import Path
from typing import Any

from sfor_cl.config.schema import MethodConfig, ModelConfig
from sfor_cl.runtime.assets import verify_snapshot_lock

FULL_TUNING_METHODS = frozenset({"seqft", "per_task_ft", "mtl", "adaptive_svd_ft"})


def adaptation_mode(method_name: str) -> str:
    return "full" if method_name in FULL_TUNING_METHODS else "lora"


def prepare_model_for_training(model: Any) -> Any:
    """Configure decoder training to avoid retaining unnecessary activations."""
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    return model


def build_model_load_options(
    torch_dtype: Any, *, cuda_available: bool
) -> dict[str, Any]:
    options: dict[str, Any] = {
        "local_files_only": True,
        "torch_dtype": torch_dtype,
        "low_cpu_mem_usage": True,
    }
    if cuda_available:
        options["device_map"] = "auto"
    return options


def load_model_and_tokenizer(
    model_config: ModelConfig,
    method_config: MethodConfig,
    precision: str = "bf16",
) -> tuple[Any, Any]:
    root = Path(model_config.local_root)
    if method_config.name == "gorp" and model_config.quantization != "none":
        raise ValueError("GORP requires an unquantized trainable Q/V base weight")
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
    tokenizer.padding_side = "left"
    try:
        torch_dtype = {
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
        }[precision]
    except KeyError as exc:
        raise ValueError(f"unsupported training precision {precision!r}") from exc
    load_options = build_model_load_options(
        torch_dtype, cuda_available=torch.cuda.is_available()
    )
    if model_config.quantization == "4bit":
        load_options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
    elif model_config.quantization == "8bit":
        load_options["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForCausalLM.from_pretrained(snapshot, **load_options)
    prepare_model_for_training(model)
    if adaptation_mode(method_config.name) == "full":
        if model_config.quantization != "none":
            raise ValueError("full fine-tuning requires an unquantized model")
        model.requires_grad_(True)
        return model, tokenizer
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
