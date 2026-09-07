from collections.abc import Callable
from typing import Any

from sfor_cl.methods.adaptive_svd_ft import AdaptiveSvdFtStrategy
from sfor_cl.methods.base_svd import BaseSvdStrategy
from sfor_cl.methods.bsr import BsrStrategy
from sfor_cl.methods.cl_lora import ClLoraStrategy
from sfor_cl.methods.effective_bsr import EffectiveUpdateBsrStrategy
from sfor_cl.methods.ewc import EwcStrategy
from sfor_cl.methods.gorp import GorpStrategy
from sfor_cl.methods.inc_lora import IncLoraStrategy
from sfor_cl.methods.inflora import InfLoraStrategy
from sfor_cl.methods.lwf import LwfStrategy
from sfor_cl.methods.mature_sfor import MatureSforStrategy
from sfor_cl.methods.n_lora import NLoraStrategy
from sfor_cl.methods.olora import OLoraStrategy
from sfor_cl.methods.references import (
    MtlLoraStrategy,
    MtlStrategy,
    PerTaskFtStrategy,
    PerTaskLoraStrategy,
)
from sfor_cl.methods.replay import ReplayStrategy
from sfor_cl.methods.sd_lora import SdLoraStrategy
from sfor_cl.methods.seq_lora import SeqLoraStrategy
from sfor_cl.methods.seqft import SeqFtStrategy
from sfor_cl.methods.sfor import SforStrategy

METHODS: dict[str, Callable[[], object]] = {
    "seqft": SeqFtStrategy,
    "seq_lora": SeqLoraStrategy,
    "inc_lora": IncLoraStrategy,
    "inflora": InfLoraStrategy,
    "replay": ReplayStrategy,
    "replay_5pct": ReplayStrategy,
    "lwf": LwfStrategy,
    "per_task_ft": PerTaskFtStrategy,
    "mtl": MtlStrategy,
    "per_task_lora": PerTaskLoraStrategy,
    "mtl_lora": MtlLoraStrategy,
    "ewc": EwcStrategy,
    "n_lora": NLoraStrategy,
    "base_svd": BaseSvdStrategy,
    "projected_lora": BaseSvdStrategy,
    "projected_lora_wrp": lambda: SforStrategy(
        wrp=True, freeze_b=False, gradient_projection=True
    ),
    "projected_lora_freeze_b": lambda: SforStrategy(
        wrp=False, freeze_b=True, gradient_projection=True
    ),
    "adaptive_svd_ft": AdaptiveSvdFtStrategy,
    "olora": OLoraStrategy,
    "sfor": lambda: BsrStrategy(BaseSvdStrategy(), "shared"),
    "mature_sfor": MatureSforStrategy,
    "sd_lora": SdLoraStrategy,
    "cl_lora": ClLoraStrategy,
    "gorp": GorpStrategy,
    # Legacy projected-A implementation retained for checkpoint/result compatibility.
    "olora_bsr": lambda: BsrStrategy(OLoraStrategy(), "task_block"),
    "olora_bsr_no_wrp": lambda: BsrStrategy(
        OLoraStrategy(), "task_block", apply_wrp=False
    ),
    "olora_wrp_only": lambda: BsrStrategy(
        OLoraStrategy(),
        "task_block",
        project_a_gradients=False,
        retract_initialization=False,
    ),
    "sd_lora_bsr": lambda: BsrStrategy(SdLoraStrategy(), "task_block"),
    "bod_projected_lora": lambda: EffectiveUpdateBsrStrategy(
        BaseSvdStrategy(), "shared"
    ),
    # Legacy BOD implementation: projected A gradients, initialization retraction,
    # effective-update drift loss, and post-step WRP.
    "bod_olora": lambda: EffectiveUpdateBsrStrategy(
        OLoraStrategy(), "task_block"
    ),
    # Intermediate ablation: legacy A projection + initialization retraction +
    # WRP, with the effective-update drift term disabled.
    "olora_hard_only": lambda: EffectiveUpdateBsrStrategy(
        OLoraStrategy(),
        "task_block",
        lambda_eff=0.0,
        apply_wrp=True,
        project_a_gradients=True,
        retract_initialization=True,
    ),
    "olora_retraction_only": lambda: EffectiveUpdateBsrStrategy(
        OLoraStrategy(),
        "task_block",
        lambda_eff=0.0,
        apply_wrp=False,
        project_a_gradients=False,
        retract_initialization=True,
    ),
    "olora_retraction_projection": lambda: EffectiveUpdateBsrStrategy(
        OLoraStrategy(),
        "task_block",
        lambda_eff=0.0,
        apply_wrp=False,
        project_a_gradients=True,
        retract_initialization=True,
    ),
    "olora_effective_only": lambda: EffectiveUpdateBsrStrategy(
        OLoraStrategy(),
        "task_block",
        apply_wrp=False,
        project_a_gradients=False,
        retract_initialization=False,
    ),
    "olora_bsr_clean": lambda: EffectiveUpdateBsrStrategy(
        OLoraStrategy(),
        "task_block",
        project_a_gradients=False,
        retract_initialization=False,
    ),
    "olora_wrp_diagnostic": lambda: BsrStrategy(
        OLoraStrategy(), "task_block"
    ),
}


def create_method(name: str, config: Any | None = None, *, seed: int = 42) -> Any:
    if config is not None:
        if name == "projected_lora_wrp":
            return SforStrategy(
                wrp=True,
                tau=config.tau,
                k_min=config.k_min,
                max_k=config.max_k,
                freeze_b=False,
                gradient_projection=True,
            )
        if name == "projected_lora_freeze_b":
            return SforStrategy(
                wrp=False,
                tau=config.tau,
                k_min=config.k_min,
                max_k=config.max_k,
                freeze_b=True,
                gradient_projection=True,
            )
        if name == "olora_wrp_diagnostic":
            return BsrStrategy(
                OLoraStrategy(
                    weight=config.orthogonality_weight,
                    base_rank=config.rank,
                ),
                "task_block",
                tau=config.tau,
                k_min=config.k_min,
                max_k=config.max_k,
            )
        if name == "bod_projected_lora":
            return EffectiveUpdateBsrStrategy(
                BaseSvdStrategy(),
                "shared",
                lambda_eff=getattr(config, "bsr_effective_weight", 1.0),
                tau=config.tau,
                k_min=config.k_min,
                max_k=config.max_k,
                wide_max_k=getattr(config, "bsr_wide_max_k", 64),
            )
        if name == "bod_olora":
            return EffectiveUpdateBsrStrategy(
                OLoraStrategy(
                    weight=config.orthogonality_weight,
                    base_rank=config.rank,
                ),
                "task_block",
                lambda_eff=getattr(config, "bsr_effective_weight", 1.0),
                tau=config.tau,
                k_min=config.k_min,
                max_k=config.max_k,
                wide_max_k=getattr(config, "bsr_wide_max_k", 64),
            )
        if name in {
            "olora_hard_only",
            "olora_retraction_only",
            "olora_retraction_projection",
        }:
            return EffectiveUpdateBsrStrategy(
                OLoraStrategy(
                    weight=config.orthogonality_weight,
                    base_rank=config.rank,
                ),
                "task_block",
                lambda_eff=0.0,
                tau=config.tau,
                k_min=config.k_min,
                max_k=config.max_k,
                wide_max_k=getattr(config, "bsr_wide_max_k", 64),
                apply_wrp=name == "olora_hard_only",
                project_a_gradients=name != "olora_retraction_only",
                retract_initialization=True,
            )
        if name in {"olora_effective_only", "olora_bsr_clean"}:
            return EffectiveUpdateBsrStrategy(
                OLoraStrategy(
                    weight=config.orthogonality_weight,
                    base_rank=config.rank,
                ),
                "task_block",
                lambda_eff=getattr(config, "bsr_effective_weight", 1.0),
                tau=config.tau,
                k_min=config.k_min,
                max_k=config.max_k,
                wide_max_k=getattr(config, "bsr_wide_max_k", 64),
                apply_wrp=name == "olora_bsr_clean",
                project_a_gradients=False,
                retract_initialization=False,
            )
        if name == "sfor":
            return BsrStrategy(
                BaseSvdStrategy(),
                "shared",
                tau=config.tau,
                k_min=config.k_min,
                max_k=config.max_k,
            )
        if name == "olora_bsr":
            return BsrStrategy(
                OLoraStrategy(
                    weight=config.orthogonality_weight,
                    base_rank=config.rank,
                ),
                "task_block",
                tau=config.tau,
                k_min=config.k_min,
                max_k=config.max_k,
            )
        if name == "olora_bsr_no_wrp":
            return BsrStrategy(
                OLoraStrategy(
                    weight=config.orthogonality_weight,
                    base_rank=config.rank,
                ),
                "task_block",
                tau=config.tau,
                k_min=config.k_min,
                max_k=config.max_k,
                apply_wrp=False,
            )
        if name == "olora_wrp_only":
            return BsrStrategy(
                OLoraStrategy(
                    weight=config.orthogonality_weight,
                    base_rank=config.rank,
                ),
                "task_block",
                tau=config.tau,
                k_min=config.k_min,
                max_k=config.max_k,
                project_a_gradients=False,
                retract_initialization=False,
            )
        if name == "sd_lora_bsr":
            return BsrStrategy(
                SdLoraStrategy(
                    base_rank=config.rank,
                    gate_initial=config.sd_gate_initial,
                ),
                "task_block",
                tau=config.tau,
                k_min=config.k_min,
                max_k=config.max_k,
            )
        if name == "mature_sfor":
            return MatureSforStrategy(
                max_rank=config.max_rank,
                expansion_step=config.expansion_step,
                wrp=config.wrp,
                tau=config.tau,
                k_min=config.k_min,
                max_k=config.max_k,
            )
        if name == "ewc":
            return EwcStrategy(weight=config.ewc_lambda)
        if name == "olora":
            return OLoraStrategy(weight=config.orthogonality_weight)
        if name == "inc_lora":
            return IncLoraStrategy(base_rank=config.rank)
        if name in {"replay", "replay_5pct"}:
            return ReplayStrategy(
                capacity=config.replay_capacity,
                fraction=config.replay_fraction,
                seed=seed,
            )
        if name == "lwf":
            return LwfStrategy(
                temperature=config.lwf_temperature,
                weight=config.lwf_weight,
            )
        if name == "n_lora":
            return NLoraStrategy(
                l1_weight=config.n_lora_l1_weight,
                base_rank=config.rank,
            )
        if name == "sd_lora":
            return SdLoraStrategy(
                base_rank=config.rank,
                gate_initial=config.sd_gate_initial,
            )
        if name == "inflora":
            return InfLoraStrategy(
                rank=config.rank,
                lambda_start=config.inflora_lambda_start,
                lambda_end=config.inflora_lambda_end,
            )
        if name == "cl_lora":
            return ClLoraStrategy(
                rank=config.rank,
                temperature=config.cl_lora_temperature,
                kd_weight=config.cl_lora_kd_weight,
                specific_orthogonality_weight=(
                    config.cl_lora_specific_orthogonality_weight
                ),
                seed=seed,
            )
        if name == "gorp":
            return GorpStrategy(energy=config.gorp_energy, rank=config.rank)
        if name == "adaptive_svd_ft":
            return AdaptiveSvdFtStrategy(
                minimum_retention_ratio=config.svd_minimum_retention_ratio,
                target_retention_ratio=config.svd_target_retention_ratio,
                sample_budget=config.svd_sample_budget,
                target_modules=config.svd_target_modules,
            )
    try:
        return METHODS[name]()
    except KeyError as exc:
        raise KeyError(
            f"unknown method {name!r}; choose from {sorted(METHODS)}"
        ) from exc
