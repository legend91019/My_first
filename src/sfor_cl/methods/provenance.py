from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class MethodProvenance:
    label: str
    repository: str
    commit: str
    adaptation: str = "exact_or_protocol"
    omissions: tuple[str, ...] = ()
    legacy: bool = False


def _internal(label: str) -> MethodProvenance:
    return MethodProvenance(label, "internal:shared-protocol", "v2")


MAIN_PROVENANCE = MappingProxyType(
    {
        "seq_lora": _internal("Sequential LoRA"),
        "inc_lora": _internal("Incremental LoRA"),
        "replay_5pct": _internal("Replay-5%"),
        "lwf": _internal("LwF"),
        "ewc": _internal("EWC"),
        "projected_lora": _internal("Projected LoRA (historical Base-SVD)"),
        "olora": MethodProvenance(
            "O-LoRA",
            "cmnfriend/O-LoRA",
            "07117e1fc4a5f5ad9308a815a42cee8f46502dc8",
        ),
        "n_lora": MethodProvenance(
            "N-LoRA", "PKU-YuanGroup/N-LoRA", "7301afe5f0e3ef68461fda4b0d103dd83b2b6277"
        ),
        "sd_lora": MethodProvenance(
            "SD-LoRA",
            "WuYichen-97/SD-Lora-CL",
            "8bacded6eb44786db071f66fb90a87dd660d94ea",
            "causal_lm_adaptation",
        ),
        "inflora": MethodProvenance(
            "InfLoRA",
            "liangyanshuo/InfLoRA",
            "e08b00edd54f2f10cf2f9826eae7d44fdcb6354b",
            "causal_lm_adaptation",
        ),
        "cl_lora": MethodProvenance(
            "CL-LoRA",
            "JiangpengHe/CL-LoRA",
            "df4e74efe589ca1aa872d3843315ab6851192cf3",
            "causal_lm_adaptation",
            (
                "class_prototype_head",
                "concatenated_visual_feature_classifier",
                "classifier_weight_similarity_reconstruction",
            ),
        ),
        "gorp": MethodProvenance(
            "GORP", "Wcxwcxw/GORP", "d4dbcdde8df6faea54c39823379a3003296fec7f"
        ),
        "sfor": _internal("SFOR"),
        "mature_sfor": _internal("Mature SFOR"),
        "olora_bsr": MethodProvenance(
            "O-LoRA + BSR",
            "internal:shared-protocol",
            "v2",
            legacy=True,
        ),
        "sd_lora_bsr": _internal("SD-LoRA + BSR"),
    }
)

MECHANISM_PROVENANCE = MappingProxyType(
    {
        "projected_lora_wrp": _internal("Projected LoRA + WRP"),
        "projected_lora_freeze_b": _internal("Projected LoRA + Freeze-B"),
        "olora_wrp_diagnostic": _internal("O-LoRA + WRP (diagnostic)"),
        "olora_wrp_only": _internal("O-LoRA + WRP only"),
        "olora_bsr_no_wrp": _internal("O-LoRA + BSR without WRP"),
        "olora_effective_only": _internal(
            "O-LoRA + effective-update drift only"
        ),
        "olora_bsr_clean": _internal("O-LoRA + effective-update drift + WRP"),
    }
)

BOD_BSR_PROVENANCE = MappingProxyType(
    {
        "bod_projected_lora": MethodProvenance(
            "Projected LoRA+BSR",
            "internal:shared-protocol",
            "bod_bsr_v1",
            "bod_bsr_v1_extension",
        ),
        "bod_olora": MethodProvenance(
            "O-LoRA+BSR",
            "internal:shared-protocol",
            "bod_bsr_v1",
            "bod_bsr_v1_extension",
            legacy=True,
        ),
    }
)

METHOD_PROVENANCE = MappingProxyType(
    {
        **dict(MAIN_PROVENANCE),
        **dict(MECHANISM_PROVENANCE),
        **dict(BOD_BSR_PROVENANCE),
    }
)
