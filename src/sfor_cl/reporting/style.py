COLORS = {
    "olora": "#D55E00",
    "sfor": "#0072B2",
    "mature_sfor": "#009E73",
    "seqft": "#6B7280",
    "ewc": "#CC79A7",
    "base_svd": "#E69F00",
}


def apply_paper_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )
