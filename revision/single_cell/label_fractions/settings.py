"""Per-dataset coupling strength and classifier for Tables S28-S30."""

CONFIG = {
    "GSE45719": (1, "LR"),
    "GSE59114": (10, "LR"),
    "GSE67835": (44, "RF"),
    "GSE75748cell": (12, "LR"),
    "GSE75748time": (43, "LR"),
    "GSE82187": (23, "KNN"),
    "GSE84133human1": (1, "RF"),
    "GSE84133human2": (4, "LR"),
    "GSE84133human4": (2, "RF"),
    "GSE84133mouse1": (11, "LR"),
    "GSE84133mouse2": (3, "RF"),
    "GSE89232": (14, "LR"),
    "GSE94820": (6, "RF"),
}
DATASETS = tuple(sorted(CONFIG))
