"""Competition metric: ROC AUC per label, averaged over cfg.labels."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def pred_col(label: str) -> str:
    """Column of pred_df holding a label's predicted probability."""
    return f"pred_{label}"


def calc_metric(cfg, pred_df: pd.DataFrame) -> dict[str, float]:
    """Mean AUC as "auc", plus each label's as "auc_<label>"."""
    per_label = {f"auc_{label}": float(roc_auc_score(pred_df[label], pred_df[pred_col(label)])) for label in cfg.labels}
    return {"auc": float(np.mean(list(per_label.values()))), **per_label}
