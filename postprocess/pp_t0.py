"""t0 decoder: the sigmoid of each label's logit."""

import numpy as np
import pandas as pd
import torch

from data.prepare import ID_COL
from metrics.metric_b1 import pred_col


def sweep_params(cfg):
    """Decoder grid, as post_process_pipeline kwargs; nothing to sweep here."""
    yield {}


def post_process_pipeline(cfg, data: dict, df: pd.DataFrame) -> pd.DataFrame:
    """df's rows in data["idx"] order, plus one probability column per label."""
    rows = df.reset_index(drop=True).iloc[np.asarray(data["idx"])].reset_index(drop=True)
    probs = torch.sigmoid(torch.as_tensor(data["logits"]).float()).numpy()
    return pd.concat([rows, pd.DataFrame(probs, columns=[pred_col(label) for label in cfg.labels])], axis=1)


def write_submission(cfg, pred_df: pd.DataFrame, path) -> pd.DataFrame:
    """id, then each label's prediction under the label's name."""
    out = pred_df[[ID_COL, *map(pred_col, cfg.labels)]].set_axis([ID_COL, *cfg.labels], axis=1)
    out.to_csv(path, index=False)
    return out
