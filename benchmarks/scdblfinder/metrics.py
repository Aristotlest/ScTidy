"""Alignment-safe benchmark metrics; no missing score is imputed."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score


def evaluate(cell_ids, truth, scores, calls):
    ids = np.asarray(cell_ids, dtype=str)
    y = np.asarray(truth, dtype=object)
    s = np.asarray(scores, dtype=float)
    c = np.asarray(calls, dtype=object)
    if not (len(ids) == len(y) == len(s) == len(c)) or len(set(ids)) != len(ids):
        raise ValueError('cell axis length mismatch or duplicate IDs')
    valid_truth = np.isin(y, ['doublet', 'singlet'])
    assessed = valid_truth & np.isfinite(s)
    yy = (y[assessed] == 'doublet').astype(int)
    ss = s[assessed]
    def metric(fn):
        return float(fn(yy, ss)) if len(np.unique(yy)) == 2 else None
    call_valid = valid_truth & np.isin(c, ['doublet', 'singlet'])
    yc = (y[call_valid] == 'doublet').astype(int)
    cc = (c[call_valid] == 'doublet').astype(int)
    return {'n_cells': len(ids), 'n_labeled': int(valid_truth.sum()), 'n_scored_labeled': int(assessed.sum()),
            'coverage': float(assessed.sum()/valid_truth.sum()) if valid_truth.sum() else None,
            'prevalence': float(np.mean(y[valid_truth] == 'doublet')) if valid_truth.sum() else None,
            'scored_prevalence': float(np.mean(yy)) if len(yy) else None,
            'score_coverage': float(assessed.sum()/valid_truth.sum()) if valid_truth.sum() else None,
            'call_scored_cells': int(call_valid.sum()),
            'missing_score_labeled': int(valid_truth.sum()-assessed.sum()),
            'missing_call_labeled': int(valid_truth.sum()-call_valid.sum()),
            'missing_call_fraction': float((valid_truth.sum()-call_valid.sum())/valid_truth.sum()) if valid_truth.sum() else None,
            'average_precision': metric(average_precision_score), 'auroc': metric(roc_auc_score),
            'precision': float(precision_score(yc, cc)) if len(yc) and cc.sum() else None,
            'recall': float(recall_score(yc, cc)) if len(yc) and yc.sum() else None,
            'f1': float(f1_score(yc, cc)) if len(yc) and (yc.sum() or cc.sum()) else None,
            'call_fraction': float(cc.mean()) if len(cc) else None,
            'call_coverage': float(call_valid.sum()/valid_truth.sum()) if valid_truth.sum() else None}
