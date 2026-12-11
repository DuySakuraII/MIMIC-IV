import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar


def nadeau_begio_ttest(scores_a, scores_b, n_train, n_test):
    diffs = np.asarray(scores_a) - np.asarray(scores_b)
    k = len(diffs)
    mean_diff, var_diff = np.mean(diffs), np.var(diffs, ddof=1)

    corrected_se = np.sqrt((1.0 / k + n_test / n_train) * var_diff)
    if corrected_se < 1e-12:
        return 0, 1

    t_stat = mean_diff / corrected_se
    p_val = 2 * stats.t.sf(np.abs(t_stat), df=k - 1)

    return t_stat, p_val

def _compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)

    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1

        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j

    T2 = np.empty(N, dtype=float)
    T2[J] = T

    return T2

