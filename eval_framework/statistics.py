import numpy as np
from scipy.stats import chi2, binom, wilcoxon
from typing import List, Tuple, Dict, Any

def bootstrap_accuracy_ci(
    correctness_list: List[bool],
    confidence_level: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 42
) -> Tuple[float, float]:
    """Compute the bootstrap confidence interval for accuracy."""
    if not correctness_list:
        return 0.0, 0.0
    
    rng = np.random.default_rng(seed)
    n = len(correctness_list)
    correctness_arr = np.array(correctness_list, dtype=float)
    
    # Draw resamples (shape: n_resamples x n)
    resamples = rng.choice(correctness_arr, size=(n_resamples, n), replace=True)
    boot_means = np.mean(resamples, axis=1)
    
    alpha = 1.0 - confidence_level
    lower_pct = 100.0 * (alpha / 2.0)
    upper_pct = 100.0 * (1.0 - alpha / 2.0)
    
    lower_bound = float(np.percentile(boot_means, lower_pct))
    upper_bound = float(np.percentile(boot_means, upper_pct))
    
    return lower_bound, upper_bound

def bootstrap_paired_difference_ci(
    correctness_a: List[bool],
    correctness_b: List[bool],
    confidence_level: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 42
) -> Tuple[float, float, float]:
    """Compute the mean paired accuracy difference and its bootstrap CI."""
    if len(correctness_a) != len(correctness_b) or not correctness_a:
        return 0.0, 0.0, 0.0
        
    rng = np.random.default_rng(seed)
    n = len(correctness_a)
    diffs = np.array(correctness_a, dtype=float) - np.array(correctness_b, dtype=float)
    mean_diff = float(np.mean(diffs))
    
    resamples = rng.choice(diffs, size=(n_resamples, n), replace=True)
    boot_means = np.mean(resamples, axis=1)
    
    alpha = 1.0 - confidence_level
    lower_pct = 100.0 * (alpha / 2.0)
    upper_pct = 100.0 * (1.0 - alpha / 2.0)
    
    lower_bound = float(np.percentile(boot_means, lower_pct))
    upper_bound = float(np.percentile(boot_means, upper_pct))
    
    return mean_diff, lower_bound, upper_bound

def mcnemar_test(correctness_a: List[bool], correctness_b: List[bool]) -> Dict[str, Any]:
    """Computes McNemar's significance test comparing two models.
    
    Converts correctness lists to a 2x2 contingency table:
                     Model B Correct  Model B Incorrect
    Model A Correct        a                b
    Model A Incorrect      c                d
    """
    if len(correctness_a) != len(correctness_b) or not correctness_a:
        return {"p_value": 1.0, "statistic": 0.0, "method": "none", "contingency_table": [0, 0, 0, 0]}
        
    a = b = c = d = 0
    for val_a, val_b in zip(correctness_a, correctness_b):
        if val_a and val_b:
            a += 1
        elif val_a and not val_b:
            b += 1
        elif not val_a and val_b:
            c += 1
        else:
            d += 1
            
    n_discordant = b + c
    contingency = [a, b, c, d]
    
    if n_discordant == 0:
        return {
            "p_value": 1.0,
            "statistic": 0.0,
            "method": "exact_binomial",
            "contingency_table": contingency
        }
        
    if n_discordant < 25:
        # Use exact binomial test
        k = min(b, c)
        p_val = 2.0 * binom.cdf(k, n_discordant, 0.5)
        p_val = min(1.0, p_val)
        return {
            "p_value": float(p_val),
            "statistic": float(k),
            "method": "exact_binomial",
            "contingency_table": contingency
        }
    else:
        # Use chi-square with Edwards continuity correction
        chi2_stat = ((abs(b - c) - 1.0) ** 2) / n_discordant
        p_val = chi2.sf(chi2_stat, 1)
        return {
            "p_value": float(p_val),
            "statistic": float(chi2_stat),
            "method": "chi_square_continuity_correction",
            "contingency_table": contingency
        }

def wilcoxon_signed_rank_test(scores_a: List[float], scores_b: List[float]) -> float:
    """Perform Wilcoxon signed-rank test on paired category-level accuracies. Returns p-value."""
    if len(scores_a) != len(scores_b) or len(scores_a) < 5:
        return 1.0
    try:
        diffs = np.array(scores_a) - np.array(scores_b)
        if np.all(diffs == 0):
            return 1.0
        stat, p_val = wilcoxon(scores_a, scores_b, alternative="two-sided")
        return float(p_val)
    except Exception:
        return 1.0
