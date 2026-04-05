"""
analysis/sampling.py
--------------------
Implements and compares random, stratified and systematic sampling.
Measures sampling error (mean bias) versus the population.
Pure data functions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from utils.preprocessing import random_sample, stratified_sample, systematic_sample


@dataclass
class SamplingComparison:
    population:   pd.Series
    random:       pd.Series
    stratified:   pd.Series
    systematic:   pd.Series
    feature:      str
    n:            int
    # Bias = |sample_mean - population_mean|
    bias_random:      float
    bias_stratified:  float
    bias_systematic:  float
    # Variance of sample means across repeated draws
    var_random:       float
    var_stratified:   float
    var_systematic:   float


def compare_sampling_methods(
    df: pd.DataFrame,
    feature: str,
    strat_col: str,
    n: int,
    n_reps: int = 50,
    seed: int = 42,
) -> SamplingComparison:
    """
    Draw *n_reps* samples of size *n* from the population using each method.
    Computes mean bias and variance across repetitions to characterise
    each method's statistical properties.

    Parameters
    ----------
    feature   : numeric column to compare
    strat_col : categorical column used for stratification
    n         : sample size
    n_reps    : number of repeated draws (for variance estimation)
    """
    pop = df[feature].dropna()
    pop_mean = pop.mean()

    rand_means, strat_means, sys_means = [], [], []

    for i in range(n_reps):
        r  = random_sample(df, n, seed=seed + i)[feature].dropna()
        st = stratified_sample(df, strat_col, n, seed=seed + i)[feature].dropna()
        sy = systematic_sample(df, n, seed=seed + i)[feature].dropna()
        rand_means.append(r.mean())
        strat_means.append(st.mean())
        sys_means.append(sy.mean())

    # Draw final sample for distribution comparison (fixed seed)
    rand_samp = random_sample(df, n, seed=seed)[feature].dropna()
    strat_samp = stratified_sample(df, strat_col, n, seed=seed)[feature].dropna()
    sys_samp = systematic_sample(df, n, seed=seed)[feature].dropna()

    return SamplingComparison(
        population=pop,
        random=rand_samp,
        stratified=strat_samp,
        systematic=sys_samp,
        feature=feature,
        n=n,
        bias_random=abs(np.mean(rand_means) - pop_mean),
        bias_stratified=abs(np.mean(strat_means) - pop_mean),
        bias_systematic=abs(np.mean(sys_means) - pop_mean),
        var_random=float(np.var(rand_means)),
        var_stratified=float(np.var(strat_means)),
        var_systematic=float(np.var(sys_means)),
    )


def sampling_statistics_table(comp: SamplingComparison) -> pd.DataFrame:
    """Return a comparison table of sampling method properties."""
    pop_mean = comp.population.mean()
    pop_std  = comp.population.std()
    data = {
        "Method":      ["Population", "Random",           "Stratified",           "Systematic"],
        "Mean":        [pop_mean,      comp.random.mean(), comp.stratified.mean(), comp.systematic.mean()],
        "Std Dev":     [pop_std,       comp.random.std(),  comp.stratified.std(),  comp.systematic.std()],
        "Bias":        [0.0,           comp.bias_random,   comp.bias_stratified,   comp.bias_systematic],
        "Variance":    [0.0,           comp.var_random,    comp.var_stratified,    comp.var_systematic],
        "N":           [len(comp.population), comp.n, comp.n, comp.n],
    }
    return pd.DataFrame(data).round(4)
