"""
Voxel-grid likelihood: bins detected binaries into a fixed 4D grid of
(H, delta-magnitude, separation, position-angle) and compares observed
and simulated per-voxel counts with an independent likelihood in each
voxel, marginalized over the simulation's own counting noise (see
voxel_grid_log_likelihood). Summing the voxels recovers the total
detected-count information, and the per-voxel comparison also scores the
*shape* of the simulated population across all four axes.

Bin edges (H_EDGES/DM_EDGES/SEP_EDGES/PA_EDGES below) are fixed constants
by science-team specification, not runprops-driven -- ask before
changing them.

NOTE: separation was specified as 0-2, 2-4, 4-8, 8-16, 16-32 "pixels",
without a pinned-down pixel scale; Population.compute_separation()
produces arcsec. SEP_EDGES converts that spec to arcsec with the HST
WFC3/UVIS plate scale (0.04 arcsec/pixel, common for TNO binary
imaging): same doubling bins, only the units change. Read literally as
arcsec, the first bin (0-2") would hold every binary (they span
~0-1"), leaving this axis unable to constrain the fit; with the
conversion, the Pluto reference's 447 observed separations
(0.09-0.80") spread across the bins as [1, 3, 18, 111, 314].
"""
import numpy as np
from scipy.stats import nbinom

# Position angle: 0-360 deg, 8 equal-width bins.
PA_EDGES = np.linspace(0.0, 360.0, 9)

# Primary absolute magnitude H: -2 to 10, as one wide [-2, 2) bin then
# four width-2 bins.
H_EDGES = np.array([-2.0, 2.0, 4.0, 6.0, 8.0, 10.0])

# Delta magnitude: unit-width bins from 0-4, then [4, 5) and one wide
# [5, 10) bin. [4, 5) is intentionally covered (a literal reading of
# "0-1, 1-2, 2-3, 3-4, 5-10" would skip it).
DM_EDGES = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0])

# Separation in arcsec (see module docstring): the 0-2, 2-4, 4-8, 8-16,
# 16-32 "pixel" bins at the HST WFC3/UVIS plate scale.
SEP_PLATE_SCALE = 0.04  # arcsec/pixel, HST WFC3/UVIS
SEP_EDGES = np.array([0.0, 2.0, 4.0, 8.0, 16.0, 32.0]) * SEP_PLATE_SCALE

GRID_AXES = ("H", "dm", "sep", "pa")
GRID_EDGES = (H_EDGES, DM_EDGES, SEP_EDGES, PA_EDGES)
GRID_SHAPE = tuple(len(edges) - 1 for edges in GRID_EDGES)


def voxel_counts(popu):
    """
    4D histogram of `popu`'s H/dm/sep/pa columns into the fixed
    H_EDGES/DM_EDGES/SEP_EDGES/PA_EDGES grid.

    Rows with any of H/dm/sep/pa NaN (e.g. undetected binaries, or
    singles, which have no sep/pa/dm) are dropped first. Values outside
    every edges' [min, max) range (e.g. sep >= 1.28 arcsec, or exactly
    pa == 360) are silently excluded by numpy.histogramdd.

    Parameters
    ----------
    popu : pd.DataFrame
        Must have columns H, dm, sep, pa -- e.g. a simulated population
        filtered to detected binaries, or an observed/reference table
        with the same columns.

    Returns
    -------
    ndarray, shape GRID_SHAPE
        Float counts per voxel (numpy.histogramdd's native dtype).
    """
    rows = popu.dropna(subset=list(GRID_AXES))
    counts, _ = np.histogramdd(rows[list(GRID_AXES)].to_numpy(dtype=float),
                               bins=GRID_EDGES)
    return counts


def voxel_grid_log_likelihood(simulated_popu, observed_popu=None,
                              n_obs=None, n_realizations=1, alpha=0.5):
    """
    Sum, over every voxel of the fixed 4D (H, dm, sep, pa) grid, the
    log-probability of the observed count given `n_realizations` (K)
    stacked simulated realizations of the observed sample.

    The per-voxel rate lambda (expected detections per realization) is
    only estimated, from the K-realization count
    n_sim ~ Poisson(K * lambda). Marginalizing Poisson(n_obs | lambda)
    over the posterior lambda | n_sim ~ Gamma(n_sim + alpha, rate=K)
    gives a negative binomial,

        n_obs ~ NB(r = n_sim + alpha, p = K / (K + 1)),

    with mean (n_sim + alpha) / K. An empty simulated voxel is then
    penalized only as much as K realizations' worth of evidence
    warrants, instead of a plug-in Poisson's near-infinite penalty, and
    the log-likelihood's noise at fixed parameters shrinks as K grows.

    Parameters
    ----------
    simulated_popu : pd.DataFrame
        Simulated, already-detected binaries pooled over all K
        realizations. Must have columns H, dm, sep, pa.
    observed_popu : pd.DataFrame, optional
        Real observed binaries, same required columns. Ignored if `n_obs`
        is given.
    n_obs : ndarray, shape GRID_SHAPE, optional
        Precomputed voxel_counts(observed_popu), for when the observed
        population is the same across many calls (e.g. every emcee
        likelihood evaluation in a run). Exactly one of
        `observed_popu`/`n_obs` must be given.
    n_realizations : int
        K, the number of realizations of the observed sample pooled into
        `simulated_popu`.
    alpha : float
        Gamma prior shape on each voxel's rate (0.5 ~ Jeffreys); sets how
        heavily an empty simulated voxel is penalized.

    Returns
    -------
    float
        Total log-likelihood.
    """
    if n_obs is None:
        n_obs = voxel_counts(observed_popu)
    n_sim = voxel_counts(simulated_popu)
    k = float(n_realizations)
    return float(np.sum(nbinom.logpmf(n_obs, n_sim + alpha, k / (k + 1.0))))
