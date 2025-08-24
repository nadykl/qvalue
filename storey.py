import warnings
import numpy as np

AnyRandom = None | int | np.random.RandomState | np.random.Generator


def get_rng(seed: AnyRandom = None) -> np.random.Generator:
    """Initialize a NumPy random number generator."""
    try:
        if isinstance(seed, np.random.RandomState):
            return np.random.default_rng(seed._bit_generator)
        else:
            return np.random.default_rng(seed)
    except Exception:
        warnings.warn(
            "Could not initialize a random number generator. "
            "Falling back to numpy's RNG with constant seed 0."
        )
        return np.random.default_rng(seed=0)


def storey_pi0(
    pvals: np.ndarray,
    bagging: bool = False,
    sample_size: int = 10_000,
    n_repeats: int = 100,
    seed: AnyRandom = 0,
):
    """
    Estimate pi0, the proportion of true null hypotheses,
    using Storey's method.

    Parameters
    ----------
    pvals : array-like
        Collection of p-values in [0, 1].
    bagging : bool, default False
        If True and the number of p-values is larger than `sample_size`,
        average the pi0 estimate over `n_repeats` random subsamples
        (a simple bootstrap/bagging scheme).
    sample_size : int, default 10_000
        Subsample size when `bagging=True`.
        Ignored if len(pvals) <= sample_size.
    n_repeats : int, default 100
        Number of subsamples when `bagging=True`.
        Ignored if len(pvals) <= sample_size.
    seed : None | int | RandomState | Generator, default 0
        Seed or RNG for reproducibility.

    Returns
    -------
    float
        Estimated pi0 (ideally in [0, 1]). Values slightly outside [0, 1]
        can occur due to smoothing; caller may clip or fall back to BH.
    """
    from scipy.interpolate import UnivariateSpline

    pvals = np.asarray(pvals)
    if len(pvals) < 100:
        warnings.warn(
            "storey_pi0: Fewer than 100 p-values" \
            " may lead to unreliable pi0 estimates.",
        )
    if not bagging or len(pvals) <= sample_size:
        sample_size = len(pvals)
        n_repeats = 1
    rng = get_rng(seed)
    kappa = np.arange(0, 0.96, 0.01)
    # Helpers:
    # sample without replacement
    subsample = lambda a: rng.choice(a, size=sample_size, replace=False)
    # counts of p >= kappa for all kappa (reverse cumulative histogram)
    reverse_accumulated_hist = lambda a: np.cumsum(
        np.histogram(a, bins=np.append(kappa, 1.0))[0][::-1]
    )[::-1]
    # empirical pi(kappa) = proportion of p-values ≥ kappa (normalized)
    pik = lambda ps: reverse_accumulated_hist(ps) / (len(ps) * (1 - kappa))
    # smooth pi(kappa) over kappa and evaluate at 1.0
    cubic_spline_at_1 = lambda y: float(
        UnivariateSpline(kappa, y, k=3, s=None, ext=0)(1.0)
    )
    # Average over repeats (bagging) for stability on large datasets
    pi0 = (
        sum(cubic_spline_at_1(pik(subsample(pvals))) for _ in range(n_repeats))
        / n_repeats
    )
    return pi0


def qvalue(
    pvals: np.ndarray,
    pi0: float | None = None,
    bagging: bool = False,
    sample_size: int = 10_000,
    n_repeats: int = 100,
    seed: AnyRandom = 0,
) -> np.ndarray:
    """
    Compute Storey q-values (FDR-adjusted p-values).

    Parameters
    ----------
    pvals : array-like
        Collection of p-values in [0, 1].
    pi0 : float or None, default None
        If None, pi0 is estimated using `storey_pi0`.
        If provided, it is used as-is.
    bagging : bool, default False
        Passed to `storey_pi0` when `pi0` is None.
    sample_size : int, default 10_000
        Passed to `storey_pi0` when `pi0` is None.
    n_repeats : int, default 100
        Passed to `storey_pi0` when `pi0` is None.
    seed : None | int | RandomState | Generator, default 0
        Random seed/RNG for pi0 estimation when needed.

    Returns
    -------
    np.ndarray
        Array of q-values aligned with the input order, clipped to [0, 1].

    Notes
    -----
    If `pi0` ends up outside [0, 1]
    due to estimation noise, we fall back to 1.0,
    which reduces to the Benjamini–Hochberg (BH) procedure.
    """
    pvals = np.ravel(np.asarray(pvals))
    m = len(pvals)
    if m < 2:
        return pvals
    
    # Sort p-values and keep original indices
    argsorted = np.argsort(pvals)
    pvals = pvals[argsorted]

    # Estimate pi0 if not supplied
    if pi0 is None:
        pi0 = storey_pi0(
            pvals,
            bagging=bagging,
            sample_size=sample_size,
            n_repeats=n_repeats,
            seed=seed,
        )

    # Guard: if pi0 is out of range, default to BH (pi0 = 1)
    if pi0 < 0 or pi0 > 1:
        pi0 = 1
    
    # Storey q-values
    rank = np.arange(1, m + 1)
    qvals = (pi0 * m * pvals) / rank
    # Enforce monotonicity from the right
    np.minimum.accumulate(qvals[::-1], out=qvals[::-1])

    # Map back to original order and clip to [0, 1]
    np.put_along_axis(qvals, argsorted, values=qvals.copy(), axis=-1)
    return np.clip(qvals, 0, 1)

