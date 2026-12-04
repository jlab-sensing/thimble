"""Exact leaf-energy distributions for a finite Markov task chain."""

from collections import defaultdict


def leaf_distribution(P, e, start=None, steps=1, dist=None, ndigits=12):
    """Advance the joint (state, running total) distribution by `steps` generations.

    For a Markov chain started at `start`, tracks the joint distribution of
    the current state and the running total

        W = e[s_0] + e[s_1] + ... + e[s_D]

    summed along the path so far. Depth 0 is the root alone, so e[start]
    is always counted.

    Parameters
    ----------
    P : sequence of sequences of float, shape (n, n)
        Row-stochastic transition matrix. P[i][j] is the probability of
        moving from state i to state j. State order must match `e`.
    e : sequence of float, length n
        Weight added to the running total each time a state is visited.
        Any per-state quantity that adds along a path works, and the choice
        of `e` sets what W means:

        - power * duration of each task: total energy the path uses (J)
        - costs[i][j] for tasks the plan puts on capacitor j, leakage otherwise:
          energy drawn from capacitor j alone
          (see callback.py:forecast_brownout)
        - 1 at state i, 0 elsewhere: number of visits to i
          (see callback.py:visit_counts)

        A state with weight 0 still moves the chain; it adds nothing to W.
    start : int, optional
        Index of the root state. Required when `dist` is None; ignored otherwise.
    steps : int, default 1
        Number of generations to advance. steps=0 with dist=None returns
        the depth-0 distribution (the root alone).
    dist : dict[(int, float), float], optional
        Joint distribution returned by a previous call. It must have been
        built with the same `P`, `e` and `ndigits`. If None, a new
        distribution is started at depth 0. Never mutated, so earlier
        distributions stay valid.
    ndigits : int, default 12
        Decimal places to which running totals are rounded, so paths with
        equal totals merge into one key despite float error. The rounding
        is absolute, not relative, so choose it for the scale of `e`.

    Returns
    -------
    dist : dict[(int, float), float]
        Joint distribution after advancing, mapping
        (current state, running total) -> probability. Pass it back in to
        continue. It records neither its depth nor the `e` it was built
        with; the caller keeps track of both.
    marginal : dict[float, float]
        Distribution of the running total over the leaves at this depth,
        summed over current states.

    Notes
    -----
    The number of keys is at most n times the number of distinct totals at
    the current depth. Weights that take only a few values (the visit-count
    and single-capacitor vectors above) keep it small. Many distinct
    real-valued weights can make it grow exponentially with depth.
    """

    if dist is None:
        if start is None:
            raise ValueError("start is required when dist is None")
        dist = {(start, round(e[start], ndigits)): 1.0}
    for _ in range(steps):
        nxt = defaultdict(float)
        for (s, E), p in dist.items():
            for j, pij in enumerate(P[s]):
                if pij > 0:
                    nxt[(j, round(E + e[j], ndigits))] += p * pij
        dist = dict(nxt)
    return dist, marginalize(dist)


def marginalize(dist):
    """Sum a joint (state, energy) distribution over states -> {energy: probability}."""
    out = defaultdict(float)
    for (_, E), p in dist.items():
        out[E] += p
    return dict(out)


def moments(marginal):
    """Mean and variance of a {energy: probability} distribution.
    Variance is computed in centered form to avoid cancellation error."""
    mean = sum(E * p for E, p in marginal.items())
    var = sum((E - mean) ** 2 * p for E, p in marginal.items())
    return mean, var


def sweep(P, e, start, max_depth, ndigits=12):
    """Yield (D, marginal) for D = 0, 1, ..., max_depth, advancing one
    generation at a time so no depth is ever recomputed from the root."""
    dist, marginal = leaf_distribution(P, e, start=start, steps=0, ndigits=ndigits)
    yield 0, marginal
    for D in range(1, max_depth + 1):
        dist, marginal = leaf_distribution(P, e, steps=1, dist=dist, ndigits=ndigits)
        yield D, marginal
