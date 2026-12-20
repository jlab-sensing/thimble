"""Random task chains for the Markov sink (MarkovSinkSM).

A chain is n tasks ``t0 .. t{n-1}`` and an n x n row-stochastic transition
matrix

    P = (1 - epsilon) * C + epsilon * R

where ``C`` is the deterministic cycle ``t_i -> t_{(i + 1) mod n}`` and each
row of ``R`` is drawn from Dirichlet(1) (uniform on the simplex) over the
other n - 1 tasks, so P never loops a task onto itself. epsilon sets how
predictable the chain is:

- epsilon = 0: the deterministic cycle t0 -> t1 -> ... -> t{n-1} -> t0;
- epsilon = 1: every successor drawn from that task's random row of R
  (uniformly random successor distributions).

Task energies are log-uniform in ``energy_range`` (J) and durations uniform in
``duration_range`` (s); a task's cost is its power, energy / duration (W).
The default energy range, 1 mJ to 15 mJ, keeps every task within what one
6.8 mF capacitor can supply in a single run: its usable energy between
v_min = 1.65 V and v_max = 3.2 V is C (v_max^2 - v_min^2) / 2, about 25.6 mJ.
(The MATR tasks use about 1.9 mJ to 7.9 mJ.)
"""

from __future__ import annotations

import numpy as np

from .state_machines import MarkovSinkSM, Task


def random_chain(
    n: int,
    epsilon: float,
    seed=None,
    energy_range: tuple[float, float] = (1e-3, 15e-3),
    duration_range: tuple[float, float] = (0.2, 1.0),
) -> tuple[list[Task], np.ndarray]:
    """n random tasks and their transition matrix P (rows in task order).
    The same seed gives the same chain."""
    if n < 2:
        raise ValueError(f"a chain needs at least 2 tasks, got n={n}")
    if not 0 <= epsilon <= 1:
        raise ValueError(f"epsilon must be in [0, 1], got {epsilon}")
    e_lo, e_hi = energy_range
    d_lo, d_hi = duration_range
    if not 0 < e_lo <= e_hi:
        raise ValueError(f"energy_range must satisfy 0 < low <= high: {energy_range}")
    if not 0 < d_lo <= d_hi:
        raise ValueError(
            f"duration_range must satisfy 0 < low <= high: {duration_range}"
        )

    rng = np.random.default_rng(seed)
    energies = np.exp(rng.uniform(np.log(e_lo), np.log(e_hi), n))
    durations = rng.uniform(d_lo, d_hi, n)
    tasks = [
        Task(cost=float(e / d), duration=float(d), name=f"t{i}")
        for i, (e, d) in enumerate(zip(energies, durations))
    ]

    idx = np.arange(n)
    cycle = np.zeros((n, n))
    cycle[idx, (idx + 1) % n] = 1.0
    rand = np.zeros((n, n))
    for i in range(n):
        rand[i, idx != i] = rng.dirichlet(np.ones(n - 1))
    P = (1 - epsilon) * cycle + epsilon * rand
    return tasks, P


def random_sink(n: int, epsilon: float, seed=None, sink_seed=None, **kw):
    """MarkovSinkSM over random_chain(n, epsilon, seed, **kw); sink_seed seeds
    its successor draws."""
    tasks, P = random_chain(n, epsilon, seed=seed, **kw)
    return MarkovSinkSM(
        tasks, P, seed=sink_seed, name=f"rand-n{n}-eps{epsilon:g}-s{seed}"
    )
