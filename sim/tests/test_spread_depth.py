"""
Checks for depth replanning from the forecast spread (TaskAssigner.depth_schedule
with sigma_max). Place next to callback.py. It runs against the real
leaf_distribution, including the stepping form (steps=1, dist=dist) that
spread_depth and forecast_brownout use.
"""

import types

import numpy as np
import pytest

from .callback import TaskAssigner, spread_depth

E = [1.91e-3, 3.82e-3, 7.89e-3, 5.94e-3]  # M, A, T, R energies (Table workload), J
TASKS = [types.SimpleNamespace(name=n, cost=e, duration=1.0) for n, e in zip("MATR", E)]


def chain(a, b):
    return [
        np.array(r, dtype=float)
        for r in ([0, 1, 0, 0], [a, 0, 1 - a, 0], [0, 0, 0, 1], [1 - b, 0, b, 0])
    ]


def brute_sigma(P, root, d):
    """sigma_d by enumerating every path of d transitions from root."""
    paths = [((root,), 1.0)]
    for _ in range(d):
        paths = [
            (p + (j,), w * P[p[-1]][j])
            for p, w in paths
            for j in range(len(P))
            if P[p[-1]][j] > 0
        ]
    energy = np.array([sum(E[i] for i in p) for p, _ in paths])
    w = np.array([w for _, w in paths])
    return np.sqrt(w @ (energy - w @ energy) ** 2)


def replan_depths(assigner, P, steps=400, seed=0, adaptive=True):
    """Drive depth_schedule along a sampled walk, two callbacks per transition."""
    rng = np.random.default_rng(seed)
    cfg = types.SimpleNamespace(depth=0)
    task, fired = 0, []
    for d in range(steps):
        cfg.depth = d
        for _ in range(2):
            kw = {"root": task, "P": P} if adaptive else {}
            if assigner.depth_schedule(cfg, **kw):
                fired.append((d, task))
        task = rng.choice(len(P), p=P[task])
    return fired


@pytest.mark.parametrize("a,b", [(0.5, 0.5), (0.95, 0.05), (0.05, 0.95)])
@pytest.mark.parametrize("root", range(4))
def test_sigma_matches_enumeration(a, b, root):
    _, sigmas = spread_depth(chain(a, b), E, root, sigma_max=1.0, max_depth=8)
    expected = [brute_sigma(chain(a, b), root, d) for d in range(9)]
    assert np.allclose(sigmas, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("a,b,sigma_max", [(0.5, 0.5, 2e-3), (0.95, 0.05, 2e-3), (0.5, 0.5, 4e-3)])
def test_each_interval_is_spread_depth_from_its_root(a, b, sigma_max):
    P = chain(a, b)
    fired = replan_depths(TaskAssigner([], TASKS, 2, 3, sigma_max=sigma_max), P)
    assert len(fired) > 10
    for (d0, root), (d1, _) in zip(fired, fired[1:]):
        assert d1 - d0 == spread_depth(P, E, root, sigma_max)[0]


def test_fixed_interval_unchanged():
    fired = replan_depths(TaskAssigner([], TASKS, 2, 3), chain(0.5, 0.5), adaptive=False)
    assert [d for d, _ in fired] == list(range(3, 400, 3))


def test_center_reproduces_fixed_depth_two():
    """At a = b = 0.5, any sigma_max in (0, 2.99] mJ replans every 2 transitions
    from a start in Measure, the schedule of the fixed D_depth = 2 runs."""
    P = chain(0.5, 0.5)
    adaptive = replan_depths(TaskAssigner([], TASKS, 2, 2, sigma_max=2.9e-3), P)
    fixed = replan_depths(TaskAssigner([], TASKS, 2, 2), P, adaptive=False)
    assert [d for d, _ in adaptive] == [d for d, _ in fixed]


def test_edges():
    assert spread_depth(chain(0.5, 0.5), E, 0, 0.0)[0] == 1
    deterministic = chain(1.0, 0.0)  # M A M A ...: no spread, so the cap applies
    assert spread_depth(deterministic, E, 0, 1e-6, max_depth=7)[0] == 7
    off = TaskAssigner([], TASKS, 2, 0, sigma_max=1e-3)  # replan_depth <= 0: never
    assert replan_depths(off, chain(0.5, 0.5)) == []
    with pytest.raises(ValueError):
        TaskAssigner([], TASKS, 2, 3, sigma_max=1e-3).depth_schedule(
            types.SimpleNamespace(depth=0)
        )
