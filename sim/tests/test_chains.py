import numpy as np
import pytest

from sim import state_machines
from sim.chains import random_chain, random_sink

CASES = [(n, eps) for n in (2, 3, 4, 8) for eps in (0.0, 0.3, 1.0)]


@pytest.mark.parametrize("n,eps", CASES)
def test_rows_stochastic_zero_diagonal(n, eps):
    tasks, P = random_chain(n, eps, seed=3)
    assert P.shape == (n, n)
    assert len(tasks) == n
    assert np.all(P >= 0)
    np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(np.diag(P) == 0)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_epsilon_zero_is_cycle(n):
    _, P = random_chain(n, 0.0, seed=11)
    expected = np.roll(np.eye(n), 1, axis=1)  # t_i -> t_{i+1 mod n}
    np.testing.assert_array_equal(P, expected)


def test_same_seed_same_chain():
    t1, P1 = random_chain(6, 0.4, seed=42)
    t2, P2 = random_chain(6, 0.4, seed=42)
    t3, P3 = random_chain(6, 0.4, seed=43)
    assert t1 == t2
    np.testing.assert_array_equal(P1, P2)
    assert t1 != t3
    assert not np.array_equal(P1, P3)


def test_energies_and_durations_in_range():
    e_range, d_range = (2e-3, 9e-3), (0.3, 0.7)
    tasks, _ = random_chain(
        200, 0.5, seed=5, energy_range=e_range, duration_range=d_range
    )
    assert [t.name for t in tasks] == [f"t{i}" for i in range(200)]
    for t in tasks:
        assert d_range[0] <= t.duration <= d_range[1]
        assert e_range[0] <= t.cost * t.duration <= e_range[1] * (1 + 1e-12)


@pytest.mark.parametrize("n,eps", [(1, 0.5), (4, -0.1), (4, 1.5)])
def test_rejects_bad_arguments(n, eps):
    with pytest.raises(ValueError):
        random_chain(n, eps)


def test_random_sink():
    sm = random_sink(5, 0.25, seed=9, sink_seed=1)
    tasks, P = random_chain(5, 0.25, seed=9)
    assert isinstance(sm, state_machines.MarkovSinkSM)
    assert sm.name == "rand-n5-eps0.25-s9"
    assert list(sm.tasks) == tasks
    for i, name in enumerate(sm.TASK_NAMES):
        np.testing.assert_array_equal(sm.transitions[name], P[i])
    assert sm.state == "sleep"
