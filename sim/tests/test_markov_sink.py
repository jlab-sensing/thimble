import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np
import pytest

from sim.state_machines import MarkovSinkSM, MATRSinkSM, Task

DATA = Path(__file__).parent / "data"

_spec = importlib.util.spec_from_file_location(
    "make_matr_golden", DATA / "make_matr_golden.py"
)
golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden)

GOLDEN = json.loads((DATA / "matr_golden.json").read_text())


@pytest.mark.parametrize("a,b,seed", golden.CASES)
def test_matr_matches_recorded_python_statemachine_run(a, b, seed):
    expected = GOLDEN["cases"][f"{a},{b},{seed}"]
    assert expected, "fixture case is empty"
    rows = golden.record(MATRSinkSM(a=a, b=b, seed=seed))
    assert len(rows) == len(expected)
    for got, want in zip(rows, expected):
        assert got == want


def six_task_chain():
    tasks = [
        Task(cost=1e-3 * (i + 1), duration=0.1 * (i + 1), name=f"t{i}")
        for i in range(6)
    ]
    P = np.array(
        [
            [0.0, 0.5, 0.2, 0.0, 0.3, 0.0],
            [0.1, 0.0, 0.6, 0.3, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.25, 0.25, 0.0, 0.0, 0.25, 0.25],
            [0.0, 0.0, 0.0, 0.4, 0.0, 0.6],
            [0.7, 0.0, 0.1, 0.0, 0.2, 0.0],
        ]
    )
    return tasks, P


def test_six_task_chain_transition_frequencies_match_P():
    tasks, P = six_task_chain()
    sm = MarkovSinkSM(tasks, P, seed=3)
    assert sm.name == "markov-n6"
    sm.send("wake")
    counts = np.zeros_like(P)
    prev = sm.state
    for k in range(1, 400_000):
        sm.time = k * 0.05
        sm.send("cycle")
        if sm.task_start == sm.time:
            i, j = sm.TASK_NAMES.index(prev), sm.TASK_NAMES.index(sm.state)
            counts[i, j] += 1
            assert sm.load_value == tasks[j].cost
            prev = sm.state
    assert counts.sum(axis=1).min() > 2000
    freq = counts / counts.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(freq, P, atol=0.02)


def walk(sm, start, steps, dt=0.0137):
    out = []
    for k in range(start, start + steps):
        sm.time = k * dt
        sm.send("cycle")
        out.append((sm.state, sm.task_start, sm.load_value))
    return out


def test_pickle_round_trip_mid_task_keeps_state_and_rng_stream():
    sm = MATRSinkSM(a=0.5, b=0.5, seed=11)
    sm.send("wake")
    walk(sm, 0, 300)
    sm.send("pause")
    sm.send("wake")
    walk(sm, 300, 37)
    assert sm.state != "sleep"
    sm.time = 337 * 0.0137
    clone = pickle.loads(pickle.dumps(sm))
    assert (clone.state, clone.history, clone.task_start) == (
        sm.state,
        sm.history,
        sm.task_start,
    )
    assert clone.history is not None
    assert walk(clone, 338, 3000) == walk(sm, 338, 3000)


def test_old_python_statemachine_pickle_state_loads_and_runs():
    old = {
        "_saved_active_state_id": "tx",
        "a": 0.9,
        "b": 0.1,
        "cap": None,
        "load_value": 86.52e-4 * 3.2,
        "model": object(),
        "remaining_time": 0.0,
        "seed": 5,
        "start_configuration_values": ["sleep"],
        "state_field": "state",
        "task_start": 1.0,
        "time": 1.1,
        "transitions": {
            "measure": [0, 1, 0, 0],
            "analyze": [0.9, 0, 0.1, 0],
            "tx": [0, 0, 0, 1],
            "rx": [0.9, 0, 0.1, 0],
        },
    }
    sm = MATRSinkSM.__new__(MATRSinkSM)
    sm.__setstate__(old)
    assert sm.state == "tx"
    assert sm.history is None
    assert sm.name == "MATR"
    assert [t.name for t in sm.tasks] == ["measure", "analyze", "tx", "rx"]
    assert isinstance(sm.transitions["rx"], np.ndarray)
    assert not hasattr(sm, "model")
    name, succ = sm._get_task_state_id()
    assert name == "tx" and succ.tolist() == [[3]]
    sm.time = 1.3
    sm.send("cycle")
    assert sm.state == "rx" and sm.task_start == sm.time
    sm.send("pause")
    sm.send("wake")
    assert sm.state == "rx"
    walk(sm, 200, 2000)

    sleeping = dict(old, _saved_active_state_id="task")
    sm = MATRSinkSM.__new__(MATRSinkSM)
    sm.__setstate__(sleeping)
    assert sm._get_task_state_id()[0] == "sleep"


def test_invalid_P_and_events_raise():
    tasks, P = six_task_chain()
    bad = P.copy()
    bad[0, 1] = 0.6
    with pytest.raises(ValueError):
        MarkovSinkSM(tasks, bad)
    diag = P.copy()
    diag[2] = [0, 0, 0.5, 0.5, 0, 0]
    with pytest.raises(ValueError):
        MarkovSinkSM(tasks, diag)
    sm = MarkovSinkSM(tasks, P, seed=0)
    with pytest.raises(ValueError):
        sm.send("jump")
