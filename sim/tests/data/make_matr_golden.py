"""Record MATRSinkSM task sequences as a regression fixture (matr_golden.json).

Recorded once from the python-statemachine implementation, before the sink moved
to plain Python; test_markov_sink.py replays the same schedule of events on the
current MATRSinkSM and expects the same states, task starts and loads.

Schedule: the node wakes at step 5; every 211 steps it pauses at offset 100 and
wakes at offset 140; every step sends "cycle". Time advances 0.0137 s per step.
"""

import json
import os

from sim.state_machines import MATRSinkSM

CASES = [(a, b, seed) for a, b in ((0.95, 0.03), (0.65, 0.25), (0.5, 0.5), (1.0, 0.0)) for seed in (1, 7, 100)]
STEPS = 20000
DT = 0.0137


def schedule(k):
    """Event sent before the step's "cycle", if any."""
    if k == 5 or (k > 5 and k % 211 == 140):
        return "wake"
    if k > 5 and k % 211 == 100:
        return "pause"
    return None


def record(sm):
    rows, last = [], None
    for k in range(STEPS):
        sm.time = k * DT
        event = schedule(k)
        if event:
            sm.send(event)
        sm.send("cycle")
        row = (sm._get_task_state_id()[0], sm.task_start, sm.load_value)
        if row != last:
            rows.append([k, *row])
            last = row
    return rows


if __name__ == "__main__":
    out = {
        f"{a},{b},{seed}": record(MATRSinkSM(a=a, b=b, seed=seed))
        for a, b, seed in CASES
    }
    path = os.path.join(os.path.dirname(__file__), "matr_golden.json")
    with open(path, "w") as fh:
        json.dump({"steps": STEPS, "dt": DT, "cases": out}, fh)
    print(path, {k: len(v) for k, v in out.items()})
