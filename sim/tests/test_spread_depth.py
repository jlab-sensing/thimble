"""
Checks for depth replanning from the forecast spread (TaskAssigner.depth_schedule
with sigma_max), and for the chain learner in LeacSimConfig (exit windows,
posterior means, planner rows). Place next to callback.py. It runs against the
real leaf_distribution, including the stepping form (steps=1, dist=dist) that
spread_depth and forecast_brownout use. The learner tests build LeacSimConfig
without its __init__ (no presolve, no SPICE) and drive callback() with a scripted
state machine and fake capacitors.
"""

import types

import numpy as np
import pytest

from .callback import LeacSimConfig, TaskAssigner, spread_depth, tasks_from_sm, trajectories
from .models import SMSink, SwitchedComponent
from .state_machines import MATRSinkSM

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


# ----------------------------------------------------------------------
# Chain learner: exit windows, posterior means, planner rows
# ----------------------------------------------------------------------

NAMES = ("measure", "analyze", "tx", "rx")  # task order of chain(), M, A, T, R
M_, A_, T_, R_ = range(4)


class _Switch:
    def connect(self, line):
        pass

    def disconnect(self, line):
        pass


class _Sink(_Switch):
    def run_sm(self):
        pass


class _Cap(_Switch):
    def __init__(self, voltage):
        self.voltage, self.v_min, self.v_max = voltage, 1.65, 3.2
        self.leakage, self.farads = 0.0, 2.2e-3

    @property
    def energy(self):
        return 0.5 * self.farads * self.voltage**2

    @property
    def min_energy(self):
        return 0.5 * self.farads * self.v_min**2


class _ScriptedSM:
    """Stands in for MATRSinkSM. A test sets `state` before each callback
    (initially the first scripted state); pause and wake act as the real chart
    does, wake resuming the paused task, or Measure the first time. Records the
    events callback sends."""

    successors = {"measure": [A_], "analyze": [M_, T_], "tx": [R_], "rx": [M_, T_], "sleep": []}

    def __init__(self, transitions, script):
        self.transitions = transitions
        self.state, self.history = (script[0] if script else None), None
        self.time, self.task_start, self.events = 0.0, 0.0, []

    def _get_task_state_id(self):
        return self.state, self.successors.get(self.state, [])

    def send(self, event):
        self.events.append(event)
        if event == "pause":
            self.history, self.state = self.state, "sleep"
        elif event == "wake":
            self.state = self.history or "measure"


def make_config(chain_estimate="true", a_window=32, b_window=32, prior=(1.0, 1.0),
                script=(), a=0.5, b=0.5, airbag=False):
    """LeacSimConfig with Measure and Analyze on capacitor 0, Transmit and Receive
    on capacitor 1, and no replanning (replan_depth = 0)."""
    cfg = object.__new__(LeacSimConfig)
    tasks = [types.SimpleNamespace(name=n, cost=e, duration=1.0) for n, e in zip(NAMES, E)]
    cfg.caps, cfg.src, cfg.sink = [_Cap(3.0), _Cap(3.0)], _Switch(), _Sink()
    cfg.assigner = TaskAssigner(cfg.caps, tasks, 2, 0)
    cfg.sm = _ScriptedSM({n: r for n, r in zip(NAMES, chain(a, b))}, script)
    cfg.assignment = np.array([1, 1, 1, 0, 1, 0, 0, 1, 0, 1], dtype=float)
    cfg.presolve_assignment = cfg.assignment.copy()
    cfg.replan_trigger, cfg.harvest_routing, cfg.charge_band = "depth", "fallback", 0.05
    cfg._full, cfg._fed_task = set(), None
    cfg.wake_rule, cfg.wake_margin = "vmax", 1.1
    cfg.forecast_horizon, cfg.visit_rule, cfg.visit_depth = 1, "one", 2
    cfg.replan_fallback, cfg.replan_fallbacks = "presolve", 0
    cfg.last_substate, cfg.depth, cfg.full_lap = None, 0, 0
    cfg.airbag, cfg.airbag_replans = airbag, 0
    cfg._set_chain_estimate(chain_estimate, a_window, b_window, prior, prior)
    cfg._reset_exits()
    return cfg


def test_callback_records_each_exit_once_including_entry_into_empty_capacitor():
    # (task state, voltage of capacitor 1, which runs Transmit and Receive)
    steps = [
        ("measure", 3.0), ("analyze", 3.0), ("analyze", 3.0),
        ("tx", 1.0),                     # empty on entry: callback pauses
        ("sleep", 2.0), ("sleep", 3.2),  # full at 3.2 V: callback wakes Transmit
        ("tx", 3.0),                     # resumed after waking, not a new transition
        ("rx", 3.0), ("measure", 3.0), ("analyze", 3.0), ("measure", 3.0),
        ("analyze", 3.0), ("tx", 3.0), ("rx", 3.0), ("tx", 3.0), ("rx", 3.0),
        ("measure", 3.0),
    ]
    cfg = make_config(script=[s for s, _ in steps])
    for k, (s, v) in enumerate(steps):
        cfg.sm.state = s
        cfg.caps[1].voltage = v
        cfg.callback(0.1 * (k + 1))
    assert cfg.sm.events == ["pause", "wake"]
    assert list(cfg.a_exits) == [0, 1, 0]  # A->T (paused on entry), A->M, A->T
    assert list(cfg.b_exits) == [0, 1, 0]  # R->M, R->T, R->M
    assert cfg.depth == 12 and cfg.full_lap == 2


def test_window_keeps_last_outcomes_and_posterior_mean():
    cfg = make_config("learned", a_window=4, prior=(2.0, 3.0))
    for active in ["measure", "measure", "tx", "measure", "tx", "tx"]:
        cfg.last_substate = "analyze"
        cfg._record_transition(active)
    assert list(cfg.a_exits) == [0, 1, 0, 0]
    a_hat, b_hat = cfg.posterior_ab()
    assert a_hat == pytest.approx((2 + 1) / (2 + 3 + 4))
    assert b_hat == pytest.approx(2 / 5)  # empty window: the prior mean


def test_learned_rows_leave_the_state_machine_untouched():
    cfg = make_config("learned")
    cfg.a_exits.extend([1, 1, 1, 0])
    cfg.b_exits.append(1)
    true_rows = {n: np.array(r, copy=True) for n, r in cfg.sm.transitions.items()}
    rows = cfg._transition_rows()
    assert rows[A_][M_] == pytest.approx(4 / 6) and rows[A_][T_] == pytest.approx(2 / 6)
    assert rows[R_][T_] == pytest.approx(2 / 3) and rows[R_][M_] == pytest.approx(1 / 3)
    assert np.allclose([r.sum() for r in rows], 1.0)
    assert np.array_equal(rows[M_], true_rows["measure"]) and np.array_equal(rows[T_], true_rows["tx"])
    for r in rows:
        r[:] = -1.0  # the planner's rows are its own
    for n in NAMES:
        assert np.array_equal(cfg.sm.transitions[n], true_rows[n])


def test_true_and_fixed_estimates():
    true_cfg = make_config("true", a=0.95, b=0.05)
    rows = true_cfg._transition_rows()
    assert all(np.array_equal(r, true_cfg.sm.transitions[n]) for r, n in zip(rows, NAMES))
    assert all(r is not true_cfg.sm.transitions[n] for r, n in zip(rows, NAMES))
    rows = make_config((0.9, 0.2), a=0.5, b=0.5)._transition_rows()
    assert rows[A_][M_] == pytest.approx(0.9) and rows[R_][T_] == pytest.approx(0.2)


def test_estimate_keeps_the_certificate_trajectories():
    """Positive pseudo-counts keep a-hat and b-hat in (0, 1), so the planner's
    rows have the true rows' nonzero entries (the proposition of Sec. learning)."""
    cfg = make_config("learned", prior=(1e-3, 1e-3))
    cfg.a_exits.extend([1] * 32)
    cfg.b_exits.extend([0] * 32)
    learned, true = cfg._transition_rows(), chain(0.5, 0.5)
    for root in range(4):
        assert trajectories(learned, root, 2) == trajectories(true, root, 2)


@pytest.mark.parametrize("kwargs", [
    {"chain_estimate": "lerned"},
    {"chain_estimate": (1.0, 0.5)},
    {"a_window": 0},
    {"prior": (0.0, 1.0)},
])
def test_bad_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        make_config(**kwargs)


# ----------------------------------------------------------------------
# Execution rule and airbag (LeacSimConfig._can_finish, _airbag_replan)
# ----------------------------------------------------------------------


def _entering_tx(airbag, v0, v1):
    """A config whose state machine has just moved from Analyze into Transmit,
    with capacitor 0 (Measure, Analyze) at v0 and capacitor 1 (Transmit,
    Receive) at v1. Transmit draws 7.89 mJ over 1 s."""
    cfg = make_config(script=["tx"], airbag=airbag)
    cfg.last_substate = "analyze"
    cfg.caps[0].voltage, cfg.caps[1].voltage = v0, v1
    return cfg


def test_execution_check_counts_leakage():
    cfg = make_config()
    cfg.sm.time = cfg.sm.task_start = 0.0  # Transmit about to start
    cap = cfg.caps[1]
    cap.voltage = np.sqrt(2 * (cap.min_energy + 7.95e-3) / cap.farads)  # 7.95 mJ usable
    assert cfg._can_finish("tx", cap)  # draw alone: 7.89 mJ fits
    cap.leakage = 3e-5  # about 0.09 mJ more over 1 s at ~3.15 V
    assert not cfg._can_finish("tx", cap)


def test_airbag_replans_onto_a_capacitor_that_can_finish():
    cfg = _entering_tx(airbag=True, v0=3.2, v1=2.0)  # 8.27 mJ usable on 0, 1.41 on 1
    moved = np.array([1, 1, 1, 0, 1, 0, 1, 0, 0, 1], dtype=float)  # Transmit to capacitor 0
    roots = []
    cfg.assigner.assign = lambda *a, **k: roots.append(k["root"]) or {"status": "OPTIMAL", "solution": moved}
    cfg.callback(0.1)
    assert roots == [T_] and cfg.airbag_replans == 1
    assert cfg.sm.events == [] and cfg.sm.cap is cfg.caps[0]
    assert list(cfg.a_exits) == [0]  # the exit is still recorded once


def test_airbag_pauses_if_the_new_map_still_cannot_finish():
    cfg = _entering_tx(airbag=True, v0=3.2, v1=2.0)
    same = cfg.assignment.copy()
    cfg.assigner.assign = lambda *a, **k: {"status": "OPTIMAL", "solution": same}
    cfg.callback(0.1)
    assert cfg.airbag_replans == 1 and cfg.sm.events == ["pause"]


def test_airbag_pauses_without_a_solve_when_no_capacitor_can_help():
    cfg = _entering_tx(airbag=True, v0=2.0, v1=2.0)
    cfg.assigner.assign = lambda *a, **k: pytest.fail("no capacitor can help, so no solve")
    cfg.callback(0.1)
    assert cfg.airbag_replans == 0 and cfg.sm.events == ["pause"]


def test_without_airbag_a_task_that_cannot_finish_pauses():
    cfg = _entering_tx(airbag=False, v0=3.2, v1=2.0)
    cfg.assigner.assign = lambda *a, **k: pytest.fail("LEACS and the static map never replan")
    cfg.callback(0.1)
    assert cfg.sm.events == ["pause"]


# ----------------------------------------------------------------------
# Callback and state machine agree on the task that resumes
# ----------------------------------------------------------------------


class _LiveCap(SwitchedComponent):
    """A capacitor the test charges and discharges by hand; callback sets its
    switches. leakage = 0, so energy only moves where the test moves it."""

    def __init__(self, farads, voltage):
        SwitchedComponent.__init__(self, 2)
        self.farads, self.voltage, self.leakage = farads, voltage, 0.0
        self.v_min, self.v_max = 1.65, 3.2

    @property
    def energy(self):
        return 0.5 * self.farads * self.voltage**2

    @energy.setter
    def energy(self, e):
        self.voltage = min(np.sqrt(2 * max(e, 0.0) / self.farads), self.v_max)

    @property
    def min_energy(self):
        return 0.5 * self.farads * self.v_min**2


@pytest.mark.parametrize("wake_rule", ["energy", "vmax"])
def test_wake_resumes_the_task_the_callback_charged_for(wake_rule):
    """callback decides to wake for last_substate (Measure the first time) and
    charges that task's capacitor; MATRSinkSM resumes from its own history. Run
    the real chart and SMSink through many pauses on a weak harvest, and check
    that every wake lands on the task the callback expected."""
    dt, harvest = 0.01, 5e-3
    sm = MATRSinkSM(a=0.5, b=0.5, seed=3)
    sink = SMSink(sm)
    SwitchedComponent.__init__(sink, 2)

    cfg = make_config()
    cfg.caps = [_LiveCap(2.2e-3, 1.3), _LiveCap(2.2e-3, 1.3)]  # start below v_min, asleep
    cfg.src, cfg.sink, cfg.sm, cfg.wake_rule = SwitchedComponent(2), sink, sm, wake_rule
    cfg.assigner = TaskAssigner(cfg.caps, tasks_from_sm(MATRSinkSM), 2, 0)
    # Measure and Analyze on capacitor 0; Transmit and Receive on 1, which
    # cannot hold both (13.8 mJ > 8.27 mJ), so Receive often pauses on entry.

    wakes = []
    for k in range(4000):
        before, _ = sm._get_task_state_id()
        expected = cfg.last_substate or "measure"
        cfg.callback((k + 1) * dt)
        after, _ = sm._get_task_state_id()
        if before == "sleep" and after != "sleep":
            wakes.append((expected, after))
        # One simulator step: the sink draws from the capacitor on line 1, and
        # the source charges whatever shares its line.
        on_sink = [c for c in cfg.caps if c.state(1)]
        for c in on_sink:
            c.energy -= sm.load_value * dt / len(on_sink)
        line = 1 if cfg.src.state(1) else 0
        fed = [c for c in cfg.caps if c.state(line)]
        for c in fed:
            c.energy += harvest * dt / len(fed)

    assert len(wakes) >= 5 and wakes[0] == ("measure", "measure")
    assert any(task != "measure" for task, _ in wakes)  # history, not just the default
    assert [expected for expected, _ in wakes] == [resumed for _, resumed in wakes]
