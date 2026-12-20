from dataclasses import dataclass

import numpy as np

DC_VOLTS = 3.2


def make_transition_matrix(a, b):
    # rows: source task; columns in TASK_NAMES order (measure, analyze, tx, rx)
    return {
        "measure": np.array([0, 1, 0, 0]),
        "analyze": np.array([a, 0, 1 - a, 0]),
        "tx": np.array([0, 0, 0, 1]),
        "rx": np.array([1 - b, 0, b, 0]),
    }


@dataclass(frozen=True)
class Task:
    cost: float
    duration: float
    name: str


SLEEP = "sleep"


class MarkovSinkSM:
    """Sink node cycling through a Markov chain of tasks, with a sleep state.

    Events: "cycle" (stay while the current task runs, else move to a successor),
    "pause" (task -> sleep, remembering the task) and "wake" (sleep -> the
    remembered task, or the first task). `time` is set by the caller each step.
    """

    def __init__(self, tasks, P, seed=None, edges=None, cap=None, name=None):
        tasks = list(tasks)
        names = [t.name for t in tasks]
        n = len(tasks)
        if n < 2:
            raise ValueError("a Markov sink needs at least two tasks")
        if len(set(names)) != n:
            raise ValueError(f"task names must be unique: {names}")
        if SLEEP in names:
            raise ValueError(f'task name "{SLEEP}" is reserved')
        P = np.asarray(P, dtype=float)
        if P.shape != (n, n):
            raise ValueError(f"P must be {n}x{n}, got {P.shape}")
        if (P < 0).any():
            raise ValueError("P has negative entries")
        if np.any(np.diag(P) != 0):
            raise ValueError("P must have a zero diagonal")
        sums = P.sum(axis=1)
        if np.any(np.abs(sums - 1.0) > 1e-9):
            raise ValueError(f"P rows must sum to 1, got {sums}")

        if edges is None:
            edges = {
                src: [names[j] for j in range(n) if P[i, j] > 0]
                for i, src in enumerate(names)
            }
        else:
            edges = {src: list(dsts) for src, dsts in edges.items()}
            if set(edges) != set(names):
                raise ValueError("edges must list successors for every task")
            for i, src in enumerate(names):
                dsts = edges[src]
                if not dsts or not set(dsts) <= set(names) or src in dsts:
                    raise ValueError(f"bad successors for {src}: {dsts}")
                missing = [names[j] for j in range(n) if P[i, j] > 0]
                missing = [d for d in missing if d not in dsts]
                if missing:
                    raise ValueError(f"P[{src}] > 0 for non-successors {missing}")

        self.tasks = tasks
        self.TASK_NAMES = names
        self.transitions = {src: P[i].copy() for i, src in enumerate(names)}
        self.edges = edges
        self.name = name if name is not None else f"markov-n{n}"
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.cap = cap
        self.time = 0.0
        self.task_start = 0.0
        self.load_value = 0.0
        self.remaining_time = 0.0
        self.state = SLEEP
        self.history = None

    def _task(self, name):
        return self.tasks[self.TASK_NAMES.index(name)]

    def _enter(self, name):
        self.state = name
        self.task_start = self.time
        self.load_value = self._task(name).cost

    def _next(self, src):
        succ = self.edges[src]
        if len(succ) == 1:
            return succ[0]
        u = self.rng.random()
        row = self.transitions[src]
        cum = 0.0
        for dst in succ:
            cum += row[self.TASK_NAMES.index(dst)]
            if u < cum:
                return dst
        return succ[-1]  # rounding: cumulative sum fell just short of 1

    def send(self, event):
        if event == "cycle":
            if self.state == SLEEP:
                return
            task = self._task(self.state)
            if (self.time - self.task_start) < task.duration:
                return
            self._enter(self._next(self.state))
        elif event == "pause":
            if self.state == SLEEP:
                return
            self.history = self.state
            self.state = SLEEP
            self.task_start = self.time
            self.load_value = 0.0
        elif event == "wake":
            if self.state != SLEEP:
                return
            self._enter(
                self.history if self.history is not None else self.TASK_NAMES[0]
            )
        else:
            raise ValueError(f"unknown event {event!r}")

    def _get_task_state_id(self):
        if self.state == SLEEP:
            return SLEEP, np.array([[0]])
        return self.state, np.argwhere(self.transitions[self.state])

    def __getstate__(self):
        state = self.__dict__.copy()
        # An unseeded generator starts in a random state, so pickling it made
        # identical configs hash differently (their cache keys). It is left
        # out and redrawn on unpickling; a seeded one is kept, so a round trip
        # continues its stream.
        if self.seed is None:
            state.pop("rng", None)
        return state

    def __setstate__(self, state):
        state = dict(state)
        if "_saved_active_state_id" in state:
            # Pickled by the former StateChart-based MATRSinkSM
            saved = state.pop("_saved_active_state_id")
            for key in ("model", "state_field", "start_configuration_values"):
                state.pop(key, None)
            names = state.get("TASK_NAMES", getattr(type(self), "TASK_NAMES", []))
            state["state"] = saved if saved in names else SLEEP
            state["transitions"] = {
                k: np.asarray(v, dtype=float) for k, v in state["transitions"].items()
            }
        self.__dict__.update(state)
        cls = type(self)
        if "rng" not in self.__dict__:
            self.rng = np.random.default_rng(self.seed)
        if "tasks" not in self.__dict__:
            self.tasks = list(cls.tasks)
        if "TASK_NAMES" not in self.__dict__:
            self.TASK_NAMES = [t.name for t in self.tasks]
        if "edges" not in self.__dict__:
            self.edges = {k: list(v) for k, v in cls.EDGES.items()}
        if "name" not in self.__dict__:
            self.name = getattr(cls, "NAME", f"markov-n{len(self.tasks)}")
        self.__dict__.setdefault("history", None)
        self.__dict__.setdefault("state", SLEEP)
        self.__dict__.setdefault("cap", None)
        self.__dict__.setdefault("time", 0.0)
        self.__dict__.setdefault("task_start", 0.0)
        self.__dict__.setdefault("load_value", 0.0)
        self.__dict__.setdefault("remaining_time", 0.0)


class MATRSinkSM(MarkovSinkSM):
    """Measure -> analyze -> (tx -> rx)* chain; analyze may fail back to measure."""

    tasks = [
        Task(cost=11.68e-4 * DC_VOLTS, duration=0.511, name="measure"),
        Task(cost=2 * 11.68e-4 * DC_VOLTS, duration=0.511, name="analyze"),
        Task(cost=86.52e-4 * DC_VOLTS, duration=0.285, name="tx"),
        Task(cost=20.03e-4 * DC_VOLTS, duration=0.927, name="rx"),
    ]
    TASK_NAMES = [t.name for t in tasks]
    # Successor order is the old guard order (analyze_pass -> tx, rx_pass ->
    # measure), so the single draw per exit picks the same successor.
    EDGES = {
        "measure": ["analyze"],
        "analyze": ["tx", "measure"],
        "tx": ["rx"],
        "rx": ["measure", "tx"],
    }
    NAME = "MATR"

    def __init__(self, cap=None, a=0.95, b=0.02, seed=None):
        self.a = a
        self.b = b
        m = make_transition_matrix(a, b)
        super().__init__(
            type(self).tasks,
            np.array([m[n] for n in type(self).TASK_NAMES], dtype=float),
            seed=seed,
            edges=type(self).EDGES,
            cap=cap,
            name=type(self).NAME,
        )

    def update_transitions(self, a, b):
        self.a = a
        self.b = b
        self.transitions = {
            k: np.asarray(v, dtype=float)
            for k, v in make_transition_matrix(a, b).items()
        }


def init_MATRSinkSM(cap, testing=False):
    sm = MATRSinkSM()
    sm.cap = cap
    sm.task_start = 0.0
    sm.time = 0.0
    return sm
