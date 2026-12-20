"""
Matrix-form assignment model, solved with SCIP.

The constraint set A z <= b (the paper's Eq. (program)): each task on
exactly one capacitor (the equality, as two inequality rows), y_ij <= x_j,
y_ij <= f_ij, and sum_j x_j <= M.

Thimble solves one binary program with a convex objective:

    minimize ||P z||^2  s.t.  A z <= b

Faithful LEACS is not solved here: it is a fixed plan, chosen by simulating
every feasible static plan and keeping the best (see harness/runner.py), and
run through LeacSimConfig with set_plan and no replanning.

qp_weighting (operator P in the QP objective):

    "unweighted"  P = M5               tasks per capacitor
    "weighted"    P = M5 diag(d) / s   energy per capacitor, d_ij of Eq. (costs),
                                       s = max_ij d_ij (scaling leaves the
                                       minimizer unchanged; see build_model)
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from pyscipopt import Model, quicksum
from pyscipopt.recipes.nonlinear import set_nonlinear_objective

from .leaf_distribution import leaf_distribution
from .models import (
    Capacitor,
    CapacitorStorageSim,
    CapacitorStorageSimConfig,
    LeacsCapacitor,
    SineSource,
    SMSink,
    Event,
)
from .state_machines import MATRSinkSM, Task, init_MATRSinkSM

REPLAN_TRIGGERS = ("depth", "forecast")
VISIT_RULES = ("one", "exp", "max")
CERTIFICATES = ("current", "capacity", "mixed")
REPLAN_FALLBACKS = ("presolve", "keep")
WAKE_RULES = ("energy", "vmax")
QP_WEIGHTINGS = ("unweighted", "weighted", "standing")
# qp_weighting="standing": the time over which a board capacitor's standing
# leakage counts. By default 1/kappa (kappa = 0.01 /s, Eq. (leak-bound)), the
# leakage model's own time constant: I = kappa C V discharges a held capacitor
# as exp(-kappa t), whatever its size. No harvest forecast or trace is needed.
DEFAULT_STANDING_TIME = 1 / 0.01  # s
CHAIN_ESTIMATES = ("true", "learned")
_OK = ("OPTIMAL", "FEASIBLE")


def tasks_from_sm(sm=MATRSinkSM) -> list[Task]:
    """Planner tasks read from the state machine (class or instance), so the
    two cannot drift."""
    return list(sm.tasks)


@dataclass
class AssignmentModel:
    """
    Solver-independent sparse representation of the assignment problem.
    """

    A: sp.csr_matrix
    b: np.ndarray

    # objective @ z = 1^T M1 z is the number of assigned tasks; used to check
    # that a solution assigns every task.
    objective: np.ndarray

    # P maps z -> per-capacitor loads for the QP objective ||P z||^2:
    # M5 (tasks per capacitor) or M5 diag(d) / s (energy per capacitor).
    load_operator: sp.csr_matrix

    # Feasibility mask f = [0_K; f_1; ...; f_N] and assignment costs
    # d = [0_K; d_1; ...; d_N], both laid out like z.
    f: np.ndarray
    d: np.ndarray

    N: int
    K: int
    M: int

    E_allowed: np.ndarray | None = None
    qp_weighting: str = "unweighted"

    @property
    def c(self) -> np.ndarray:
        """Backward-compatible alias for d."""
        return self.d


def assignment_costs(
    task_power: np.ndarray,
    task_duration: np.ndarray,
    caps: list[Capacitor],
    visits: np.ndarray | None = None,
    switching: np.ndarray | None = None,
    kappa: float = 0.01,
    I0: float = 3e-6,
) -> np.ndarray:
    """
    Task-to-capacitor assignment costs, Eq. (costs), shape (N, K):

        d_ij = n_i (E_i + l_ij + sigma_j)

    with
        E_i    = task_power_i * task_duration_i                  (J)
        l_ij   = tau_i V_j max(kappa C_j V_j, I0)                (J), Eq. (leak-bound)
        n_i    = visits_i (default 1)
        sigma_j = switching_j (default 0)

    V_j is cap.voltage, the voltage at planning time (V_j^current in the
    paper). Leakage current falls as the capacitor discharges, so using
    the planning-time voltage overestimates leakage over the task.
    """

    task_power = np.asarray(task_power, dtype=float)
    task_duration = np.asarray(task_duration, dtype=float)

    N = task_power.shape[0]
    K = len(caps)

    if task_duration.shape != (N,):
        raise ValueError(
            f"task_duration must have shape ({N},)... has {task_duration.shape}"
        )

    if visits is None:
        visits = np.ones(N)
    visits = np.asarray(visits, dtype=float)
    if visits.shape != (N,):
        raise ValueError(f"visits must have shape ({N},)... has {visits.shape}")

    if switching is None:
        switching = np.zeros(K)
    switching = np.asarray(switching, dtype=float)
    if switching.shape != (K,):
        raise ValueError(f"switching must have shape ({K},)... has {switching.shape}")

    # E_i: energy of one execution of task i.
    E = task_power * task_duration  # (N,)

    # Leakage power bound of capacitor j at its planning-time voltage.
    leak_power = np.array(
        [cap.voltage * max(kappa * cap.farads * cap.voltage, I0) for cap in caps]
    )  # (K,)

    # l_ij = tau_i * leak_power_j
    l = task_duration[:, np.newaxis] * leak_power[np.newaxis, :]  # (N, K)

    return visits[:, np.newaxis] * (E[:, np.newaxis] + l + switching[np.newaxis, :])


def expected_visits(
    transition: np.ndarray,
    start: int,
    depth: int,
) -> np.ndarray:
    """
    One choice of n_i: the expected number of executions of each task in
    the D + 1 tasks starting at `start` (the task running at the replan
    plus the next `depth`), for a Markov chain with row-stochastic
    `transition`. These are expectations; for a worst-case certificate,
    use the maximum visit count over trajectories instead.
    """

    transition = np.asarray(transition, dtype=float)

    dist = np.zeros(transition.shape[0])
    dist[start] = 1.0

    visits = np.zeros_like(dist)

    for _ in range(depth + 1):
        visits += dist
        dist = dist @ transition

    return visits


def visit_counts(P, start: int, depth: int, rule: str = "exp") -> np.ndarray | None:
    """
    n_i for the D + 1 tasks starting at `start` (the root plus `depth` more).

        "one"   None: every task counted once (the costs are not scaled)
        "exp"   expected visits, from expected_visits()
        "max"   the most visits any reachable trajectory makes, from
                leaf_distribution with a one-hot weights vector
    """

    if rule not in VISIT_RULES:
        raise ValueError(f"visit rule must be one of {VISIT_RULES}, got {rule!r}")
    if rule == "one":
        return None
    if rule == "exp":
        return expected_visits(np.asarray(P, dtype=float), start, depth)

    n = len(P)
    out = np.zeros(n)
    for i in range(n):
        onehot = [1.0 if k == i else 0.0 for k in range(n)]
        _, marginal = leaf_distribution(P, onehot, start=start, steps=depth)
        out[i] = max(marginal)
    return out


def trajectories(P, start: int, depth: int) -> list[tuple[int, ...]]:
    """Every task sequence of length depth + 1 from `start` with nonzero probability."""
    paths = [(start,)]
    for _ in range(depth):
        paths = [p + (j,) for p in paths for j, pij in enumerate(P[p[-1]]) if pij > 0]
    return paths


def board_rows(K: int, N: int, board, cover: bool):
    """
    Rows in z-space that freeze the hardware to `board` (x = board) and,
    with cover=True, make every board capacitor hold at least one task
    (x_j - sum_i y_ij <= 0).
    """
    board = np.asarray(board, dtype=float)
    X = sp.hstack([sp.eye(K, format="csr"), sp.csr_matrix((K, K * N))], format="csr")
    rows = [(X, board), (-X, -board)]
    if cover:
        _, _, _, _, M5 = build_operators(N, K)
        rows.append((X - M5, np.zeros(K)))
    return rows


def near_term_rows(K: int, N: int, paths, costs, stored):
    """
    One row per (trajectory, capacitor): the energy every task on the
    trajectory draws from capacitor j must fit what j stores now,

        sum_{i in path} count_path(i) * costs[i][j] * y_ij - stored_j * x_j <= 0.

    Exact per trajectory, so taking one branch never pays for the other.
    """
    rows, cols, vals = [], [], []
    r = 0
    for path in paths:
        counts = np.bincount(path, minlength=N)
        for j in range(K):
            for i in np.flatnonzero(counts):
                rows.append(r)
                cols.append(K + i * K + j)
                vals.append(counts[i] * costs[i][j])
            rows.append(r)
            cols.append(j)
            vals.append(-stored[j])
            r += 1
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, K * (N + 1)))
    return [(A, np.zeros(r))]


def forecast_brownout(
    P, plan, costs, available, start: int, horizon: int,
    risk: float = 0.0, idle=None
):
    """
    Forecast capacitor overdraw along the task tree, assuming no harvest.

    P[i][j]       transition probabilities, task order
    plan[i]       capacitor of task i
    costs[i][j]   energy one execution of task i draws from capacitor j
    available[j]  usable energy stored in capacitor j now
    idle[i][j]    energy capacitor j leaks while task i runs on another
                  capacitor (None: 0)

    Energy drawn from capacitor j along a trajectory is the sum of costs of
    its tasks that run on j plus its leakage while the others run, so
    leaf_distribution tracks it exactly with e_i = costs[i][j] for tasks on
    j and idle[i][j] otherwise. Depth 0 is the root task itself.

    Energy drawn from capacitor j along a trajectory is the sum of costs of
    its tasks that run on j, so leaf_distribution tracks it exactly with
    e_i = costs[i][j] for tasks on j and 0 otherwise. Depth 0 is the root
    task itself.

    For each capacitor, the earliest depth in 0..horizon at which the
    probability of overdraw exceeds `risk` (0 means "some reachable
    trajectory overdraws it"). With risk > 0 each capacitor is tested
    separately, a lower bound on the probability that any is overdrawn.

    Returns (depth, risky): the earliest such depth over all capacitors, or
    None; and the set of tasks that tip a capacitor over at its earliest
    overdraw depth (the last task of each overdrawing trajectory there).
    """

    first, risky = None, set()
    for j in sorted(set(plan)):
        e = [
            costs[i][j] if plan[i] == j else (0.0 if idle is None else idle[i][j])
            for i in range(len(plan))
        ]
        dist, marginal = leaf_distribution(P, e, start=start, steps=0)
        for D in range(horizon + 1):
            if D > 0:
                dist, marginal = leaf_distribution(P, e, steps=1, dist=dist)
            p_over = sum(p for E, p in marginal.items() if E > available[j])
            if p_over > risk:
                first = D if first is None else min(first, D)
                risky |= {s for (s, E), p in dist.items() if E > available[j] and p > 0}
                break
    return first, risky


def energy_spread(marginal) -> float:
    """Standard deviation of E under a leaf_distribution marginal {E: p}."""
    E = np.fromiter(marginal.keys(), dtype=float)
    p = np.fromiter(marginal.values(), dtype=float)
    p = p / p.sum()
    mean = p @ E
    return float(np.sqrt(max(p @ (E - mean) ** 2, 0.0)))


def spread_depth(P, energies, start: int, sigma_max: float, max_depth: int = 32):
    """
    Depth-replanning interval, Sec. (replan): the first depth d >= 1 at which
    sigma_d, the standard deviation of the energy E drawn from the root
    through the task at depth d (Eq. (leaf), no harvest, no leakage), reaches
    sigma_max (J).

    P[i][j]      transition probabilities, task order
    energies[i]  E_i, energy of one execution of task i (J)

    sigma_d depends only on the root and the chain, not on the charge state,
    so one call per replan sets the interval to the next one. Depth 0 is the
    root task alone (sigma_0 = 0), so the interval is at least 1.

    Returns (d, sigmas): d is that depth, or max_depth if sigma_d stays below
    sigma_max up to max_depth (e.g. a deterministic chain); sigmas[k] is
    sigma_k for k = 0..d.
    """

    if sigma_max < 0:
        raise ValueError(f"sigma_max must be >= 0, got {sigma_max}")
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {max_depth}")

    e = list(energies)
    dist, marginal = leaf_distribution(P, e, start=start, steps=0)
    sigmas = [energy_spread(marginal)]
    for d in range(1, max_depth + 1):
        dist, marginal = leaf_distribution(P, e, steps=1, dist=dist)
        sigmas.append(energy_spread(marginal))
        if sigmas[-1] >= sigma_max:
            return d, sigmas
    return max_depth, sigmas


def run_energy(task, cap, seconds=None) -> float:
    """
    Energy cap supplies while `task` runs on it for `seconds` (its whole
    duration if None): the task's draw plus cap's leakage at its present
    voltage, the one-run cost of Eq. (costs) with n_i = 1 and no switching.
    """
    seconds = task.duration if seconds is None else seconds
    return (task.cost + cap.leakage * cap.voltage) * seconds


def build_operators(N: int, K: int):
    """
    Construct M1, ..., M5 as in the paper, all acting on
    z = [x; y_1; ...; y_N] in R^{K(N+1)} (task-major y block):

        M1 = [[0_KxK, 0], [0, I_KN]]               extracts y
        M2 = [[I_K, 0], [0, 0_KNxKN]]              extracts x
        M3 = [[0_KxK, 0], [1_N (x) I_K, 0_KNxKN]]  replicates x into each y_i
        M4 = [0_NxK, I_N (x) 1_K^T]                sums y_i per task
        M5 = [0_KxK, 1_N^T (x) I_K]                counts tasks per capacitor
    """

    KN = K * N

    M1 = sp.block_diag(
        (sp.csr_matrix((K, K)), sp.eye(KN, format="csr")),
        format="csr",
    )

    M2 = sp.block_diag(
        (sp.eye(K, format="csr"), sp.csr_matrix((KN, KN))),
        format="csr",
    )

    M3 = sp.bmat(
        [
            [sp.csr_matrix((K, K)), sp.csr_matrix((K, KN))],
            [
                sp.kron(np.ones((N, 1)), sp.eye(K), format="csr"),
                sp.csr_matrix((KN, KN)),
            ],
        ],
        format="csr",
    )

    M4 = sp.hstack(
        [sp.csr_matrix((N, K)), sp.kron(sp.eye(N), np.ones((1, K)), format="csr")],
        format="csr",
    )

    M5 = sp.hstack(
        [sp.csr_matrix((K, K)), sp.kron(np.ones((1, N)), sp.eye(K), format="csr")],
        format="csr",
    )

    return M1, M2, M3, M4, M5


def build_model(
    N: int,
    K: int,
    M: int,
    caps: list[Capacitor],
    energy_costs: np.ndarray,
    feasibility_costs: np.ndarray | None = None,
    qp_weighting: str = "weighted",
    feasibility_mask: np.ndarray | None = None,
    extra_constraints: list | None = None,
    standing_energy: np.ndarray | None = None,
) -> AssignmentModel:
    """
    Build the sparse matrix representation of the constraints, Eq. (program).

    energy_costs:
        d_ij of Eq. (costs), shape (N, K). Build it with
        assignment_costs(...). With visits = 1 and no switching cost this
        is E_i + l_ij, i.e. what you passed before.

    feasibility_costs:
        Optional (N, K) costs for Eq. (f) only. None (default) uses d_ij,
        as the paper is written. With fractional visit counts (n_i < 1),
        pass the one-execution costs, assignment_costs(..., visits=None),
        so that f_ij = 1 still means one run of u_i fits in c_j.

    qp_weighting:
        "unweighted"  load operator M5 (tasks per capacitor).
        "weighted"    load operator M5 diag(d) / max(d) (energy per capacitor).
        "standing"    load operator [diag(L) | M5's y blocks] diag(w) / max(w)
                      with w = [standing_energy; d]: each capacitor's load is
                      its standing leakage over the standing time, when it is
                      on the board, plus the task energy assigned to it.
                      Leakage then counts once, in L_j T: pass d_ij = E_i
                      (no l_ij) and the run costs as feasibility_costs.

    feasibility_mask:
        Optional (N, K) boolean f_ij that replaces the mask computed from
        energies, e.g. a mixed certificate (see TaskAssigner.assign).

    extra_constraints:
        Optional list of (A_rows, b_rows) pairs in z-space, appended to
        A z <= b (frozen hardware, board coverage, near-term trajectories).

    standing_energy:
        L_j T per capacitor (J), shape (K,); required by qp_weighting
        "standing" and ignored otherwise.
    """

    if qp_weighting not in QP_WEIGHTINGS:
        raise ValueError(
            f"qp_weighting must be one of {QP_WEIGHTINGS}, got {qp_weighting!r}"
        )

    d_mat = np.asarray(energy_costs, dtype=float)

    if d_mat.shape != (N, K):
        raise ValueError(f"energy_costs must have shape ({N},{K})... has {d_mat.shape}")

    # ------------------------------------------------------------
    # Eq. (e-allowed): usable energy in each capacitor.
    # ------------------------------------------------------------

    E_allowed = np.array(
        [cap.farads * (cap.voltage**2 - cap.v_min**2) / 2 for cap in caps],
        dtype=float,
    )

    # ------------------------------------------------------------
    # Eq. (f): f_ij = 1 iff d_ij <= E_allowed_j. Shape (N, K).
    # ------------------------------------------------------------

    f_costs = (
        d_mat
        if feasibility_costs is None
        else np.asarray(feasibility_costs, dtype=float)
    )

    if f_costs.shape != (N, K):
        raise ValueError(
            f"feasibility_costs must have shape ({N},{K})... has {f_costs.shape}"
        )

    if feasibility_mask is None:
        feasibility = f_costs <= E_allowed[np.newaxis, :]
    else:
        feasibility = np.asarray(feasibility_mask, dtype=bool)
        if feasibility.shape != (N, K):
            raise ValueError(
                f"feasibility_mask must have shape ({N},{K})... has {feasibility.shape}"
            )

    stranded = np.flatnonzero(~feasibility.any(axis=1))
    if stranded.size:
        raise ValueError(f"tasks {stranded.tolist()} fit no capacitor")

    M1, M2, M3, M4, M5 = build_operators(N, K)

    # ------------------------------------------------------------
    # Block vectors laid out like z = [x; y_1; ...; y_N]. An (N, K)
    # array flattens task-major with reshape(-1), matching y.
    # ------------------------------------------------------------

    d = np.concatenate([np.zeros(K), d_mat.reshape(-1)])
    f = np.concatenate([np.zeros(K), feasibility.reshape(-1)])

    # ------------------------------------------------------------
    # 1^T M1 z counts assigned tasks (checked after every solve).
    # ------------------------------------------------------------

    ones = np.ones(K * (N + 1))
    objective = np.asarray(ones @ M1).ravel()

    # ------------------------------------------------------------
    # Eq. (program), row by row.
    # ------------------------------------------------------------

    # M4 M1 z - 1_N <= 0: each task on at most one capacitor.
    A_task1 = M4 @ M1
    b_task1 = np.ones(N)

    # M4 M1 z - 1_N >= 0: each task on at least one capacitor.
    A_task2 = -M4 @ M1
    b_task2 = -np.ones(N)

    # ^^ above two constraints make 1 equality constraint

    # (M1 - M3) z <= 0: y_ij <= x_j.
    A_supply_assignment = M1 - M3
    b_supply_assignment = np.zeros(K * (N + 1))

    # Red: M1 z - f <= 0: y_ij <= f_ij.
    A_feasibility = M1
    b_feasibility = f

    blocks_A = [A_task1, A_task2, A_supply_assignment, A_feasibility]
    blocks_b = [b_task1, b_task2, b_supply_assignment, b_feasibility]

    # blocks_A = [A_task1, A_supply_assignment, A_feasibility]
    # blocks_b = [b_task1, b_supply_assignment, b_feasibility]

    for A_extra, b_extra in extra_constraints or []:
        blocks_A.append(sp.csr_matrix(A_extra))
        blocks_b.append(np.asarray(b_extra, dtype=float))

    # 1^T M2 z - M <= 0: at most M capacitors.
    A_supply_count = sp.csr_matrix(np.asarray(ones @ M2).ravel())
    b_supply_count = np.array([M])

    blocks_A.append(A_supply_count)
    blocks_b.append(b_supply_count)

    A = sp.vstack(blocks_A, format="csr")
    b = np.concatenate(blocks_b)

    # ------------------------------------------------------------
    # QP load operator P, objective ||P z||^2.
    #
    # The weighted operator is divided by the largest cost. That leaves the
    # minimizer unchanged but keeps the objective O(1): in joules it is
    # ~1e-4 J^2 with gaps of ~1e-6 between plans, close enough to SCIP's
    # tolerances that it occasionally returned a suboptimal plan in testing.
    # ------------------------------------------------------------

    if qp_weighting == "weighted":
        load_operator = (M5 @ sp.diags(d / d_mat.max())).tocsr()
    elif qp_weighting == "standing":
        if standing_energy is None:
            raise ValueError('qp_weighting="standing" needs standing_energy')
        standing = np.asarray(standing_energy, dtype=float)
        if standing.shape != (K,):
            raise ValueError(
                f"standing_energy must have shape ({K},)... has {standing.shape}"
            )
        # M5 with I_K in its (zero) x block: load_j = L_j T x_j + sum_i d_ij y_ij
        loads = sp.hstack([sp.eye(K), M5[:, K:]], format="csr")
        w = np.concatenate([standing, d_mat.reshape(-1)])
        load_operator = (loads @ sp.diags(w / w.max())).tocsr()
    else:
        load_operator = M5

    return AssignmentModel(
        A=A,
        b=b,
        objective=objective,
        load_operator=load_operator,
        f=f,
        d=d,
        N=N,
        K=K,
        M=M,
        E_allowed=E_allowed,
        qp_weighting=qp_weighting,
    )


def _scip_status(model: Model) -> str:
    """Convert SCIP status to a simple string."""

    status = model.getStatus()

    status_map = {
        "optimal": "OPTIMAL",
        "feasible": "FEASIBLE",
        "infeasible": "INFEASIBLE",
        "unbounded": "UNBOUNDED",
        "timelimit": "TIME_LIMIT",
        "gaplimit": "GAP_LIMIT",
        "nodelimit": "NODE_LIMIT",
        "memlimit": "MEMORY_LIMIT",
        "stallnodelimit": "STALL_NODE_LIMIT",
        "userinterrupt": "USER_INTERRUPT",
        "unknown": "UNKNOWN",
    }

    return status_map.get(
        str(status).lower(),
        str(status).upper().replace(" ", "_"),
    )


def _solution_array(
    model: Model,
    variables: list,
) -> np.ndarray:
    """Extract the current SCIP solution."""

    solution = model.getBestSol()

    if solution is None:
        return np.zeros(
            len(variables),
            dtype=float,
        )

    return np.asarray(
        [
            model.getSolVal(
                solution,
                var,
            )
            for var in variables
        ],
        dtype=float,
    )


# ----------------------------------------------------------------------
# The QP
# ----------------------------------------------------------------------


def solve_qp(
    model: AssignmentModel,
) -> dict:
    """
    QP:

        minimize sum_i load_i^2

    subject to:

        A z <= b
        z binary

    where:

        load = P z

    and therefore:

        sum_i load_i^2
            = ||P z||_2^2

    This is a convex binary MIQP.
    """

    start = time.perf_counter()

    A = model.A.tocsr()

    P = model.load_operator.tocsr()

    n = A.shape[1]
    # m = A.shape[0]

    if P.shape[1] != n:
        raise ValueError(f"load_operator has {P.shape[1]} columns; expected {n}")

    # ------------------------------------------------------------
    # Build SCIP model
    # ------------------------------------------------------------

    scip = Model()

    # Keep SCIP quiet.
    scip.hideOutput()

    # ------------------------------------------------------------
    # Binary variables
    # ------------------------------------------------------------

    z = [
        scip.addVar(
            name=f"z_{j}",
            vtype="B",
        )
        for j in range(n)
    ]

    # ------------------------------------------------------------
    # Original constraints:
    #
    #     A z <= b
    # ------------------------------------------------------------

    for i in range(A.shape[0]):
        start_idx = A.indptr[i]
        end_idx = A.indptr[i + 1]

        expr = quicksum(
            float(A.data[k]) * z[A.indices[k]] for k in range(start_idx, end_idx)
        )

        scip.addCons(
            expr <= float(model.b[i]),
            name=f"constraint_{i}",
        )

    # ------------------------------------------------------------
    # Load expressions
    #
    #     load_i = sum_j P[i,j] z_j
    # ------------------------------------------------------------

    load_exprs = [
        quicksum(float(P[i, j]) * z[j] for j in range(n)) for i in range(P.shape[0])
    ]

    quadratic_objective = quicksum(load_expr * load_expr for load_expr in load_exprs)

    set_nonlinear_objective(
        scip,
        quadratic_objective,
        sense="minimize",
    )

    # ------------------------------------------------------------
    # Solve
    # ------------------------------------------------------------

    scip.optimize()

    status = _scip_status(scip)

    solution = _solution_array(
        scip,
        z,
    )

    # ------------------------------------------------------------
    # Recompute loads from the returned binary solution.
    #
    # This is deliberately done from P @ solution rather than
    # relying on SCIP's internal expression values.
    # ------------------------------------------------------------

    loads = np.asarray(
        P @ solution,
        dtype=np.float64,
    )

    load_objective = float(loads @ loads)

    primary_objective = float(model.objective @ solution)

    nodes = scip.getNNodes()

    wall_time_ms = (time.perf_counter() - start) * 1000.0

    return {
        "status": status,
        "n_assigned": primary_objective,
        "load_objective": load_objective,
        "solution": solution,
        "capacitor_loads": loads,
        "max_capacitor_load": (float(np.max(loads)) if loads.size else 0.0),
        "wall_time_ms": wall_time_ms,
        "iterations": None,
        "nodes": nodes,
    }


def solve_assignment(
    model: AssignmentModel,
) -> dict:
    """
    Solve the QP. Returns the solver's result dict (status, solution,
    wall_time_ms, ...). A successful solve that does not assign every task
    raises, because the equality rows should make that impossible.
    """

    result = solve_qp(model)

    if result["status"] in _OK:
        n_assigned = int(round(float(model.objective @ result["solution"])))
        result["n_assigned"] = n_assigned
        if n_assigned != model.N:
            raise RuntimeError(
                f"QP assigned {n_assigned} of {model.N} tasks; "
                "the assignment equality is not holding"
            )

    return result


class TaskAssigner:
    standing_time = None  # s; set when qp_weighting is "standing"

    def __init__(
        self,
        caps,
        tasks,
        cap_limit,
        replan_depth,
        qp_weighting="weighted",
        certificate="mixed",
        freeze_board=True,
        cover_board=True,
        sigma_max=None,
        max_replan_depth=32,
        standing_time=None,
    ):
        if certificate not in CERTIFICATES:
            raise ValueError(
                f"certificate must be one of {CERTIFICATES}, got {certificate!r}"
            )
        self.certificate = certificate
        self.freeze_board = freeze_board
        self.cover_board = cover_board
        self.board = None  # 0/1 per capacitor, set by presolve (or set_board)
        if qp_weighting not in QP_WEIGHTINGS:
            raise ValueError(
                f"qp_weighting must be one of {QP_WEIGHTINGS}, got {qp_weighting!r}"
            )
        self.qp_weighting = qp_weighting
        self.caps = caps
        self.tasks = tasks
        self.N = len(tasks)
        self.K = len(caps)
        self.M = cap_limit
        self.replan_depth = replan_depth
        self._planned_at = 0
        self.task_idx = {t.name: i for i, t in enumerate(tasks)}

        # Depth replanning from the forecast spread (see depth_schedule):
        # sigma_max in J, or None for the fixed interval replan_depth.
        if sigma_max is not None and sigma_max < 0:
            raise ValueError(f"sigma_max must be >= 0 or None, got {sigma_max}")
        if max_replan_depth < 1:
            raise ValueError(f"max_replan_depth must be >= 1, got {max_replan_depth}")
        self.sigma_max = sigma_max
        self.max_replan_depth = max_replan_depth
        if qp_weighting == "standing":
            self.standing_time = (
                DEFAULT_STANDING_TIME if standing_time is None else standing_time
            )
        self.task_energy = [t.cost * t.duration for t in tasks]  # E_i (J)
        self._next_replan_at = None
        self._spread_chain = None  # P the cached intervals were computed for
        self._spread_cache = {}  # root -> interval, for _spread_chain
        self.replan_intervals = []  # (depth, interval) at each scheduling

    def presolve(self):
        # make list of fully-charged cap energies for all caps in self.caps.
        tmp = []
        for cap in self.caps:
            c = LeacsCapacitor(
                cap.farads,
                v_min=cap.v_min,
                v_max=cap.v_max,
            )
            c.voltage = cap.v_max
            tmp.append(c)

        # energy_costs = [
        #     [(c.leakage * c.voltage + t.cost) * t.duration for c in tmp]
        #     for t in self.tasks
        # ]
        run_costs, energy_costs = self._one_run_costs(tmp)
        model = build_model(
            N=self.N,
            K=self.K,
            M=self.M,
            caps=tmp,
            energy_costs=energy_costs,
            feasibility_costs=run_costs,
            qp_weighting=self.qp_weighting,
            standing_energy=self._standing_energy(tmp),
        )
        result = solve_assignment(model)
        if result["status"] not in _OK:
            raise RuntimeError(
                f"presolve is {result['status']}: no plan satisfies the constraints "
                f"(M={self.M}, "
                f"caps={[c.farads for c in self.caps]})"
            )
        self.set_board(result["solution"])
        return result

    def set_board(self, z):
        """The capacitors the plan z uses become the board: the hardware that
        exists at run time. Taken from y, not x, so a capacitor the solver
        selected but gave no task is not counted."""
        y = np.asarray(z, dtype=float)[self.K :].reshape(self.N, self.K)
        self.board = (y.max(axis=0) >= 0.5).astype(float)

    def assign(
        self,
        time,
        visits=None,
        root=None,
        P=None,
        horizon=1,
    ):
        """
        Replan the task-to-capacitor map from the current charge state.

        certificate:
            "current"   every task must fit what its capacitor stores now;
                        replans then favor charged capacitors and may put
                        every task on one of them
            "capacity"  every task must fit a full charge (diagnosis F6)
            "mixed"     tasks reachable within `horizon` transitions of
                        `root` must fit stored energy along every trajectory
                        (no harvest assumed); later tasks must fit a full
                        charge, since they will be recharged first. Needs
                        root and P.
        freeze_board: x is fixed to the presolve's capacitors, so replans
            change only which task uses which capacitor.
        cover_board: every board capacitor keeps at least one task. False lets
            replans concentrate tasks on fewer board capacitors, down to one.
        """
        # c.leakage is current -> p = IV = 0.01*C*V^2
        # c.energy = 0.5 * v**2 * c
        #   ==> p_leak = 0.01 C * V**2 = 0.02 * c.energy / 1 s
        # one_run = np.array(
        #     [
        #         [(c.leakage * c.voltage + t.cost) * t.duration for c in self.caps]
        #         for t in self.tasks
        #     ]
        # )
        one_run, one_run_d = self._one_run_costs(self.caps)

        # d_ij = n_i (E_i + l_ij), Eq. (costs) (n_i E_i under "standing"). The
        # per-pair mask keeps one-execution run costs, leakage included, so
        # f_ij = 1 still means one run fits.
        if visits is None:
            energy_costs = one_run_d
        else:
            energy_costs = np.asarray(visits, dtype=float)[:, np.newaxis] * one_run_d

        stored = np.array([max(c.energy - c.min_energy, 0.0) for c in self.caps])
        full = np.array([c.farads * (c.v_max**2 - c.v_min**2) / 2 for c in self.caps])
        extra = []

        if self.certificate == "current":
            mask = one_run <= stored
        elif self.certificate == "capacity":
            mask = one_run <= full
        else:  # "mixed"
            if root is None or P is None:
                raise ValueError('certificate="mixed" needs root and P')
            paths = trajectories(P, root, horizon)
            near = np.zeros(self.N, dtype=bool)
            near[[i for p in paths for i in p]] = True
            mask = np.where(near[:, np.newaxis], one_run <= stored, one_run <= full)
            extra += near_term_rows(self.K, self.N, paths, one_run, stored)

        if self.freeze_board and self.board is not None:
            mask = mask & (self.board[np.newaxis, :] > 0)
            extra += board_rows(self.K, self.N, self.board, self.cover_board)

        model = build_model(
            N=self.N,
            K=self.K,
            M=self.M,
            caps=self.caps,
            energy_costs=energy_costs,
            qp_weighting=self.qp_weighting,
            standing_energy=self._standing_energy(self.caps),
            feasibility_mask=mask,
            extra_constraints=extra,
        )

        return solve_assignment(model)

    def _one_run_costs(self, caps):
        """(run, d): one execution of each task on each capacitor, (N, K) in J.
        run = (P_i + L_j) tau_i, the task's draw plus the capacitor's leakage
        over the run: what must fit in the capacitor, Eq. (f). d is the
        objective's cost: run, except under qp_weighting "standing", whose
        L_j T already counts each board capacitor's leakage, so d = P_i tau_i
        and leakage is not counted twice."""
        run = np.array(
            [
                [(c.leakage * c.voltage + t.cost) * t.duration for c in caps]
                for t in self.tasks
            ]
        )
        if self.qp_weighting != "standing":
            return run, run
        return run, np.outer(self.task_energy, np.ones(len(caps)))

    def _standing_energy(self, caps):
        """L_j T: each capacitor's leakage power at its present voltage over
        standing_time (V_max in the presolve, the charge state in replans);
        None unless qp_weighting is "standing"."""
        if self.qp_weighting != "standing":
            return None
        return np.array([c.leakage * c.voltage for c in caps]) * self.standing_time

    def depth_schedule(self, config=None, root=None, P=None):
        """
        Depth replanning: True on the transition at which a replan is due.

        sigma_max None: a fixed interval, replanning whenever config.depth is
            a multiple of replan_depth (the previous behavior).
        sigma_max set:  the interval to the next replan is set when this one
            fires, by spread_depth from `root` (the task index the replan is
            rooted at) under `P` (transition rows, task order): the first depth
            at which sigma_d >= sigma_max. The first interval is set on the
            first call, from the starting task. A learned chain enters through
            P, so the interval changes when the root or the estimate does.

        replan_depth <= 0 disables replanning in both modes (static map).
        config.depth counts changes of task, so for a chain with self-loops
        it would lag the depth that leaf_distribution counts.
        """
        if config is None or self.replan_depth <= 0:
            return False
        if self.sigma_max is None:
            if config.depth % self.replan_depth or config.depth == getattr(
                self, "_planned_at", 0
            ):
                return False
            self._planned_at = config.depth
            return True

        if root is None or P is None:
            raise ValueError("depth_schedule with sigma_max needs root and P")
        if self._next_replan_at is None:
            self._next_replan_at = config.depth + self._spread_interval(
                config.depth, root, P
            )
            return False
        if config.depth < self._next_replan_at:
            return False
        self._planned_at = config.depth
        self._next_replan_at = config.depth + self._spread_interval(
            config.depth, root, P
        )
        return True

    def _spread_interval(self, depth, root, P):
        """spread_depth's interval from `root`, cached per root until P changes."""
        key = np.asarray(P, dtype=float).tobytes()
        if key != self._spread_chain:
            self._spread_chain = key
            self._spread_cache = {}
        interval = self._spread_cache.get(root)
        if interval is None:
            interval, _ = spread_depth(
                P, self.task_energy, root, self.sigma_max, self.max_replan_depth
            )
            self._spread_cache[root] = interval
        self.replan_intervals.append((depth, interval))
        return interval


class LeacSimConfig(CapacitorStorageSimConfig):
    # charge_every_task: True starts every task only once its capacitor meets
    #   the wake rule, as LEACS's trace replay charges to V_max before each
    #   execution unit; False starts a task on residual charge whenever it can
    #   finish. A class attribute so configs that leave it unset keep their
    #   startup hashes (and saved results); set it on the instance to enable.
    charge_every_task = False

    def __init__(
        self,
        # tasks,
        cap_limit=2,
        replan_depth=3,
        harvest_routing="fallback",
        charge_band=0.05,
        qp_weighting="weighted",
        replan_trigger="depth",
        forecast_horizon=1,
        forecast_risk=0.0,
        visit_rule="one",
        visit_depth=3,
        certificate="mixed",
        freeze_board=True,
        cover_board=False,
        replan_fallback="presolve",
        wake_rule="energy",
        wake_margin=1.1,
        sigma_max=None,
        max_replan_depth=32,
        standing_time=None,
        chain_estimate="true",
        a_window=32,
        b_window=32,
        a_prior=(1.0, 1.0),
        b_prior=(1.0, 1.0),
        airbag=True,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.cap_limit = cap_limit

        self.replan_depth = replan_depth

        # "children": charge only the caps of the active task's possible next
        #     tasks (harvest idles when none needs charge).
        # "fallback": if no child cap needs charge, feed the active cap; if it
        #     is full too, charge one other board cap.
        # Two rules keep the source from flipping between lines every step,
        # which stalls the SPICE solver:
        # charge_band (V): while awake, a cap that reaches v_max counts as full
        #     until it falls charge_band below v_max.
        # The running cap is fed at most until it first fills during a task:
        #     the load would otherwise pull it back through the band in a few
        #     steps and the source would keep moving.
        if harvest_routing not in ("children", "fallback"):
            raise ValueError(f"unknown harvest_routing {harvest_routing!r}")
        self.harvest_routing = harvest_routing
        self.charge_band = charge_band
        self._full = set()  # caps inside the band after reaching v_max
        self._fed_task = None  # task during which the running cap filled

        # qp_weighting: "unweighted" (M5), "weighted" (M5 diag(d)) or
        # "standing" (weighted, plus each board capacitor's leakage over
        # standing_time; None: DEFAULT_STANDING_TIME), for the presolve and
        # for replans.
        self.qp_weighting = qp_weighting

        # replan_trigger:
        #   "depth"     replan after a scheduled number of task transitions
        #               (see TaskAssigner.depth_schedule):
        #               sigma_max None: every replan_depth transitions
        #                   (previous behavior).
        #               sigma_max (J): each replan schedules the next at the
        #                   first depth d >= 1 where sigma_d, the standard
        #                   deviation of the energy forecast from the replan's
        #                   root (leaf_distribution, no harvest), reaches
        #                   sigma_max, capped at max_replan_depth. sigma_d
        #                   depends only on the root and the chain, so a
        #                   learned chain changes the interval from the next
        #                   replan on.
        #               replan_depth <= 0 never replans, in either mode.
        #               sigma_max and max_replan_depth apply only to "depth".
        #   "forecast"  at each task start, enumerate trajectories from the
        #               active task with leaf_distribution and replan if, with
        #               no harvest, some capacitor can be overdrawn within
        #               forecast_horizon transitions (1 = by the next task)
        #               with probability above forecast_risk (0 = "can"),
        #               counting each capacitor's leakage while other
        #               capacitors run tasks, and if a replan can help: some
        #               task that tips a capacitor over has another board
        #               capacitor storing enough for one run of it now
        #               (_replan_can_help; otherwise counted in forecast_gated)
        # visit_rule: n_i for replans over visit_depth transitions from the
        #   active task: "one" (previous behavior), "exp" (expected
        #   visits) or "max" (worst case over reachable trajectories). The
        #   counts scale d_ij, so they act through the weighted objective.
        if replan_trigger not in REPLAN_TRIGGERS:
            raise ValueError(
                f"replan_trigger must be one of {REPLAN_TRIGGERS}, got {replan_trigger!r}"
            )
        if visit_rule not in VISIT_RULES:
            raise ValueError(
                f"visit_rule must be one of {VISIT_RULES}, got {visit_rule!r}"
            )
        self.replan_trigger = replan_trigger
        self.forecast_horizon = forecast_horizon
        self.forecast_risk = forecast_risk
        self.visit_rule = visit_rule
        self.visit_depth = visit_depth
        self.sigma_max = sigma_max

        # Replans (see TaskAssigner.assign): certificate "current", "capacity"
        #   or "mixed" (tasks within forecast_horizon against stored energy,
        #   later ones against a full charge); freeze_board keeps the presolve's
        #   capacitors as the hardware; cover_board keeps a task on each of
        #   them. replan_fallback: on a stranded or infeasible replan, go back
        #   to the presolve plan ("presolve") or keep the current one ("keep").
        # wake_rule: "energy" wakes once the charging capacitor holds
        #   wake_margin x the resumed task's energy; "vmax" waits for v_max,
        #   as LEACS assumes.
        if replan_fallback not in REPLAN_FALLBACKS:
            raise ValueError(
                f"replan_fallback must be one of {REPLAN_FALLBACKS}, got {replan_fallback!r}"
            )
        if wake_rule not in WAKE_RULES:
            raise ValueError(
                f"wake_rule must be one of {WAKE_RULES}, got {wake_rule!r}"
            )
        self.replan_fallback = replan_fallback
        self.wake_rule = wake_rule
        self.wake_margin = wake_margin

        # Execution (see _can_finish): a task runs only while its capacitor can
        # supply the rest of it with no harvest, leakage counted (run_energy).
        # airbag: when it cannot, replan rooted at the task if another board
        #   capacitor stores enough for one run of it now (_replan_can_help),
        #   and pause only if the new map still cannot finish it. False: pause
        #   at once, as LEACS and the static map must, since they never replan.
        self.airbag = airbag
        self.airbag_replans = 0

        self.replan_fallbacks = 0
        self._forecast_key = None
        self.forecast_checks = 0
        self.forecast_triggers = 0
        self.forecast_gated = 0
        self.last_forecast = None

        # chain_estimate: the transition probabilities the planner uses for
        # visit counts, the replanning interval and certificate trajectories.
        # The simulated node always walks self.sm.transitions.
        #   "true"     the state machine's own probabilities (previous behavior)
        #   "learned"  a and b from sliding-window beta-binomial posteriors,
        #              Sec. (learning): the outcomes of the last a_window exits
        #              from analyze and the last b_window exits from rx, with
        #              priors Beta(*a_prior) and Beta(*b_prior)
        #   (a, b)     fixed values in (0, 1), e.g. a stale estimate
        # a = P(analyze -> measure) and b = P(rx -> tx), as in the paper. The
        # exit windows fill in every mode, so the estimate can be logged.
        self._set_chain_estimate(chain_estimate, a_window, b_window, a_prior, b_prior)

        self.assignment = None

        # save the startup hash
        # self.save_startup_hash()

        tasks = tasks_from_sm(self.sink.sm)

        self.assigner = TaskAssigner(
            self.caps,
            tasks,
            cap_limit,
            replan_depth,
            qp_weighting=qp_weighting,
            certificate=certificate,
            freeze_board=freeze_board,
            cover_board=cover_board,
            sigma_max=sigma_max,
            max_replan_depth=max_replan_depth,
            standing_time=standing_time,
        )

        result = self.assigner.presolve()
        self.assignment = result["solution"]
        self.presolve_assignment = np.array(result["solution"], dtype=float)
        # Hashed only now: certificate, freeze_board, cover_board,
        # max_replan_depth and standing_time live on the assigner, so a hash
        # taken before it existed gave configs that differ only in them one
        # cache key (the saved pickle's name), and one's results stood in for
        # the others'.
        self.save_startup_hash()

        # set initial sm params
        pairs = self._decode_assignment_result(self.assignment)
        self.sm = self.sink.sm
        self.sm.cap = self.caps[pairs[0][0]]
        self.sm.task_start = 0.0
        self.sm.time = 0.0

        self.last_substate = None
        self.depth = 0
        self.full_lap = 0
        self._reset_exits()

        missing = {"measure", "analyze", "tx", "rx"} - set(self.assigner.task_idx)
        if self.chain_estimate != "true" and missing:
            raise ValueError(
                f"chain_estimate={self.chain_estimate!r} needs tasks {sorted(missing)}"
            )

        self.events = []

    def callback(self, time) -> list[Event]:
        """One simulation step: wake, execution and airbag, harvest routing,
        replanning. Returns this step's events:
            "wake", "sleep"   the node resumed or paused its task
            "replan"          a solve; failed=True when it failed, whatever
                              replan_fallback then did
            "airbag"          the airbag fired; failed=True when the task
                              still had to pause (no capacitor could help, or
                              the replan did not save it)
        "replan" and "airbag" are point events, so they carry ignore=True, and
        an airbag replan also logs its own "replan".
        """
        self.events = []
        active, children = self.sm._get_task_state_id()

        if self.sm.time == 0.0:
            self.sink.connect(1)
            self.sink.disconnect(0)
            self.src.disconnect(1)
        self.sm.time = time

        pairs = self._decode_assignment_result(self.assignment)
        cap_of = {t: c for c, t in pairs}

        # Before the pause check: entering a task whose capacitor is empty, that
        # check overwrites last_substate with the new task (the task to resume),
        # which would hide the transition.
        depth = self.depth
        self._record_transition(active, time)
        entered = self.depth > depth  # active was entered from another task

        # Wake rule: a sleeping node resumes its task once that task's
        # capacitor holds the wake threshold (see wake_rule).
        if active == "sleep":
            # with no task run yet, the sink wakes into its first task
            resume = self.last_substate or self.assigner.tasks[0].name
            j = cap_of[self.assigner.task_idx[resume]]
            if self._charged(resume, self.caps[j]):
                self.sm.send("wake")
                active, children = self.sm._get_task_state_id()
                self.events.append(Event("wake", time))

        # Execution rule: run a task only while its capacitor can finish it. If
        # it cannot, the airbag first tries a replan onto another capacitor;
        # otherwise pause and charge. With charge_every_task, a task entered
        # from another task also pauses until its capacitor meets the wake rule.
        airbag_fired = False
        if active not in (None, "sleep"):
            j = cap_of[self.assigner.task_idx[active]]
            wait = (
                self.charge_every_task
                and entered
                and not self._charged(active, self.caps[j])
            )
            if not wait and self.airbag and not self._can_finish(active, self.caps[j]):
                airbag_fired = self._airbag_replan(time, active, cap_of)
                if airbag_fired:
                    pairs = self._decode_assignment_result(self.assignment)
                    cap_of = {t: c for c, t in pairs}
                    j = cap_of[self.assigner.task_idx[active]]

            can_finish = not wait and self._can_finish(active, self.caps[j])
            if airbag_fired:
                self.events.append(
                    Event("airbag", time, ignore=True, failed=not can_finish)
                )
            if can_finish:
                self.sm.cap = self.caps[j]
            else:
                self.sm.send("pause")
                self.last_substate, active = active, "sleep"
                self.events.append(Event("sleep", time))

        assigned, charging = None, []
        if active == "sleep":
            resume = self.assigner.task_idx[
                self.last_substate or self.assigner.tasks[0].name
            ]
            j = cap_of[resume]
            charging = [j]
            self.sm.cap = self.caps[j]  # wake test == charging cap
            task = self.assigner.tasks[resume]

        elif active is not None:
            assigned = cap_of[self.assigner.task_idx[active]]
            charging = [cap_of[t] for t in np.ravel(children) if cap_of[t] != assigned]

        charging, feed_active = self._route_harvest(assigned, charging, cap_of, active)

        for i, cap in enumerate(self.caps):
            if i == assigned:
                cap.disconnect(0)
                cap.connect(1)
            elif i in charging:
                cap.connect(0)
                cap.disconnect(1)
            else:
                cap.disconnect(0)
                cap.disconnect(1)

        if feed_active:
            self.src.disconnect(0)
            self.src.connect(1)
        else:
            self.src.disconnect(1)
            self.src.connect(0)

        # _should_replan runs every step so trigger schedules advance; a solve
        # the airbag already made this step is not repeated.
        if self._should_replan(active, cap_of) and not airbag_fired:
            self._replan(time, active)

        if active != "sleep":
            self.last_substate = active
        self._update_sink()

        return self.events

    def set_plan(self, z):
        self.assignment = np.array(z, dtype=float)
        self.assigner.set_board(z)

    def _replan(self, time, active):
        """Re-solve the map from the present charge state, rooted at the running
        task (or, asleep, the task to resume); on a failed solve, apply
        replan_fallback."""
        root = (
            active
            if active not in (None, "sleep")
            else (self.last_substate or self.assigner.tasks[0].name)
        )
        try:
            result = self.assigner.assign(
                time,
                visits=self._visits(active),
                root=self.assigner.task_idx[root],
                P=self._transition_rows(),
                horizon=self.forecast_horizon,
            )
        except ValueError:
            result = None

        ok = result is not None and result["status"] in ("OPTIMAL", "FEASIBLE")
        if ok:
            self.assignment = result["solution"]
        elif self.replan_fallback == "presolve":
            self.assignment = self.presolve_assignment.copy()
            self.replan_fallbacks += 1
        self.events.append(Event("replan", time, ignore=True, failed=not ok))

    def _charged(self, name, cap):
        """Wake rule: True once cap holds enough to start task `name`."""
        if self.wake_rule == "vmax":
            return cap.voltage >= cap.v_max  # as LEACS assumes
        task = self.assigner.tasks[self.assigner.task_idx[name]]
        full = 0.5 * cap.farads * (cap.v_max**2 - cap.v_min**2)
        # Capped at a full charge: with the margin, a tightly sized capacitor
        # could otherwise never wake (2.2 mF holds 8.27 mJ; 1.1 x Transmit
        # needs 8.69 mJ).
        return cap.energy - cap.min_energy >= min(self.wake_margin * run_energy(task, cap), full)

    def _can_finish(self, name, cap):
        """True if cap can supply the rest of the running task `name` with no
        harvest: its draw and cap's leakage over the remaining time."""
        task = self.assigner.tasks[self.assigner.task_idx[name]]
        remaining = task.duration - (self.sm.time - self.sm.task_start)
        return cap.energy - run_energy(task, cap, remaining) > cap.min_energy

    def _airbag_replan(self, time, active, cap_of):
        """Replan rooted at `active` if another board capacitor stores enough
        for one run of it now. Returns True if it replanned; whether that saved
        the task is logged by callback, after it checks the task again."""
        i = self.assigner.task_idx[active]
        plan = [cap_of[k] for k in range(self.assigner.N)]
        costs = [[run_energy(t, c) for c in self.caps] for t in self.assigner.tasks]
        available = [max(c.energy - c.min_energy, 0.0) for c in self.caps]
        if not self._replan_can_help({i}, plan, costs, available, self._board(cap_of)):
            self.events.append(Event("airbag", time, ignore=True, failed=True))
            return False
        self.airbag_replans += 1
        self._replan(time, active)
        return True

    def _set_chain_estimate(self, chain_estimate, a_window, b_window, a_prior, b_prior):
        """Validate and store the chain_estimate settings (see __init__)."""
        if isinstance(chain_estimate, str):
            if chain_estimate not in CHAIN_ESTIMATES:
                raise ValueError(
                    f"chain_estimate must be one of {CHAIN_ESTIMATES} or (a, b), "
                    f"got {chain_estimate!r}"
                )
        else:
            a, b = (float(v) for v in chain_estimate)
            # Inside (0, 1) the estimate keeps the chain's nonzero entries, so
            # the certificate's trajectories are unchanged, Sec. (learning).
            if not (0.0 < a < 1.0 and 0.0 < b < 1.0):
                raise ValueError(f"fixed (a, b) must lie in (0, 1), got {(a, b)}")
            chain_estimate = (a, b)
        if a_window < 1 or b_window < 1:
            raise ValueError(
                f"windows must be >= 1, got a_window={a_window}, b_window={b_window}"
            )
        a_prior = tuple(float(v) for v in a_prior)
        b_prior = tuple(float(v) for v in b_prior)
        # Positive pseudo-counts keep a-hat and b-hat in (0, 1), for the same reason.
        if len(a_prior) != 2 or len(b_prior) != 2 or min(a_prior + b_prior) <= 0:
            raise ValueError(
                f"priors must be two positive pseudo-counts, got {a_prior}, {b_prior}"
            )
        self.chain_estimate = chain_estimate
        self.a_window, self.b_window = int(a_window), int(b_window)
        self.a_prior, self.b_prior = a_prior, b_prior

    def _reset_exits(self):
        """Empty the exit windows. 1 marks the branch the paper names:
        analyze -> measure (probability a) or rx -> tx (probability b)."""
        self.a_exits = deque(maxlen=self.a_window)
        self.b_exits = deque(maxlen=self.b_window)

    def _record_transition(self, active, time):
        """Count a task-to-task transition into `active`, once per transition:
        depth counts transitions, full_lap rx -> measure, and the exit windows
        record each exit from analyze and rx."""
        if active in (None, "sleep") or not self.last_substate:
            return
        if active == self.last_substate:
            return
        self.depth += 1
        if self.last_substate == "analyze" and active in ("measure", "tx"):
            self.a_exits.append(int(active == "measure"))
        elif self.last_substate == "rx" and active in ("measure", "tx"):
            self.b_exits.append(int(active == "tx"))
            if active == "measure":
                self.full_lap += 1
        self.events.append(Event(f"{self.last_substate}2{active}", time))

    @staticmethod
    def _posterior_mean(exits, prior):
        """Beta posterior mean, Eq. (posterior): (alpha + s) / (alpha + beta + l)
        for s ones among the l outcomes in the window."""
        alpha, beta = prior
        return (alpha + sum(exits)) / (alpha + beta + len(exits))

    def posterior_ab(self):
        """(a-hat, b-hat) from the exit windows, whatever chain_estimate is."""
        return (
            self._posterior_mean(self.a_exits, self.a_prior),
            self._posterior_mean(self.b_exits, self.b_prior),
        )

    def _transition_rows(self):
        """Transition matrix rows in task order, as the planner sees them (see
        chain_estimate). Fresh arrays, so the planner can never write to
        self.sm.transitions, which the simulated node walks."""
        rows = [
            np.array(self.sm.transitions[t.name], dtype=float)
            for t in self.assigner.tasks
        ]
        if self.chain_estimate == "true":
            return rows
        a, b = (
            self.posterior_ab()
            if self.chain_estimate == "learned"
            else self.chain_estimate
        )
        i = self.assigner.task_idx
        analyze, rx = np.zeros_like(rows[i["analyze"]]), np.zeros_like(rows[i["rx"]])
        analyze[i["measure"]], analyze[i["tx"]] = a, 1.0 - a
        rx[i["tx"]], rx[i["measure"]] = b, 1.0 - b
        rows[i["analyze"]], rows[i["rx"]] = analyze, rx
        return rows

    def _should_replan(self, active, cap_of):
        """Depth trigger or forecast trigger (see replan_trigger)."""
        fire = False
        if self.replan_trigger == "depth":
            if self.assigner.sigma_max is None:
                fire = self.assigner.depth_schedule(self)
            else:
                root = (
                    active
                    if active not in (None, "sleep")
                    else (self.last_substate or self.assigner.tasks[0].name)
                )
                fire = self.assigner.depth_schedule(
                    self, root=self.assigner.task_idx[root], P=self._transition_rows()
                )

        if self.replan_trigger == "forecast" and active not in (None, "sleep"):
            # Once per task start (including a restart after a pause), so the
            # check is edge-triggered like depth_schedule.
            key = (active, self.sm.task_start)
            if key != self._forecast_key:
                self._forecast_key = key
                self.forecast_checks += 1
                tasks = self.assigner.tasks
                plan = [cap_of[i] for i in range(len(tasks))]
                costs = [
                    [(c.leakage * c.voltage + t.cost) * t.duration for c in self.caps]
                    for t in tasks
                ]
                idle = [
                    [c.leakage * c.voltage * t.duration for c in self.caps]
                    for t in tasks
                ]
                available = [max(c.energy - c.min_energy, 0.0) for c in self.caps]
                depth, risky = forecast_brownout(
                    self._transition_rows(),
                    plan=plan,
                    costs=costs,
                    available=available,
                    start=self.assigner.task_idx[active],
                    horizon=self.forecast_horizon,
                    risk=self.forecast_risk,
                    idle=idle,
                )
                self.last_forecast = depth
                if depth is not None:
                    self.forecast_triggers += 1
                    board = self._board(cap_of)
                    if self._replan_can_help(
                        risky, plan, costs, available, board
                    ):
                        fire = True
                    else:
                        self.forecast_gated += 1
        return fire

    @staticmethod
    def _replan_can_help(risky, plan, costs, available, board):
        """True if some task that can tip a capacitor over has another board
        capacitor holding enough stored energy for one run of it now."""
        return any(
            available[k] >= costs[i][k] for i in risky for k in board if k != plan[i]
        )

    def _board(self, cap_of):
        """Board capacitors: the presolve's hardware.
        Falls back to the caps the current plan uses if no board is set."""
        board = getattr(self.assigner, "board", None)
        if board is None:
            return sorted(set(cap_of.values()))
        return [int(j) for j in np.flatnonzero(board)]

    def _visits(self, active):
        """n_i from the active task over visit_depth transitions, or None."""
        if self.visit_rule == "one":
            return None
        root = (
            active
            if active not in (None, "sleep")
            else (self.last_substate or self.assigner.tasks[0].name)
        )
        return visit_counts(
            self._transition_rows(),
            self.assigner.task_idx[root],
            self.visit_depth,
            self.visit_rule,
        )

    def _route_harvest(self, assigned, charging, cap_of, active=None):
        """Decide where harvested energy goes this step.

        Returns (charging, feed_active): the caps to put on the charge line
        (line 0), and whether the source should move to the sink line (line 1)
        to feed the active cap instead.

        A cap needs charge while it is below v_max (with the charge_band
        hysteresis while awake). In priority order:
          1. children of the active task (or, asleep, the task to resume);
          2. the active cap, by connecting the source to the sink line, until
             it first fills during the current task;
          3. one other board capacitor (whether or not the current plan
             gives it a task), the one with the lowest voltage relative to v_max.
        With harvest_routing="children" only tier 1 applies.
        """
        band = self.charge_band if assigned is not None else 0.0

        def needs_charge(j):
            v, v_max = self.caps[j].voltage, self.caps[j].v_max
            if v >= v_max:
                self._full.add(j)
            elif v < v_max - band:
                self._full.discard(j)
            return j not in self._full

        # Tier 1. dict.fromkeys drops duplicates when two children share a cap.
        tier1 = [j for j in dict.fromkeys(charging) if needs_charge(j)]
        if tier1 or self.harvest_routing == "children":
            return tier1, False

        # Tier 2: the active cap. Planner certificates assume no harvest, so
        # feeding the running task only adds margin.
        if assigned is not None and self._fed_task != (active, self.sm.task_start):
            if self.caps[assigned].voltage < self.caps[assigned].v_max:
                return [], True
            self._fed_task = (active, self.sm.task_start)  # filled: stop for this task

        # Tier 3: bank energy in another board cap, whether or not the current
        # plan gives it a task, so no board capacitor is left to drain.
        others = [j for j in self._board(cap_of) if j != assigned and needs_charge(j)]
        if others:
            return [
                min(others, key=lambda k: self.caps[k].voltage / self.caps[k].v_max)
            ], False
        return [], False

    def _decode_assignment_result(
        self,
        assignment,
    ):
        """
        Decode

            z = [x; y]

        into

            [(capacitor_index, task_index), ...].
        """

        assignment = np.asarray(
            assignment,
            dtype=float,
        )

        expected_size = self.assigner.K * (self.assigner.N + 1)

        if assignment.size != expected_size:
            raise ValueError(
                f"Invalid assignment size: "
                f"expected {expected_size}, "
                f"got {assignment.size}"
            )

        K = self.assigner.K
        N = self.assigner.N

        y = assignment[K:].reshape(
            N,
            K,
        )

        threshold = 0.5

        pairs = [
            (cap_idx, task_idx)
            for task_idx in range(N)
            for cap_idx in range(K)
            if y[task_idx, cap_idx] >= threshold
        ]
        return pairs

    def _apply_assignment_to_SM(
        self,
        assignment,
    ):
        pairs = self._decode_assignment_result(assignment)

        active_substate, _ = self.sm._get_task_state_id()
        if active_substate not in (None, "sleep"):
            for cap_idx, task_idx in pairs:
                if task_idx == self.assigner.task_idx[active_substate]:
                    if self.caps[cap_idx].voltage > self.caps[cap_idx].v_min:
                        self.sm.cap = self.caps[cap_idx]
                    break

        elif self.sm.state == "sleep":
            pass

        else:
            pass

        return pairs

    def _update_sink(self):
        self.sink.run_sm()


if __name__ == "__main__":
    M = 2
    replan_depth = 3

    CONST_VOLTAGE = 3.2

    cap_values = [
        6e-3,
        6e-4,
        6e-3,
    ]

    src = SineSource(
        1.70e-2,
        1.70e-2,
        0.50,
        0.00,
        duration=100,
        dt=0.01,
    )

    caps = [
        LeacsCapacitor(
            c,
            v_min=1.7,
            v_max=3.2,
        )
        for c in cap_values
    ]

    sink = SMSink(init_MATRSinkSM(caps[0]))

    config = LeacSimConfig(
        cap_limit=M, replan_depth=replan_depth, src=src, caps=caps, sink=sink, p_lines=2
    )

    sim = CapacitorStorageSim(config)

    start = time.time()

    sim.run()

    print(f"runtime: {time.time() - start}")

    sim.plot()
    sim.show()
