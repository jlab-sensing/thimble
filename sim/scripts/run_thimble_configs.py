#!/usr/bin/env python

"""Run Thimble (LeacSimConfig) on the pwr_cars Bonito trace, node1 to node5.

simulation_config_matrix crosses the source dicts (node1..node5; node0 trains
LEACS) with the LeacSimConfig dicts below. Each config's results go to
data/submission/thimble/ as one pickle named by its startup hash.

LeacSimConfig options set in the dicts
--------------------------------------
Circuit (CapacitorStorageSimConfig; src, caps, sink and name come from the matrix)
  p_lines           switched power lines per capacitor (2: charge + load line)
  sw                switch model, e.g. Switches.IdealSwitch(); None: the
                    models.py default

Design-time board and objective (the presolve)
  cap_limit         M, most capacitors on the board
  qp_weighting      load operator of the quadratic objective:
                    "unweighted" tasks per capacitor
                    | "weighted" task energy per capacitor
                    | "standing" weighted, plus each board capacitor's
                      standing leakage L_j * standing_time (task costs then
                      leave leakage out, so it counts once)
  standing_time     s, "standing" only; None: 1/kappa = 100 s

When to replan
  replan_trigger    "depth" every replan_depth task transitions (or on the
                      sigma_max schedule)
                    | "forecast" when some capacitor may be overdrawn within
                      forecast_horizon transitions
  replan_depth      depth trigger interval; <= 0 never replans (a static plan)
  sigma_max         J, "depth" only; None: every replan_depth transitions
                    | float: the next replan at the first depth where the
                      energy forecast's standard deviation reaches sigma_max
                      (capped at max_replan_depth)
  forecast_horizon  h, transitions the "forecast" trigger looks ahead
  forecast_risk     epsilon: "forecast" replans when P(overdraw within h) > epsilon

What a replan solves
  visit_rule        visit counts n_i that scale the costs d_ij: "one"
                    | "exp" (expected visits) | "max" (worst case)
  visit_depth       D, transitions from the active task the counts cover
  certificate       energy a replan checks each task against:
                    "mixed" (tasks within forecast_horizon vs stored energy,
                      later ones vs a full charge)
                    | "current" (all vs stored) | "capacity" (all vs full)
  freeze_board      True: replans keep the presolve's capacitors and change
                      only which task uses which
                    | False: replans may pick any cap_limit capacitors
  cover_board       True: every board capacitor keeps at least one task
                    | False: replans may concentrate tasks on fewer
  replan_fallback   on a stranded or infeasible replan: "presolve" (revert to
                    the design-time map) | "keep" (keep the current map)

Runtime
  wake_rule         "vmax" wake once the charging capacitor reaches V_max, as
                      LEACS assumes
                    | "energy" once it holds wake_margin x the resumed
                      task's energy
  wake_margin       "energy" wake target, in runs of the resumed task
  harvest_routing   "children" charge the next tasks' capacitors, else idle
                    | "fallback" then the running capacitor, then another
                      board capacitor
  charge_band       V: while awake, a capacitor that reached V_max counts as
                    full until it falls this far below
  a_window          L_a, window of the Beta-Binomial estimate of a
  b_window          L_b, window of the Beta-Binomial estimate of b
                    (both only with chain_estimate="learned"; default "true")
  airbag            True: when a task cannot finish, replan rooted at it
                      before pausing
                    | False: pause at once (a static plan never replans)

Set on every config after the matrix (CHARGE_EVERY_TASK, not a dict key)
  charge_every_task True: every task starts only once its capacitor meets the
                      wake rule, as LEACS's trace replay does
                    | False: a task starts on residual charge when it can finish
"""

import os
import time

from sim.callback import LeacSimConfig
from sim.models import (
    BonitoSource,
    CVCapacitor,
    SimulationRunner,
    SMSink,
    capacitor_list,
    simulation_config_matrix,
)
from sim.state_machines import MATRSinkSM

filepath = os.path.dirname(__file__)
results_dir = os.path.join(filepath, "..", "data", "submission", "thimble")
# charge_every_task: see LeacSimConfig. True matches the LEACS baseline
# (run_leacs_baseline.py), so the two differ only in their plans.
# CHARGE_EVERY_TASK = True
CHARGE_EVERY_TASK = False

if __name__ == "__main__":
    # A = 0.95  # P(analyze -> measure)
    # B = 0.03  # P(rx -> tx)
    A = 0.65  # P(analyze -> measure)
    B = 0.25  # P(rx -> tx)
    # E6 catalog, millifarad decade: 1.0, 1.5, 2.2, 3.3, 4.7, 6.8 mF
    caps = capacitor_list(1e-3, 6.8e-3, decade="E6") * 2

    configs = simulation_config_matrix(
        [CVCapacitor],
        caps,
        [
            BonitoSource,
            BonitoSource,
            BonitoSource,
            BonitoSource,
            BonitoSource
        ],
        [
            # node0 trains LEACS (run_leacs_baseline.py), so it is not a test node
            {"duration": 3600, "downsample": 10000, "name": "node1"},
            {"duration": 3600, "downsample": 10000, "name": "node2"},
            {"duration": 3600, "downsample": 10000, "name": "node3"},
            {"duration": 3600, "downsample": 10000, "name": "node4"},
            {"duration": 3600, "downsample": 10000, "name": "node5"},
        ],
        [SMSink],
        {"sink": MATRSinkSM(a=A, b=B, seed=1)},
        [
            LeacSimConfig,
            LeacSimConfig,
            LeacSimConfig,
            LeacSimConfig,
            LeacSimConfig,
            LeacSimConfig,
            LeacSimConfig,
            LeacSimConfig,
            LeacSimConfig,
            LeacSimConfig
        ],
        [
            {
                # --- circuit (CapacitorStorageSimConfig); src, caps, sink and name come from this matrix
                "p_lines": 2,  # switched power lines (charge line + load line)
                "sw": None,  # switch model, e.g. Switches.IdealSwitch(); None: the models.py default
                # --- design-time board and objective
                "cap_limit": 2,  # M: most capacitors on the board
                "qp_weighting": "standing",  # "unweighted" (tasks per cap) | "weighted" (energy per cap) | "standing" (weighted + board standing leakage)
                "standing_time": None,  # s, "standing" only; None: 1/kappa = 100 s
                # --- when to replan
                "replan_trigger": "depth",  # "depth" (every replan_depth transitions) | "forecast" (overdraw risk)
                "replan_depth": 2,  # depth trigger interval; -1: the depth trigger never fires
                #   (with replan_trigger="depth", -1 means no replanning: a static plan)
                "forecast_horizon": 1,  # h: transitions the forecast looks ahead
                "forecast_risk": 0.0,  # epsilon: replan when P(overdraw within h) > epsilon
                # --- what a replan solves
                "visit_rule": "exp",  # visit counts n_i: "one" | "exp" (expected) | "max" (worst case)
                "visit_depth": 1,  # D: transitions the visit counts cover (weighted objective only)
                "certificate": "mixed",  # "mixed" (near tasks vs stored energy, later vs full charge)
                #   | "current" (all vs stored) | "capacity" (all vs full charge)
                "freeze_board": False,  # replans keep the design-time board
                "cover_board": False,  # every board capacitor keeps at least one task
                "replan_fallback": "presolve",  # infeasible replan: "presolve" (revert to design-time map) | "keep"
                # --- runtime
                "wake_rule": "vmax",  # "vmax" (wake at V_max) | "energy" (wake_margin x one run, capped at full)
                "wake_margin": 1.1,  # energy wake target, in runs of the resumed task
                "harvest_routing": "fallback",  # "children" (next tasks' caps, else idle)
                #   | "fallback" (then the running cap, then another board cap)
                "charge_band": 0.05,  # V: while awake, a cap at V_max counts as full until this far below
                "a_window": 32,  # L_a, for the Beta-Binomial model on probability a
                "b_window": 32,  # L_b, for the Beta-Binomial model on probability b
                "sigma_max": 0.0015,  # None (do not adaptively set replan_depth) | float (replan to a depth where energy state uncertainty meets or exceeds sigma_max [units: J])
                "airbag": True,  # engage the airbag replanning safety or not
            },
            {
                # --- circuit (CapacitorStorageSimConfig); src, caps, sink and name come from this matrix
                "p_lines": 2,  # switched power lines (charge line + load line)
                "sw": None,  # switch model, e.g. Switches.IdealSwitch(); None: the models.py default
                # --- design-time board and objective
                "cap_limit": 2,  # M: most capacitors on the board
                "qp_weighting": "standing",  # "unweighted" (tasks per cap) | "weighted" (energy per cap) | "standing" (weighted + board standing leakage)
                "standing_time": None,  # s, "standing" only; None: 1/kappa = 100 s
                # --- when to replan
                "replan_trigger": "depth",  # "depth" (every replan_depth transitions) | "forecast" (overdraw risk)
                "replan_depth": 2,  # depth trigger interval; -1: the depth trigger never fires
                #   (with replan_trigger="depth", -1 means no replanning: a static plan)
                "forecast_horizon": 1,  # h: transitions the forecast looks ahead
                "forecast_risk": 0.0,  # epsilon: replan when P(overdraw within h) > epsilon
                # --- what a replan solves
                "visit_rule": "exp",  # visit counts n_i: "one" | "exp" (expected) | "max" (worst case)
                "visit_depth": 1,  # D: transitions the visit counts cover (weighted objective only)
                "certificate": "mixed",  # "mixed" (near tasks vs stored energy, later vs full charge)
                #   | "current" (all vs stored) | "capacity" (all vs full charge)
                "freeze_board": False,  # replans keep the design-time board
                "cover_board": False,  # every board capacitor keeps at least one task
                "replan_fallback": "presolve",  # infeasible replan: "presolve" (revert to design-time map) | "keep"
                # --- runtime
                "wake_rule": "vmax",  # "vmax" (wake at V_max) | "energy" (wake_margin x one run, capped at full)
                "wake_margin": 1.1,  # energy wake target, in runs of the resumed task
                "harvest_routing": "fallback",  # "children" (next tasks' caps, else idle)
                #   | "fallback" (then the running cap, then another board cap)
                "charge_band": 0.05,  # V: while awake, a cap at V_max counts as full until this far below
                "a_window": 32,  # L_a, for the Beta-Binmoal model on probability a
                "b_window": 32,  # L_b, for the Beta-Binmoal model on probability b
                "sigma_max": None,  # None (do not adaptively set replan_depth) | float (replan to a depth where energy state uncertainty meets or exceeds sigma_max)
                "airbag": True,  # engage the airbag replanning safety or not
            },
            {
                # --- circuit (CapacitorStorageSimConfig); src, caps, sink and name come from this matrix
                "p_lines": 2,  # switched power lines (charge line + load line)
                "sw": None,  # switch model, e.g. Switches.IdealSwitch(); None: the models.py default
                # --- design-time board and objective
                "cap_limit": 2,  # M: most capacitors on the board
                "qp_weighting": "standing",  # "unweighted" (tasks per cap) | "weighted" (energy per cap) | "standing" (weighted + board standing leakage)
                "standing_time": None,  # s, "standing" only; None: 1/kappa = 100 s
                # --- when to replan
                "replan_trigger": "depth",  # "depth" (every replan_depth transitions) | "forecast" (overdraw risk)
                "replan_depth": 2,  # depth trigger interval; -1: the depth trigger never fires
                #   (with replan_trigger="depth", -1 means no replanning: a static plan)
                "forecast_horizon": 1,  # h: transitions the forecast looks ahead
                "forecast_risk": 0.0,  # epsilon: replan when P(overdraw within h) > epsilon
                # --- what a replan solves
                "visit_rule": "exp",  # visit counts n_i: "one" | "exp" (expected) | "max" (worst case)
                "visit_depth": 1,  # D: transitions the visit counts cover (weighted objective only)
                "certificate": "mixed",  # "mixed" (near tasks vs stored energy, later vs full charge)
                #   | "current" (all vs stored) | "capacity" (all vs full charge)
                "freeze_board": False,  # replans keep the design-time board
                "cover_board": False,  # every board capacitor keeps at least one task
                "replan_fallback": "presolve",  # infeasible replan: "presolve" (revert to design-time map) | "keep"
                # --- runtime
                "wake_rule": "vmax",  # "vmax" (wake at V_max) | "energy" (wake_margin x one run, capped at full)
                "wake_margin": 1.1,  # energy wake target, in runs of the resumed task
                "harvest_routing": "fallback",  # "children" (next tasks' caps, else idle)
                #   | "fallback" (then the running cap, then another board cap)
                "charge_band": 0.05,  # V: while awake, a cap at V_max counts as full until this far below
                "a_window": 32,  # L_a, for the Beta-Binmoal model on probability a
                "b_window": 32,  # L_b, for the Beta-Binmoal model on probability b
                "sigma_max": 0.0015,  # None (do not adaptively set replan_depth) | float (replan to a depth where energy state uncertainty meets or exceeds sigma_max)
                "airbag": False,  # engage the airbag replanning safety or not
            },
            {
                # --- circuit (CapacitorStorageSimConfig); src, caps, sink and name come from this matrix
                "p_lines": 2,  # switched power lines (charge line + load line)
                "sw": None,  # switch model, e.g. Switches.IdealSwitch(); None: the models.py default
                # --- design-time board and objective
                "cap_limit": 2,  # M: most capacitors on the board
                "qp_weighting": "standing",  # "unweighted" (tasks per cap) | "weighted" (energy per cap) | "standing" (weighted + board standing leakage)
                "standing_time": None,  # s, "standing" only; None: 1/kappa = 100 s
                # --- when to replan
                "replan_trigger": "depth",  # "depth" (every replan_depth transitions) | "forecast" (overdraw risk)
                "replan_depth": 2,  # depth trigger interval; -1: the depth trigger never fires
                #   (with replan_trigger="depth", -1 means no replanning: a static plan)
                "forecast_horizon": 1,  # h: transitions the forecast looks ahead
                "forecast_risk": 0.0,  # epsilon: replan when P(overdraw within h) > epsilon
                # --- what a replan solves
                "visit_rule": "exp",  # visit counts n_i: "one" | "exp" (expected) | "max" (worst case)
                "visit_depth": 1,  # D: transitions the visit counts cover (weighted objective only)
                "certificate": "mixed",  # "mixed" (near tasks vs stored energy, later vs full charge)
                #   | "current" (all vs stored) | "capacity" (all vs full charge)
                "freeze_board": False,  # replans keep the design-time board
                "cover_board": False,  # every board capacitor keeps at least one task
                "replan_fallback": "presolve",  # infeasible replan: "presolve" (revert to design-time map) | "keep"
                # --- runtime
                "wake_rule": "vmax",  # "vmax" (wake at V_max) | "energy" (wake_margin x one run, capped at full)
                "wake_margin": 1.1,  # energy wake target, in runs of the resumed task
                "harvest_routing": "fallback",  # "children" (next tasks' caps, else idle)
                #   | "fallback" (then the running cap, then another board cap)
                "charge_band": 0.05,  # V: while awake, a cap at V_max counts as full until this far below
                "a_window": 32,  # L_a, for the Beta-Binmoal model on probability a
                "b_window": 32,  # L_b, for the Beta-Binmoal model on probability b
                "sigma_max": None,  # None (do not adaptively set replan_depth) | float (replan to a depth where energy state uncertainty meets or exceeds sigma_max)
                "airbag": False,  # engage the airbag replanning safety or not
            },
            {
                # no replanning: Thimble's design-time map for the whole run, like LEACS's fixed plan
                "p_lines": 2,
                "sw": None,
                "cap_limit": 2,
                "qp_weighting": "standing",
                "standing_time": None,
                "replan_trigger": "depth",
                "replan_depth": -1,  # the depth trigger never fires: a static plan
                "forecast_horizon": 1,
                "forecast_risk": 0.0,
                "visit_rule": "exp",
                "visit_depth": 1,
                "certificate": "mixed",
                "freeze_board": False,
                "cover_board": False,
                "replan_fallback": "presolve",
                "wake_rule": "vmax",
                "wake_margin": 1.1,
                "harvest_routing": "fallback",
                "charge_band": 0.05,
                "a_window": 32,
                "b_window": 32,
                "sigma_max": None,
                "airbag": False,  # the airbag replans, so a no-replan run has none
            },

            {
                # --- circuit (CapacitorStorageSimConfig); src, caps, sink and name come from this matrix
                "p_lines": 2,  # switched power lines (charge line + load line)
                "sw": None,  # switch model, e.g. Switches.IdealSwitch(); None: the models.py default
                # --- design-time board and objective
                "cap_limit": 2,  # M: most capacitors on the board
                "qp_weighting": "standing",  # "unweighted" (tasks per cap) | "weighted" (energy per cap) | "standing" (weighted + board standing leakage)
                "standing_time": None,  # s, "standing" only; None: 1/kappa = 100 s
                # --- when to replan
                "replan_trigger": "depth",  # "depth" (every replan_depth transitions) | "forecast" (overdraw risk)
                "replan_depth": 2,  # depth trigger interval; -1: the depth trigger never fires
                #   (with replan_trigger="depth", -1 means no replanning: a static plan)
                "forecast_horizon": 1,  # h: transitions the forecast looks ahead
                "forecast_risk": 0.0,  # epsilon: replan when P(overdraw within h) > epsilon
                # --- what a replan solves
                "visit_rule": "one",  # visit counts n_i: "one" | "exp" (expected) | "max" (worst case)
                "visit_depth": 1,  # D: transitions the visit counts cover (weighted objective only)
                "certificate": "mixed",  # "mixed" (near tasks vs stored energy, later vs full charge)
                #   | "current" (all vs stored) | "capacity" (all vs full charge)
                "freeze_board": False,  # replans keep the design-time board
                "cover_board": False,  # every board capacitor keeps at least one task
                "replan_fallback": "presolve",  # infeasible replan: "presolve" (revert to design-time map) | "keep"
                # --- runtime
                "wake_rule": "vmax",  # "vmax" (wake at V_max) | "energy" (wake_margin x one run, capped at full)
                "wake_margin": 1.1,  # energy wake target, in runs of the resumed task
                "harvest_routing": "fallback",  # "children" (next tasks' caps, else idle)
                #   | "fallback" (then the running cap, then another board cap)
                "charge_band": 0.05,  # V: while awake, a cap at V_max counts as full until this far below
                "a_window": 32,  # L_a, for the Beta-Binomial model on probability a
                "b_window": 32,  # L_b, for the Beta-Binomial model on probability b
                "sigma_max": 0.0015,  # None (do not adaptively set replan_depth) | float (replan to a depth where energy state uncertainty meets or exceeds sigma_max [units: J])
                "airbag": True,  # engage the airbag replanning safety or not
            },
            {
                # --- circuit (CapacitorStorageSimConfig); src, caps, sink and name come from this matrix
                "p_lines": 2,  # switched power lines (charge line + load line)
                "sw": None,  # switch model, e.g. Switches.IdealSwitch(); None: the models.py default
                # --- design-time board and objective
                "cap_limit": 2,  # M: most capacitors on the board
                "qp_weighting": "standing",  # "unweighted" (tasks per cap) | "weighted" (energy per cap) | "standing" (weighted + board standing leakage)
                "standing_time": None,  # s, "standing" only; None: 1/kappa = 100 s
                # --- when to replan
                "replan_trigger": "depth",  # "depth" (every replan_depth transitions) | "forecast" (overdraw risk)
                "replan_depth": 2,  # depth trigger interval; -1: the depth trigger never fires
                #   (with replan_trigger="depth", -1 means no replanning: a static plan)
                "forecast_horizon": 1,  # h: transitions the forecast looks ahead
                "forecast_risk": 0.0,  # epsilon: replan when P(overdraw within h) > epsilon
                # --- what a replan solves
                "visit_rule": "one",  # visit counts n_i: "one" | "exp" (expected) | "max" (worst case)
                "visit_depth": 1,  # D: transitions the visit counts cover (weighted objective only)
                "certificate": "mixed",  # "mixed" (near tasks vs stored energy, later vs full charge)
                #   | "current" (all vs stored) | "capacity" (all vs full charge)
                "freeze_board": False,  # replans keep the design-time board
                "cover_board": False,  # every board capacitor keeps at least one task
                "replan_fallback": "presolve",  # infeasible replan: "presolve" (revert to design-time map) | "keep"
                # --- runtime
                "wake_rule": "vmax",  # "vmax" (wake at V_max) | "energy" (wake_margin x one run, capped at full)
                "wake_margin": 1.1,  # energy wake target, in runs of the resumed task
                "harvest_routing": "fallback",  # "children" (next tasks' caps, else idle)
                #   | "fallback" (then the running cap, then another board cap)
                "charge_band": 0.05,  # V: while awake, a cap at V_max counts as full until this far below
                "a_window": 32,  # L_a, for the Beta-Binmoal model on probability a
                "b_window": 32,  # L_b, for the Beta-Binmoal model on probability b
                "sigma_max": None,  # None (do not adaptively set replan_depth) | float (replan to a depth where energy state uncertainty meets or exceeds sigma_max)
                "airbag": True,  # engage the airbag replanning safety or not
            },
            {
                # --- circuit (CapacitorStorageSimConfig); src, caps, sink and name come from this matrix
                "p_lines": 2,  # switched power lines (charge line + load line)
                "sw": None,  # switch model, e.g. Switches.IdealSwitch(); None: the models.py default
                # --- design-time board and objective
                "cap_limit": 2,  # M: most capacitors on the board
                "qp_weighting": "standing",  # "unweighted" (tasks per cap) | "weighted" (energy per cap) | "standing" (weighted + board standing leakage)
                "standing_time": None,  # s, "standing" only; None: 1/kappa = 100 s
                # --- when to replan
                "replan_trigger": "depth",  # "depth" (every replan_depth transitions) | "forecast" (overdraw risk)
                "replan_depth": 2,  # depth trigger interval; -1: the depth trigger never fires
                #   (with replan_trigger="depth", -1 means no replanning: a static plan)
                "forecast_horizon": 1,  # h: transitions the forecast looks ahead
                "forecast_risk": 0.0,  # epsilon: replan when P(overdraw within h) > epsilon
                # --- what a replan solves
                "visit_rule": "one",  # visit counts n_i: "one" | "exp" (expected) | "max" (worst case)
                "visit_depth": 1,  # D: transitions the visit counts cover (weighted objective only)
                "certificate": "mixed",  # "mixed" (near tasks vs stored energy, later vs full charge)
                #   | "current" (all vs stored) | "capacity" (all vs full charge)
                "freeze_board": False,  # replans keep the design-time board
                "cover_board": False,  # every board capacitor keeps at least one task
                "replan_fallback": "presolve",  # infeasible replan: "presolve" (revert to design-time map) | "keep"
                # --- runtime
                "wake_rule": "vmax",  # "vmax" (wake at V_max) | "energy" (wake_margin x one run, capped at full)
                "wake_margin": 1.1,  # energy wake target, in runs of the resumed task
                "harvest_routing": "fallback",  # "children" (next tasks' caps, else idle)
                #   | "fallback" (then the running cap, then another board cap)
                "charge_band": 0.05,  # V: while awake, a cap at V_max counts as full until this far below
                "a_window": 32,  # L_a, for the Beta-Binmoal model on probability a
                "b_window": 32,  # L_b, for the Beta-Binmoal model on probability b
                "sigma_max": 0.0015,  # None (do not adaptively set replan_depth) | float (replan to a depth where energy state uncertainty meets or exceeds sigma_max)
                "airbag": False,  # engage the airbag replanning safety or not
            },
            {
                # --- circuit (CapacitorStorageSimConfig); src, caps, sink and name come from this matrix
                "p_lines": 2,  # switched power lines (charge line + load line)
                "sw": None,  # switch model, e.g. Switches.IdealSwitch(); None: the models.py default
                # --- design-time board and objective
                "cap_limit": 2,  # M: most capacitors on the board
                "qp_weighting": "standing",  # "unweighted" (tasks per cap) | "weighted" (energy per cap) | "standing" (weighted + board standing leakage)
                "standing_time": None,  # s, "standing" only; None: 1/kappa = 100 s
                # --- when to replan
                "replan_trigger": "depth",  # "depth" (every replan_depth transitions) | "forecast" (overdraw risk)
                "replan_depth": 2,  # depth trigger interval; -1: the depth trigger never fires
                #   (with replan_trigger="depth", -1 means no replanning: a static plan)
                "forecast_horizon": 1,  # h: transitions the forecast looks ahead
                "forecast_risk": 0.0,  # epsilon: replan when P(overdraw within h) > epsilon
                # --- what a replan solves
                "visit_rule": "one",  # visit counts n_i: "one" | "exp" (expected) | "max" (worst case)
                "visit_depth": 1,  # D: transitions the visit counts cover (weighted objective only)
                "certificate": "mixed",  # "mixed" (near tasks vs stored energy, later vs full charge)
                #   | "current" (all vs stored) | "capacity" (all vs full charge)
                "freeze_board": False,  # replans keep the design-time board
                "cover_board": False,  # every board capacitor keeps at least one task
                "replan_fallback": "presolve",  # infeasible replan: "presolve" (revert to design-time map) | "keep"
                # --- runtime
                "wake_rule": "vmax",  # "vmax" (wake at V_max) | "energy" (wake_margin x one run, capped at full)
                "wake_margin": 1.1,  # energy wake target, in runs of the resumed task
                "harvest_routing": "fallback",  # "children" (next tasks' caps, else idle)
                #   | "fallback" (then the running cap, then another board cap)
                "charge_band": 0.05,  # V: while awake, a cap at V_max counts as full until this far below
                "a_window": 32,  # L_a, for the Beta-Binmoal model on probability a
                "b_window": 32,  # L_b, for the Beta-Binmoal model on probability b
                "sigma_max": None,  # None (do not adaptively set replan_depth) | float (replan to a depth where energy state uncertainty meets or exceeds sigma_max)
                "airbag": False,  # engage the airbag replanning safety or not
            },
            {
                # no replanning: Thimble's design-time map for the whole run, like LEACS's fixed plan
                "p_lines": 2,
                "sw": None,
                "cap_limit": 2,
                "qp_weighting": "standing",
                "standing_time": None,
                "replan_trigger": "depth",
                "replan_depth": -1,  # the depth trigger never fires: a static plan
                "forecast_horizon": 1,
                "forecast_risk": 0.0,
                "visit_rule": "one",
                "visit_depth": 1,
                "certificate": "mixed",
                "freeze_board": False,
                "cover_board": False,
                "replan_fallback": "presolve",
                "wake_rule": "vmax",
                "wake_margin": 1.1,
                "harvest_routing": "fallback",
                "charge_band": 0.05,
                "a_window": 32,
                "b_window": 32,
                "sigma_max": None,
                "airbag": False,  # the airbag replans, so a no-replan run has none
            },
        ],
        # names=[f"unweighted/src{i}" for i in range(4)],
        names=[
            f"standing_replan_adapt_airbag_vmax/src{i}" for i in range(1, 6)
        ] + [
            f"standing_replan_static_airbag_vmax/src{i}" for i in range(1, 6)
        ] + [
            f"standing_replan_adapt_noAirbag_vmax/src{i}" for i in range(1, 6)
        ] + [
            f"standing_replan_static_noAirbag_vmax/src{i}" for i in range(1, 6)
        ] + [
            f"standing_noreplan_noAirbag_vmax/src{i}" for i in range(1, 6)
        ]
        +
        [
            f"standing_replan_adapt_airbag_vmax_one/src{i}" for i in range(1, 6)
        ] + [
            f"standing_replan_static_airbag_vmax_one/src{i}" for i in range(1, 6)
        ] + [
            f"standing_replan_adapt_noAirbag_vmax_one/src{i}" for i in range(1, 6)
        ] + [
            f"standing_replan_static_noAirbag_vmax_one/src{i}" for i in range(1, 6)
        ] + [
            f"standing_noreplan_noAirbag_vmax_one/src{i}" for i in range(1, 6)
        ],
    )

    if CHARGE_EVERY_TASK:
        for cfg in configs:
            cfg.charge_every_task = True
            # LeacSimConfig hashed itself in __init__; rehash so the saved
            # pickle's name (the cache key) sees the setting.
            cfg.save_startup_hash()

    runner = SimulationRunner(configs, results_dir=results_dir)
    start = time.time()
    results = runner.run(progress_bar=True)
    print(f"runtime: {time.time() - start}")
    runner.save()
    # runner.plot()
    # runner.show()
