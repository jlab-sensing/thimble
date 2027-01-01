import io
import os
import queue
import threading
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sim.models import (
    DEFAULT_MAX_INDIVIDUAL_BARS,
    Capacitor,
    CapacitorStorageSimConfig,
    ConstantSink,
    ConstantSource,
    CVCapacitor,
    IdealCapacitor,
    SimulationRunner,
    simulation_config_matrix,
)


class MyConfig(CapacitorStorageSimConfig):
    def callback(self, time: float):

        # connect caps
        for cap in self.caps:
            cap.connect(0)

        if time < 30:
            self.src.connect(0)
            self.sink.disconnect(0)
        else:
            self.src.disconnect(0)
            self.sink.connect(0)


def create_config(caps: list[Capacitor]):
    src = ConstantSource(0.1, dt=0.1, duration=60.0, voltage=3.3)
    sink = ConstantSink(0.00001)
    config = MyConfig(src, caps, sink, len(caps))
    return config


def create_runner_configs() -> list[CapacitorStorageSimConfig]:
    cap_values = [10e-6, 47e-6, 100e-6]

    ideal_caps = [IdealCapacitor(c) for c in cap_values]
    ideal_config = create_config(ideal_caps)
    ideal_config.name = "Ideal"

    cv_caps = [CVCapacitor(c) for c in cap_values]
    cv_config = create_config(cv_caps)
    cv_config.name = "Leaky"

    #
    # Runner
    #

    configs = [
        ideal_config,
        cv_config,
    ]

    return configs


class TestRunner(unittest.TestCase):
    def test_runner(self):
        configs = create_runner_configs()
        runner = SimulationRunner(configs)

        with redirect_stderr(io.StringIO()):
            runner.run()

        runner.plot()

        self.assertTrue(True)

    def test_runner_no_progress_bar(self):
        configs = create_runner_configs()
        runner = SimulationRunner(configs)
        runner.run(progress_bar=False)
        runner.plot()

        self.assertTrue(True)

    def test_simulation_config_matrix_basic(self):
        configs = simulation_config_matrix(
            [IdealCapacitor, CVCapacitor],
            [10e-6, 47e-6, 100e-6],
            [ConstantSource],
            {"power": 0.1, "dt": 0.1, "duration": 60.0, "voltage": 3.3},
            [ConstantSink],
            {"power": 0.1},
            [MyConfig],
            {"p_lines": 2},
        )

        self.assertEqual(2, len(configs))

        runner = SimulationRunner(configs)
        runner.run(progress_bar=False)
        runner.plot()

        self.assertTrue(True)

    def test_simulation_config_matrix_cap(self):
        configs = simulation_config_matrix(
            [IdealCapacitor, CVCapacitor],
            [[10e-6, 47e-6, 100e-6], [22e-6, 47e-6, 330e-6]],
            [ConstantSource],
            {"power": 0.1, "dt": 0.1, "duration": 60.0, "voltage": 3.3},
            [ConstantSink],
            {"power": 0.1},
            [MyConfig],
            {"p_lines": 2},
        )

        self.assertEqual(4, len(configs))

        runner = SimulationRunner(configs)
        runner.run(progress_bar=False)
        runner.plot()

        self.assertTrue(True)


class _FakeBar:
    """Minimal stand-in for tqdm that records updates and lifecycle calls."""

    def __init__(self, total=0, desc="", position=None, bar_format=""):
        self.total = total
        self.desc = desc
        self.position = position
        self.bar_format = bar_format
        self.n = 0.0
        self.postfix = ""
        self.updates: list[float] = []
        self.refresh_count = 0
        self.closed = False

    def update(self, delta: float) -> None:
        self.updates.append(delta)
        self.n += delta

    def set_postfix_str(self, s: str, refresh: bool = True) -> None:
        self.postfix = s
        if refresh:
            self.refresh()

    def refresh(self) -> None:
        self.refresh_count += 1

    def close(self) -> None:
        self.closed = True


class _FakeManager:
    def __init__(self, q: queue.Queue):
        self._queue = q

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def Queue(self) -> queue.Queue:
        return self._queue


class _FakePool:
    def __init__(self, starmap_fn):
        self._starmap_fn = starmap_fn
        self.params = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def starmap(self, func, params):
        self.params = list(params)
        return self._starmap_fn(func, self.params)


def _make_stub_configs(count: int, duration: float = 10.0) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(name=f"cfg-{i}", src=SimpleNamespace(duration=duration))
        for i in range(count)
    ]


class TestRunnerProgressBar(unittest.TestCase):
    def test_empty_configs_returns_empty_without_resources(self):
        runner = SimulationRunner([])
        with (
            patch("sim.models.Manager") as mock_manager,
            patch("sim.models.Pool") as mock_pool,
            patch("sim.models.tqdm") as mock_tqdm,
        ):
            results = runner.run()

        self.assertEqual(results, [])
        self.assertEqual(runner.results, [])
        mock_manager.assert_not_called()
        mock_pool.assert_not_called()
        mock_tqdm.assert_not_called()

    def test_small_run_creates_individual_bars(self):
        configs = _make_stub_configs(3, duration=10.0)
        runner = SimulationRunner(configs)
        q: queue.Queue = queue.Queue()
        bars: list[_FakeBar] = []

        def fake_tqdm(**kwargs):
            bar = _FakeBar(**kwargs)
            bars.append(bar)
            return bar

        def fake_starmap(_func, params):
            for idx, _cfg, msg_q in params:
                msg_q.put(("progress", idx, 4.0))
                msg_q.put(("done", idx))
            return [f"res-{idx}" for idx, _, _ in params]

        with (
            patch("sim.models.Manager", return_value=_FakeManager(q)),
            patch("sim.models.Pool", return_value=_FakePool(fake_starmap)),
            patch("sim.models.tqdm", side_effect=fake_tqdm),
            patch(
                "sim.models.shutil.get_terminal_size",
                return_value=os.terminal_size((80, 24)),
            ),
        ):
            results = runner.run(progress_bar=True)

        self.assertEqual(results, ["res-0", "res-1", "res-2"])
        self.assertEqual(len(bars), 3)
        for idx, bar in enumerate(bars):
            self.assertEqual(bar.position, idx)
            self.assertEqual(bar.desc, f"cfg-{idx}")
            self.assertEqual(bar.total, 10.0)
            self.assertEqual(bar.n, 10.0)
            self.assertEqual(
                bar.bar_format,
                "{desc}: {percentage:3.0f}%|{bar}| {elapsed}<{remaining}",
            )
            self.assertEqual(bar.updates, [4.0, 6.0])
            self.assertTrue(bar.closed)

    def test_large_run_uses_single_overall_bar_monotonically(self):
        n_runs = DEFAULT_MAX_INDIVIDUAL_BARS + 4
        configs = _make_stub_configs(n_runs, duration=10.0)
        runner = SimulationRunner(configs)
        q: queue.Queue = queue.Queue()
        bars: list[_FakeBar] = []

        def fake_tqdm(**kwargs):
            bar = _FakeBar(**kwargs)
            bars.append(bar)
            return bar

        def fake_starmap(_func, params):
            for idx, _cfg, msg_q in params:
                msg_q.put(("progress", idx, 5.0))
                msg_q.put(("progress", idx, 3.0))  # regression: ignored
                msg_q.put(("progress", idx, -2.0))  # negative: ignored
                msg_q.put(("progress", idx, 99.0))  # overshoot: clamped to 10.0
                msg_q.put(("done", idx))
                msg_q.put(("done", idx))  # duplicate: not double-counted
            return [f"res-{idx}" for idx, _, _ in params]

        with (
            patch("sim.models.Manager", return_value=_FakeManager(q)),
            patch("sim.models.Pool", return_value=_FakePool(fake_starmap)),
            patch("sim.models.tqdm", side_effect=fake_tqdm),
        ):
            results = runner.run(progress_bar=True, max_individual_bars=8)

        self.assertEqual(len(results), n_runs)
        self.assertEqual(len(bars), 1)
        overall = bars[0]
        self.assertEqual(overall.desc, "Simulations")
        self.assertEqual(
            overall.bar_format,
            "{desc}: {percentage:3.0f}%|{bar}| {elapsed}<{remaining}{postfix}",
        )
        self.assertEqual(overall.total, 10.0 * n_runs)
        self.assertEqual(overall.n, 10.0 * n_runs)
        self.assertTrue(all(d > 0 for d in overall.updates))
        self.assertEqual(overall.postfix, f"{n_runs}/{n_runs} runs")
        self.assertTrue(overall.closed)

    def test_large_run_zero_duration_tracks_completed_runs(self):
        configs = _make_stub_configs(3, duration=0.0)
        runner = SimulationRunner(configs)
        q: queue.Queue = queue.Queue()
        bars: list[_FakeBar] = []

        def fake_tqdm(**kwargs):
            bar = _FakeBar(**kwargs)
            bars.append(bar)
            return bar

        def fake_starmap(_func, params):
            for idx, _cfg, msg_q in params:
                msg_q.put(("progress", idx, 5.0))
                msg_q.put(("done", idx))
                msg_q.put(("done", idx))
            return [None] * len(params)

        with (
            patch("sim.models.Manager", return_value=_FakeManager(q)),
            patch("sim.models.Pool", return_value=_FakePool(fake_starmap)),
            patch("sim.models.tqdm", side_effect=fake_tqdm),
        ):
            runner.run(progress_bar=True, max_individual_bars=1)

        self.assertEqual(len(bars), 1)
        overall = bars[0]
        self.assertEqual(overall.total, 3)
        self.assertEqual(overall.n, 3)
        self.assertEqual(overall.updates, [1, 1, 1])
        self.assertEqual(overall.postfix, "3/3 runs")
        self.assertTrue(overall.closed)

    def test_progress_bar_false_skips_manager_and_tqdm(self):
        configs = _make_stub_configs(4, duration=10.0)
        runner = SimulationRunner(configs)
        pool = _FakePool(lambda _func, params: [f"res-{idx}" for idx, _, _ in params])

        with (
            patch("sim.models.Manager") as mock_manager,
            patch("sim.models.Pool", return_value=pool),
            patch("sim.models.tqdm") as mock_tqdm,
        ):
            results = runner.run(progress_bar=False)

        self.assertEqual(results, ["res-0", "res-1", "res-2", "res-3"])
        mock_manager.assert_not_called()
        mock_tqdm.assert_not_called()
        self.assertTrue(all(msg_q is None for _, _, msg_q in pool.params))

    def test_cached_run_sim_emits_done_only_when_queue_present(self):
        cfg = _make_stub_configs(1, duration=10.0)[0]
        runner = SimulationRunner([cfg])
        sentinel = object()
        q: queue.Queue = queue.Queue()

        with patch.object(runner, "_check_results_exist", return_value=sentinel):
            self.assertIs(runner._run_sim(2, cfg, queue=q), sentinel)
            self.assertIs(runner._run_sim(2, cfg, queue=None), sentinel)

        self.assertEqual(q.get_nowait(), ("done", 2))
        self.assertTrue(q.empty())

    def test_run_sim_without_queue_passes_none_progress(self):
        cfg = _make_stub_configs(1, duration=0.0)[0]
        runner = SimulationRunner([cfg])
        fake_sim = MagicMock()
        fake_sim.run.return_value = "ok"

        with (
            patch.object(runner, "_check_results_exist", return_value=None),
            patch("sim.models.CapacitorStorageSim", return_value=fake_sim) as mock_sim,
        ):
            result = runner._run_sim(0, cfg, queue=None)

        self.assertEqual(result, "ok")
        mock_sim.assert_called_once_with(cfg, progress=None)

    def test_worker_exception_joins_listener_and_does_not_snap_bar(self):
        configs = _make_stub_configs(2, duration=60.0)
        runner = SimulationRunner(configs)
        q: queue.Queue = queue.Queue()
        bars: list[_FakeBar] = []
        created_threads: list[threading.Thread] = []
        real_thread = threading.Thread

        def fake_tqdm(**kwargs):
            bar = _FakeBar(**kwargs)
            bars.append(bar)
            return bar

        def tracking_thread(*args, **kwargs):
            t = real_thread(*args, **kwargs)
            created_threads.append(t)
            return t

        def failing_starmap(_func, params):
            params[0][2].put(("progress", 0, 20.0))
            raise RuntimeError("worker boom")

        with (
            patch("sim.models.Manager", return_value=_FakeManager(q)),
            patch("sim.models.Pool", return_value=_FakePool(failing_starmap)),
            patch("sim.models.tqdm", side_effect=fake_tqdm),
            patch("sim.models.threading.Thread", side_effect=tracking_thread),
            self.assertRaisesRegex(RuntimeError, "worker boom"),
        ):
            runner.run(progress_bar=True, max_individual_bars=8)

        self.assertEqual(len(created_threads), 1)
        self.assertFalse(created_threads[0].is_alive())
        self.assertEqual(len(bars), 2)
        self.assertEqual(bars[0].n, 20.0)
        self.assertEqual(bars[1].n, 0.0)
        self.assertTrue(all(bar.closed for bar in bars))


if __name__ == "__main__":
    unittest.main()
