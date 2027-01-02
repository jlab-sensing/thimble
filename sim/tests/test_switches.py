import unittest

from sim.models import (
    BaseSwitch,
    CapacitorStorageSim,
    CapacitorStorageSimConfig,
    ConstantSink,
    ConstantSource,
    IdealCapacitor,
    Switches,
    _check_src_sink_disconnected,
)


class MyConfig(CapacitorStorageSimConfig):
    def callback(self, time: float):
        # connect caps
        for cap in self.caps:
            cap.connect(0)

        if time < 0.5:
            self.src.connect(0)
            self.sink.disconnect(0)
        elif time >= 0.5:
            self.src.disconnect(0)
            self.sink.connect(0)


def create_sim(switch: BaseSwitch) -> CapacitorStorageSim:
    """Create a test configuration

    Args:
        switch: Switch model

    Returns:
        Simulation config
    """

    cap_values = [10e-6, 100e-6]

    src = ConstantSource(0.1, voltage=1.0, duration=2, dt=1)
    caps = [IdealCapacitor(c) for c in cap_values]
    sink = ConstantSink(0.1)

    config = MyConfig(src, caps, sink, len(caps), sw=switch)

    sim = CapacitorStorageSim(config)

    return sim


class TestTemplate(unittest.TestCase):
    def test_ideal(self):
        sim = create_sim(Switches.IdealSwitch())
        sim.run()

        self.assertTrue(True)

    # THESE DO NOT WORK
    # One of them completely segfaults the test

    # def test_DMP1555UFA(self):
    #    sim = create_sim(Switches.DMP1555UFA())
    #    sim.run()

    #    self.assertTrue(True)

    # def test_DMP21D2UFA(self):
    #    sim = create_sim(Switches.DMP21D2UFA())
    #    sim.run()

    #    self.assertTrue(True)

    # def test_RZM002P02(self):
    #    sim = create_sim(Switches.RZM002P02())
    #    sim.run()

    #    self.assertTrue(True)

    # def test_BSS223PW(self):
    #    sim = create_sim(Switches.DMP1555UFA())
    #    sim.run()

    #    self.assertTrue(True)

    # def test_SSM3J36FS(self):
    #    sim = create_sim(Switches.SSM3J36FS())
    #    sim.run()

    #    self.assertTrue(True)


class TestSrcSinkIsolation(unittest.TestCase):
    def _make_config(
        self, cls: type[CapacitorStorageSimConfig] = CapacitorStorageSimConfig
    ) -> CapacitorStorageSimConfig:
        src = ConstantSource(0.1, voltage=1.0, duration=2, dt=1)
        caps = [IdealCapacitor(10e-6), IdealCapacitor(100e-6)]
        sink = ConstantSink(0.1)
        return cls(src, caps, sink, len(caps), sw=Switches.IdealSwitch())

    def test_same_line_raises_runtime_error(self):
        config = self._make_config()
        config.src.connect(0)
        config.sink.connect(0)

        with self.assertRaisesRegex(RuntimeError, r"power line\(s\) 0"):
            _check_src_sink_disconnected(config, 0.5)

    def test_different_lines_pass(self):
        config = self._make_config()
        config.src.connect(0)
        config.sink.connect(1)

        _check_src_sink_disconnected(config, 0.5)

    def test_only_src_or_sink_connected_passes(self):
        config = self._make_config()
        config.src.connect(0)
        _check_src_sink_disconnected(config, 0.5)

        config.reset()
        config.sink.connect(0)
        _check_src_sink_disconnected(config, 0.5)

    def test_allow_src_sink_connected_skips_check(self):
        config = self._make_config()
        config.allow_src_sink_connected = True
        config.src.connect(0)
        config.sink.connect(0)

        _check_src_sink_disconnected(config, 0.5)

    def test_sim_run_raises_when_callback_shares_line(self):
        class SharedLineConfig(CapacitorStorageSimConfig):
            def callback(self, time: float):
                for cap in self.caps:
                    cap.connect(0)
                self.src.connect(0)
                self.sink.connect(0)

        config = self._make_config(SharedLineConfig)
        sim = CapacitorStorageSim(config)

        with self.assertRaisesRegex(RuntimeError, r"power line\(s\) 0"):
            sim.run()

    def test_startup_hash_unchanged(self):
        cfg_default = self._make_config()

        class OptInConfig(CapacitorStorageSimConfig):
            allow_src_sink_connected = True

        cfg_opt_in = self._make_config(OptInConfig)
        self.assertNotIn("allow_src_sink_connected", vars(cfg_default))
        self.assertNotIn("allow_src_sink_connected", vars(cfg_opt_in))
        self.assertEqual(cfg_default.startup_hash, cfg_opt_in.startup_hash)
        self.assertEqual(cfg_default._hash(), cfg_opt_in._hash())


if __name__ == "__main__":
    unittest.main()
