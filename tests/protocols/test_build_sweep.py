"""build_sweep(): operations return their sweep without running it, and measure() runs that same sweep."""

from __future__ import annotations

from pathlib import Path

import pytest

from labcore.measurement import sweep_parameter
from labcore.protocols.base import PlatformTypes

from cqedtoolbox.protocols.operations.single_qubit import pi_spec, power_rabi, ro_cal, t1


class MutableParameter:
    def __init__(self, value):
        self.value = value

    def __call__(self, value=None):
        if value is None:
            return self.value
        self.value = value
        return value


def bare_operation(cls, platform):
    """Operation instance without __init__ (no parameter manager needed)."""
    operation = object.__new__(cls)
    operation.name = cls.__name__
    operation.data_name = None
    operation.platform_type = platform
    return operation


def fail_if_run(*args, **kwargs):
    raise AssertionError("build_sweep() must not run or save the sweep")


def test_qick_build_sweep_returns_program_without_running(monkeypatch):
    program = object()
    monkeypatch.setattr(power_rabi, "AmplitudeRabiProgram", lambda: program)
    monkeypatch.setattr(power_rabi, "run_and_save_sweep", fail_if_run)

    operation = bare_operation(power_rabi.PowerRabi, PlatformTypes.QICK)

    assert operation.build_sweep() is program


def test_qick_measure_runs_the_built_sweep(monkeypatch):
    program = object()
    ran = []
    monkeypatch.setattr(power_rabi, "AmplitudeRabiProgram", lambda: program)

    def run(sweep, folder, name):
        ran.append(sweep)
        return Path("data"), object()

    monkeypatch.setattr(power_rabi, "run_and_save_sweep", run)

    operation = bare_operation(power_rabi.PowerRabi, PlatformTypes.QICK)

    assert operation._measure_qick() == Path("data")
    assert ran == [program]


def test_dummy_build_sweep_can_be_nested():
    operation = bare_operation(power_rabi.PowerRabi, PlatformTypes.DUMMY)
    operation.start_gain = MutableParameter(0.0)
    operation.end_gain = MutableParameter(1.0)
    operation.steps_gain = MutableParameter(5)

    records = list(sweep_parameter("flux", [0.0, 1.0]) @ operation.build_sweep())

    assert len(records) == 2 * 5
    assert {"flux", "gains", "signal"} <= set(records[0])


def test_opx_build_sweep_runs_read_only_window_check_first(monkeypatch):
    calls = []
    monkeypatch.setattr(pi_spec, "opx_check_qubit_window", lambda params, path: calls.append(("check", path)))
    monkeypatch.setattr(pi_spec, "build_pi_spec_sweep", lambda: calls.append("build") or "sweep")

    operation = bare_operation(pi_spec.PiSpectroscopy, PlatformTypes.OPX)
    operation.params = object()

    assert operation.build_sweep() == "sweep"
    assert calls == [("check", "scripts.qubit_tuneup.qubit_spec_range"), "build"]


def test_opx_build_sweep_propagates_window_check_failure(monkeypatch):
    def out_of_range(params, path):
        raise ValueError("IF out of range")

    monkeypatch.setattr(pi_spec, "opx_check_qubit_window", out_of_range)
    monkeypatch.setattr(pi_spec, "build_pi_spec_sweep", fail_if_run)

    operation = bare_operation(pi_spec.PiSpectroscopy, PlatformTypes.OPX)
    operation.params = object()

    with pytest.raises(ValueError, match="IF out of range"):
        operation.build_sweep()


def test_t1_qick_build_sweep_does_not_set_n_echoes(monkeypatch):
    def no_n_echoes(params):
        raise AssertionError("build_sweep() must not touch n_echoes")

    monkeypatch.setattr(t1, "T1Program", lambda: "t1 program")
    monkeypatch.setattr(t1, "NEchos", no_n_echoes)

    operation = bare_operation(t1.T1Operation, PlatformTypes.QICK)

    assert operation.build_sweep() == "t1 program"


def test_ro_cal_qick_build_sweep_returns_ground_and_excited_without_changing_reps(monkeypatch):
    monkeypatch.setattr(ro_cal, "SingleShotGroundProgram", lambda: "ground")
    monkeypatch.setattr(ro_cal, "SingleShotExcitedProgram", lambda: "excited")
    monkeypatch.setattr(ro_cal, "run_and_save_sweep", fail_if_run)

    operation = bare_operation(ro_cal.ReadoutCalibration, PlatformTypes.QICK)
    operation.repetitions = MutableParameter(1000)

    assert operation.build_sweep() == ("ground", "excited")
    assert operation.repetitions() == 1000
