"""Operations build their sweep with ``.sweep`` (without running it), and ``measure()`` runs that sweep
with the runner set by ``configure_protocols``. DUMMY platform only."""

from __future__ import annotations

from pathlib import Path

import pytest

from labcore.measurement import Sweep, sweep_parameter
from labcore.protocols import base as labcore_base
from labcore.protocols.base import PlatformTypes

from cqedtoolbox.protocols.operations.single_qubit import power_rabi, res_spec_after_pi, ro_cal


class MutableParameter:
    def __init__(self, value):
        self.value = value

    def __call__(self, value=None):
        if value is None:
            return self.value
        self.value = value
        return value


def bare_operation(cls, name=None):
    """DUMMY operation instance without __init__ (no parameter manager needed)."""
    operation = object.__new__(cls)
    operation.name = name or cls.__name__
    operation.platform_type = PlatformTypes.DUMMY
    operation.data_loc = None
    operation.repetitions = MutableParameter(10)
    return operation


def dummy_power_rabi(name=None):
    operation = bare_operation(power_rabi.PowerRabi, name)
    operation.start_gain = MutableParameter(0.0)
    operation.end_gain = MutableParameter(1.0)
    operation.steps_gain = MutableParameter(5)
    return operation


@pytest.fixture
def runs(monkeypatch):
    """Replace the configured runner with one that records what it was asked to run."""
    calls = []

    def runner(sweep, data_dir, name):
        calls.append((sweep, data_dir, name))
        return Path(data_dir) / name

    monkeypatch.setattr(labcore_base, "RUNNER_FUNCTION", runner)
    monkeypatch.setattr(labcore_base, "DATADIR", "data")
    return calls


def test_sweep_is_built_without_running(runs):
    operation = dummy_power_rabi()

    assert isinstance(operation.sweep, Sweep)
    assert runs == []


def test_sweep_can_be_nested():
    operation = dummy_power_rabi()

    records = list(sweep_parameter("flux", [0.0, 1.0]) @ operation.sweep)

    assert len(records) == 2 * 5
    assert {"flux", "gains", "signal"} <= set(records[0])


def test_measure_runs_the_sweep_with_the_configured_runner(runs):
    operation = dummy_power_rabi()

    loc = operation.measure()

    assert len(runs) == 1
    sweep, data_dir, name = runs[0]
    assert isinstance(sweep, Sweep)
    assert (data_dir, name) == ("data", "PowerRabi")
    assert loc == operation.data_loc == Path("data/PowerRabi")


def test_measure_saves_under_custom_name(runs):
    operation = dummy_power_rabi(name="q1_rabi")

    operation.measure()

    assert runs[0][2] == "q1_rabi"


def test_readout_calibration_saves_ground_and_excited(runs):
    operation = bare_operation(ro_cal.ReadoutCalibration, name="q1_ro")

    loc = operation.measure()

    assert [name for _, _, name in runs] == ["q1_ro_ground", "q1_ro_excited"]
    assert operation.data_loc_ground == loc == operation.data_loc == Path("data/q1_ro_ground")
    assert operation.data_loc_excited == Path("data/q1_ro_excited")


def test_resonator_spec_after_pi_saves_before_and_after(runs):
    operation = bare_operation(res_spec_after_pi.ResonatorSpectroscopyAfterPi)
    operation.start_freq = MutableParameter(7.0e9)
    operation.end_freq = MutableParameter(7.1e9)
    operation.steps = MutableParameter(11)

    loc = operation.measure()

    assert [name for _, _, name in runs] == [
        "ResonatorSpectroscopyAfterPi_before",
        "ResonatorSpectroscopyAfterPi_after",
    ]
    assert operation.data_loc_before == loc == Path("data/ResonatorSpectroscopyAfterPi_before")
    assert operation.data_loc_after == Path("data/ResonatorSpectroscopyAfterPi_after")
