"""run_measurement_runner as labcore's default protocol runner, on DUMMY."""

from __future__ import annotations

from pathlib import Path

import pytest

from labcore.protocols import base as labcore_base
from labcore.protocols import configure_protocols

from cqedtoolbox import setup_measurements
from cqedtoolbox.protocols import runner


@pytest.fixture(autouse=True)
def restore_labcore_settings(monkeypatch):
    # monkeypatch puts these back after each test, since these tests change them
    for name in ("PLATFORMTYPE", "RUNNER_FUNCTION", "DATADIR"):
        monkeypatch.setattr(labcore_base, name, getattr(labcore_base, name))


def test_import_installs_defaults_for_configure_protocols():
    configure_protocols("DUMMY")

    assert labcore_base.RUNNER_FUNCTION is runner.run_measurement_runner
    assert labcore_base.DATADIR == setup_measurements.DATADIR


def test_install_keeps_runner_and_folder_set_before_import():
    def other(sweep, data_dir, name):
        return Path(data_dir)

    configure_protocols("DUMMY", runner=other, data_dir="elsewhere")
    runner._install_defaults()

    assert labcore_base.RUNNER_FUNCTION is other
    assert labcore_base.DATADIR == "elsewhere"


def test_install_replaces_labcore_defaults():
    labcore_base.RUNNER_FUNCTION = runner._LABCORE_DEFAULT_RUNNER
    labcore_base.DATADIR = runner._LABCORE_DEFAULT_DATADIR

    runner._install_defaults()

    assert labcore_base.RUNNER_FUNCTION is runner.run_measurement_runner
    assert labcore_base.DATADIR == setup_measurements.DATADIR


def test_dummy_saves_without_run_measurement(monkeypatch):
    saved = []

    def fake_run_and_save(sweep, data_dir, name):
        saved.append((sweep, data_dir, name))
        return "loc", None

    def no_run_measurement(**kwargs):
        raise AssertionError("DUMMY must not use run_measurement")

    monkeypatch.setattr(runner, "run_and_save_sweep", fake_run_and_save)
    monkeypatch.setattr(runner, "run_measurement", no_run_measurement)
    configure_protocols("DUMMY")

    assert runner.run_measurement_runner("sweep", "data", "q1_t1") == Path("loc")
    assert saved == [("sweep", "data", "q1_t1")]
