"""Runner for CQEDToolbox protocols.

labcore's ``ProtocolOperation.measure()`` runs ``self.sweep`` with the runner set by labcore's
``configure_protocols`` and saves it under ``self.name``. Importing ``cqedtoolbox.protocols`` makes
``run_measurement_runner`` labcore's default runner and ``setup_measurements.DATADIR`` its default data
folder, so labcore's ``configure_protocols`` only needs the platform::

    from labcore.protocols import configure_protocols

    configure_protocols("OPX")

A runner or data folder passed to ``configure_protocols`` still wins, also when it was set before
``cqedtoolbox.protocols`` was first imported: only labcore's untouched defaults are replaced.

On QICK and OPX, ``run_measurement_runner`` saves with ``run_measurement``, so protocol data gets the same
metadata as other measurements (parameters, instrument snapshots, python environment, commit hash). Some OPX
loaders read saved parameters back (e.g. ``active.qubit`` and LOs), so OPX protocols need it. On DUMMY it
saves with plain ``run_and_save_sweep``, so dummy runs don't need instrument clients or parameters set.
"""

from __future__ import annotations

from pathlib import Path

from labcore.measurement import Sweep
from labcore.measurement.storage import run_and_save_sweep
from labcore.protocols import base as _labcore_base
from labcore.protocols.base import PlatformTypes

from cqedtoolbox.setup_measurements import DATADIR, run_measurement


def run_measurement_runner(sweep: Sweep, data_dir: str | Path, name: str) -> Path:
    """Protocol runner: ``run_measurement`` on QICK and OPX, plain ``run_and_save_sweep`` on DUMMY.

    Has labcore's runner signature, ``runner(sweep, data_dir, name) -> Path``. ``run_measurement`` needs
    ``options.instrument_clients`` and ``options.parameters`` to be set, and commits the working directory
    if that is a git repo.
    """
    if _labcore_base.PLATFORMTYPE == PlatformTypes.DUMMY:
        data_location, _ = run_and_save_sweep(sweep, str(data_dir), name)
    else:
        data_location, _ = run_measurement(sweep=sweep, name=name, data_dir=data_dir)
    return Path(data_location)


def _install_defaults() -> None:
    """Make ``run_measurement_runner`` and ``setup_measurements.DATADIR`` labcore's defaults.

    Runs when this module is imported. Only replaces labcore's untouched defaults, so a runner or data
    folder already set with ``configure_protocols`` is kept.
    """
    _labcore_base.RUNNER_FUNCTION = run_measurement_runner
    _labcore_base.DATADIR = DATADIR


_install_defaults()
