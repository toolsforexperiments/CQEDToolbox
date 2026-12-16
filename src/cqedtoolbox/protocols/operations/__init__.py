"""
How protocol data is saved
    Every operation's ``measure()`` (from labcore's ``ProtocolOperation``) runs ``self.sweep`` through
    labcore's protocol runner. Neither importing ``cqedtoolbox.protocols`` nor importing
    ``cqedtoolbox.setup_measurements`` sets that runner: set ``setup_measurements.options.platform``
    (it defaults to ``None``) and then call ``setup_measurements.setup_protocols()`` yourself, before
    creating any operation. It calls labcore's ``configure_protocols`` with ``options.platform`` and
    ``setup_measurements.DATADIR`` as the data folder, and, on QICK and OPX, a runner that saves with
    ``setup_measurements.run_measurement``.

    * On QICK and OPX data is saved with ``run_measurement``, which adds the parameter snapshot
      (``options.parameters``), one snapshot per instrument client, ``python_environment``,
      ``current_commit`` and ``save_action_kwargs=True``. It raises before the sweep runs if
      ``options.instrument_clients`` or ``options.parameters`` is not set.
    * On DUMMY no runner is passed, so labcore's default runner (``run_and_save_sweep``) saves the
      data to ``DATADIR`` without those snapshots, and ``options.instrument_clients`` and
      ``options.parameters`` need not be set. If a runner was set earlier in the session (for example
      by calling ``setup_protocols()`` on another platform first), labcore keeps that runner instead.
    * To change the platform after ``setup_protocols()`` has run, call labcore's
      ``configure_protocols(platform)``; the runner and data folder set by ``setup_protocols()`` stay.

    OPX operations get their sweep from the ``*_opx_sweep`` helpers in
    ``measurement_lib/opx/advanced/opx_sweeps.py``, which only build the sweep (the matching
    ``measure_*`` functions in ``qubit_tuneup.py`` call them and then ``run_measurement``), so OPX
    data is saved under the operation's ``name`` like every other platform. The helpers read their
    settings from the parameter manager in ``setup_measurements.options.parameters``.

    Data goes to ``setup_measurements.DATADIR`` (``os.getcwd()/data``, evaluated when
    ``setup_measurements`` is imported); ``run_measurement`` always saves there.

TODO: Open issues with saving
    * The saved parameter snapshot comes from the global ``options.parameters``, not from the
      ``params`` the operation was built with; nothing checks that they are the same.
    * The data folder is fixed by the cwd at import time, not at measurement time.
"""
from enum import Enum

from cqedtoolbox.fitfuncs.resonators import (
    HangerResponseBruno,
    ReflectionResponse,
    TransmissionResponse,
)


class ResonatorGeometry(Enum):
    HANGER = "hanger"
    REFLECTION = "reflection"
    TRANSMISSION = "transmission"

    @property
    def fit_cls(self):
        if self is ResonatorGeometry.HANGER:
            return HangerResponseBruno
        if self is ResonatorGeometry.REFLECTION:
            return ReflectionResponse
        return TransmissionResponse


from cqedtoolbox.protocols.operations.single_qubit.res_spec import ResonatorSpectroscopy
from cqedtoolbox.protocols.operations.single_qubit.res_spec_vs_gain import ResonatorSpectroscopyVsGain
from cqedtoolbox.protocols.operations.fluxonium.res_spec_vs_flux import ResonatorSpectroscopyVsFlux
from cqedtoolbox.protocols.operations.single_qubit.res_spec_after_pi import ResonatorSpectroscopyAfterPi
from cqedtoolbox.protocols.operations.single_qubit.pi_spec import PiSpectroscopy
from cqedtoolbox.protocols.operations.single_qubit.power_rabi import PowerRabi
from cqedtoolbox.protocols.operations.single_qubit.ro_cal import ReadoutCalibration
from cqedtoolbox.protocols.operations.single_qubit.sat_spec import SaturationSpectroscopy
from cqedtoolbox.protocols.operations.single_qubit.t1 import T1Operation
from cqedtoolbox.protocols.operations.single_qubit.t2e import T2EOperation
from cqedtoolbox.protocols.operations.single_qubit.t2r import T2ROperation
