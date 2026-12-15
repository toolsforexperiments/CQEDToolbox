"""
How protocol data is saved
    Every operation's ``measure()`` (from labcore's ``ProtocolOperation``) runs ``self.sweep`` through
    labcore's protocol runner. Importing ``cqedtoolbox.protocols`` sets that runner to
    ``run_measurement_runner`` (see ``cqedtoolbox.protocols.runner``):

    * QICK and OPX save with ``setup_measurements.run_measurement``, which adds the parameter snapshot
      (``options.parameters``), one snapshot per instrument client, ``python_environment``,
      ``current_commit`` and ``save_action_kwargs=True``. It raises before the sweep runs if
      ``options.instrument_clients`` or ``options.parameters`` is not set.
    * DUMMY saves with plain ``run_and_save_sweep``: data only, so dummy runs need no instrument
      clients or parameters.

    OPX operations get their sweep from the ``build_*_sweep`` helpers in
    ``measurement_lib/opx/advanced/qubit_tuneup.py``, which only build the sweep (the matching
    ``measure_*`` functions call them and then ``run_measurement``), so OPX data is saved under the
    operation's ``name`` like every other platform.

    Data goes to labcore's ``DATADIR``, which defaults to ``setup_measurements.DATADIR``
    (``os.getcwd()/data``, evaluated when ``setup_measurements`` is imported).

TODO: Open issues with saving
    * The saved parameter snapshot comes from the global ``options.parameters``, not from the
      ``params`` the operation was built with; nothing checks that they are the same.
    * DUMMY data carries no metadata.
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
