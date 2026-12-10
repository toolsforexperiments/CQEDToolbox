"""
TODO: Save measurement metadata for QICK and DUMMY protocol runs.
    Current state:
    * QICK and DUMMY operations save with ``run_and_save_sweep(sweep, "data", self.file_name())``.
      This writes only the data: no parameter snapshot, no instrument snapshots,
      no python environment, no git commit hash.
    * OPX operations go through ``measurement_lib/opx/advanced/qubit_tuneup.py``, which calls
      ``setup_measurements.run_measurement``. That wrapper adds all of the metadata above
      (``parameters``, one snapshot per instrument client, ``python_environment``,
      ``current_commit``, ``save_action_kwargs=True``) and then calls ``run_and_save_sweep``.
      Those helpers also use their own hardcoded names (e.g. ``f"{qn}_power_rabi"``), so
      ``execute(name=...)`` / ``data_name`` don't apply to OPX data yet.
    So the same protocol produces data with different metadata (and naming) depending on the
    platform.

    Why ``run_measurement`` can't just be swapped in for QICK/DUMMY:
    * It raises unless the globals ``setup_measurements.options.instrument_clients`` and
      ``options.parameters`` are set. Protocol operations don't use those globals: they get
      ``params`` passed to their constructor, so a protocol can run fine and then crash at
      save time.
    * It auto-commits: ``commit_changes_in_repo(Path.cwd())`` runs ``git add -A`` and commits
      everything in the working directory if it is a git repo. Doing that on every protocol
      step (and every retry) is a real side effect that needs a decision first.
    * It saves to ``setup_measurements.DATADIR``, which is ``os.getcwd()/data`` evaluated at
      import time, while QICK/DUMMY use ``"data"`` relative to the cwd at run time. These only
      agree if the cwd doesn't change between import and measurement.

    Possible approach: keep ``run_and_save_sweep`` as the single saving call, and pass the
    metadata to it as ``extra_saving_items`` built from what the operation already has:
    ``parameters=self.params.toParamDict``, ``python_environment=get_environment_packages()``,
    instrument snapshots only when clients are configured (warn instead of raise otherwise),
    and the git hash without committing (or behind an explicit opt-in). ``run_measurement``
    could then be rebuilt on the same helper so both paths save the same metadata.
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
