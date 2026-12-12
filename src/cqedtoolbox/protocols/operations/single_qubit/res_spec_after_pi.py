import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.switch_backend("agg")

from labcore.analysis import DatasetAnalysis
from labcore.measurement.storage import run_and_save_sweep
from labcore.measurement.sweep import sweep_parameter
from labcore.measurement.record import record_as
from labcore.data.datadict_storage import datadict_from_hdf5, load_as_xr

from labcore.protocols.base import (ProtocolOperation, OperationStatus, serialize_fit_params,
                                    CorrectionParameter, CheckResult, EvaluateResult)
from cqedtoolbox.protocols.operations import ResonatorGeometry
from cqedtoolbox.protocols.parameters import (
    Repetition,
    ResonatorSpecSteps,
    StartReadoutFrequency,
    EndReadoutFrequency,
    ReadoutGain,
    ReadoutLength,
    Chi,
    QubitGain,
    nestedAttributeFromString,
    opx_check_readout_window,
)
from cqedtoolbox.measurement_lib.opx.advanced.qubit_tuneup import (
    measure_pulse_resonator_spec_after_pi_pulse, build_pulse_resonator_spec_after_pi_pulse_sweep,
)
from cqedtoolbox.measurement_lib.qick.single_transmon_v2 import FreqSweepProgram, ResProbeProgram

from cqedtoolbox.protocols.operations.single_qubit.res_spec import (
    ResonatorSpectroscopy,
    SyntheticHangerResonatorData,
    f0_fit_problems,
    fit_reliability_problem,
)


logger = logging.getLogger(__name__)

_EXCLUDED_FIT_PARAMS = {"transmission_slope", "phase_slope", "phase_offset"}


@dataclass
class ResSpecAfterPiSNRThreshold(CorrectionParameter):
    name: str = field(default="res_spec_after_pi_snr_threshold", init=False)
    description: str = field(default="Minimum SNR for a successful resonator fit", init=False)

    def _qick_getter(self):
        return self.params.corrections.res_spec_after_pi.snr()

    def _qick_setter(self, value):
        self.params.corrections.res_spec_after_pi.snr(value)

    def _dummy_getter(self):
        return self.params.corrections.res_spec_after_pi.snr()

    def _dummy_setter(self, value):
        self.params.corrections.res_spec_after_pi.snr(value)
        
    def _opx_getter(self):
        return self.params.corrections.res_spec_after_pi.snr()

    def _opx_setter(self, value):
        self.params.corrections.res_spec_after_pi.snr(value)


@dataclass
class ResSpecAfterPiMaxFitParamError(CorrectionParameter):
    name: str = field(default="res_spec_after_pi_max_fit_param_error", init=False)
    description: str = field(default="Max allowed fractional fit parameter error (e.g. 1.0 = 100%)", init=False)

    def _qick_getter(self):
        return self.params.corrections.res_spec_after_pi.max_fit_param_error()

    def _qick_setter(self, value):
        self.params.corrections.res_spec_after_pi.max_fit_param_error(value)

    def _dummy_getter(self):
        return self.params.corrections.res_spec_after_pi.max_fit_param_error()

    def _dummy_setter(self, value):
        self.params.corrections.res_spec_after_pi.max_fit_param_error(value)
        
    def _opx_getter(self):
        return self.params.corrections.res_spec_after_pi.max_fit_param_error()

    def _opx_setter(self, value):
        self.params.corrections.res_spec_after_pi.max_fit_param_error(value)


@dataclass
class DetuningThreshold(CorrectionParameter):
    name: str = field(default="res_spec_after_pi_detuning_threshold", init=False)
    description: str = field(default="Minimum Chi to consider the dispersive shift valid (MHz)", init=False)

    def _qick_getter(self):
        return self.params.corrections.res_spec_after_pi.detuning_threshold()

    def _qick_setter(self, value):
        self.params.corrections.res_spec_after_pi.detuning_threshold(value)

    def _dummy_getter(self):
        return self.params.corrections.res_spec_after_pi.detuning_threshold()

    def _dummy_setter(self, value):
        self.params.corrections.res_spec_after_pi.detuning_threshold(value)
        
    def _opx_getter(self):
        return self.params.corrections.res_spec_after_pi.detuning_threshold()

    def _opx_setter(self, value):
        self.params.corrections.res_spec_after_pi.detuning_threshold(value)


class ResonatorSpectroscopyAfterPi(ProtocolOperation):
    def __init__(self, params, geometry: ResonatorGeometry | str, name: str | None = None):
        super().__init__(name=name)
        self.params = params

        if isinstance(geometry, str):
            try:
                geometry = ResonatorGeometry(geometry.lower())
            except ValueError as err:
                valid = ", ".join(g.value for g in ResonatorGeometry)
                raise ValueError(
                    f"Unsupported resonator geometry '{geometry}'. Expected one of: {valid}"
                ) from err

        self.geometry = geometry
        self._fit_cls = geometry.fit_cls

        self._register_inputs(
            repetitions=Repetition(params),
            steps=ResonatorSpecSteps(params),
            start_freq=StartReadoutFrequency(params),
            end_freq=EndReadoutFrequency(params),
            readout_gain=ReadoutGain(params),
            readout_length=ReadoutLength(params),
            qubit_gain=QubitGain(params),
        )
        self._register_outputs(
            chi=Chi(params)
        )

        self._register_correction_params(
            snr_threshold=ResSpecAfterPiSNRThreshold(params),
            max_fit_param_error=ResSpecAfterPiMaxFitParamError(params),
            detuning_threshold=DetuningThreshold(params),
        )

        self._register_check("quality_check_before", self._check_quality_before, None)
        self._register_check("quality_check_after", self._check_quality_after, None)
        self._register_check("fit_in_range_before", self._check_fit_in_range_before, None)
        self._register_check("fit_in_range_after", self._check_fit_in_range_after, None)
        self._register_check("detuning_check", self._check_detuning, None)
        self._register_success_update(self.chi, lambda: self.measured_chi)

        # Data for before measurement
        self.data_loc_before: Path | None = None
        self.independents_before = {"frequencies": []}
        self.dependents_before = {"signal": []}
        self.unwind_signal_before = None
        self.magnitude_before = None
        self.fit_result_before = None
        self.snr_before = None
        self.fit_problem_before = None
        self.f0_before = None

        # Data for after measurement
        self.data_loc_after: Path | None = None
        self.independents_after = {"frequencies": []}
        self.dependents_after = {"signal": []}
        self.unwind_signal_after = None
        self.magnitude_after = None
        self.fit_result_after = None
        self.snr_after = None
        self.fit_problem_after = None
        self.f0_after = None

        # Dispersive-shift value
        self.measured_chi = None

    _SIM_CHI = 2.0  # MHz dispersive shift between ground and excited state

    def _build_sweep_dummy(self):
        """Synthetic resonator sweeps, returned as a tuple ``(before, after)`` the pi pulse.

        Returns the sweeps without running or saving them (see ``build_sweep``). ``measure()`` saves them as
        two datasets, ``<name>_before`` and ``<name>_after``.
        """
        from cqedtoolbox.protocols.operations.single_qubit.res_spec import ResonatorSpectroscopy as _RS
        frequencies = np.linspace(self.start_freq(), self.end_freq(), int(self.steps()))

        gen_before = SyntheticHangerResonatorData(
            f0=_RS._SIM_F0, Qi=_RS._SIM_QI, Qc=_RS._SIM_QC,
            A=_RS._SIM_A, phi=_RS._SIM_PHI, noise_amp=_RS._SIM_NOISE_AMP
        )
        # signal_before = gen_before.generate(frequencies)
        sweep_before = sweep_parameter("frequencies", frequencies, record_as(gen_before.generate, "signal"))

        gen_after = SyntheticHangerResonatorData(
            f0=_RS._SIM_F0 + self._SIM_CHI, Qi=_RS._SIM_QI, Qc=_RS._SIM_QC,
            A=_RS._SIM_A, phi=_RS._SIM_PHI, noise_amp=_RS._SIM_NOISE_AMP
        )
        # signal_after = gen_after.generate(frequencies)
        sweep_after = sweep_parameter("frequencies", frequencies, record_as(gen_after.generate, "signal"))

        return sweep_before, sweep_after

    def _build_sweep_qick(self):
        """QICK resonator programs, returned as a tuple ``(before, after)`` the pi pulse.

        Returns the sweeps without running or saving them (see ``build_sweep``). ``measure()`` saves them as
        two datasets, ``<name>_before`` and ``<name>_after``.
        """
        return FreqSweepProgram(), ResProbeProgram()

    def _build_sweep_opx(self):
        """OPX resonator spectroscopy before and after a pi pulse, in one dataset.

        Returns the sweep without running or saving it (see ``build_sweep``). Raises if the readout window
        does not fit the allowed IF range (read-only check).
        """
        opx_check_readout_window(self.params)
        return build_pulse_resonator_spec_after_pi_pulse_sweep()

    def _measure_dummy(self) -> Path:
        logger.info("Starting dummy resonator spectroscopy before/after pi measurement")
        sweep_before, sweep_after = self._build_sweep_dummy()
        loc_before, _ = run_and_save_sweep(sweep_before, "data", f"{self.name}_before")
        loc_after, _ = run_and_save_sweep(sweep_after, "data", f"{self.name}_after")

        self.data_loc_before = loc_before
        self.data_loc_after = loc_after
        logger.info("Dummy measurement complete")
        return loc_before

    def _load_data_dummy(self):
        path_before = self.data_loc_before / "data.ddh5"
        if not path_before.exists():
            raise FileNotFoundError(f"File {path_before} does not exist")
        data_before = datadict_from_hdf5(path_before)
        self.independents_before["frequencies"] = data_before["frequencies"]["values"]
        self.dependents_before["signal"] = data_before["signal"]["values"]

        path_after = self.data_loc_after / "data.ddh5"
        if not path_after.exists():
            raise FileNotFoundError(f"File {path_after} does not exist")
        data_after = datadict_from_hdf5(path_after)
        self.independents_after["frequencies"] = data_after["frequencies"]["values"]
        self.dependents_after["signal"] = data_after["signal"]["values"]

    def _measure_qick(self) -> Path:
        logger.info("Starting qick resonator spectroscopy before/after pi measurement")

        sweep_before, sweep_after = self._build_sweep_qick()

        # Measure before pi
        logger.debug("Sweep created for before pi, running measurement")
        loc_before, da_before = run_and_save_sweep(sweep_before, "data", f"{self.name}_before")
        logger.info("Before pi measurement complete at %s", loc_before)

        # Measure after pi
        logger.debug("Sweep created for after pi, running measurement")
        loc_after, da_after = run_and_save_sweep(sweep_after, "data", f"{self.name}_after")
        logger.info("After pi measurement complete at %s", loc_after)

        self.data_loc_before = loc_before
        self.data_loc_after = loc_after

        # Return the "before" location as the primary data_loc for compatibility
        return loc_before

    def _measure_opx(self) -> Path:
        logger.info("Starting opx resonator spectroscopy before/after pi measurement")
        opx_check_readout_window(self.params)
        loc = measure_pulse_resonator_spec_after_pi_pulse()
        self.data_loc_before = loc
        self.data_loc_after = loc
        logger.info("Measurement complete")
        return loc

    def _load_data_qick(self):
        # Load before data
        path_before = self.data_loc_before / "data.ddh5"
        if not path_before.exists():
            raise FileNotFoundError(f"File {path_before} does not exist")
        data_before = datadict_from_hdf5(path_before)

        self.independents_before["frequencies"] = data_before["freq"]["values"]
        self.dependents_before["signal"] = data_before["signal"]["values"]

        # Load after data
        path_after = self.data_loc_after / "data.ddh5"
        if not path_after.exists():
            raise FileNotFoundError(f"File {path_after} does not exist")
        data_after = datadict_from_hdf5(path_after)

        self.independents_after["frequencies"] = data_after["freq"]["values"]
        self.dependents_after["signal"] = data_after["signal"]["values"]

    def _load_data_opx(self):
        data = load_as_xr(self.data_loc).mean("repetition")
        # Use the LO saved with the data, not the live one: it may have moved since the measurement.
        saved = DatasetAnalysis(self.data_loc, self.name)
        q = saved.load_saved_parameter("active.qubit")
        lo = saved.load_saved_parameter(f"{q}.readout.LO")

        before = data.sel(setting=1)
        self.independents_before["frequencies"] = before["ssb_frequency"].values + lo
        self.dependents_before["signal"] = before["signal_Re"].values + 1j * before["signal_Im"].values

        after = data.sel(setting=2)
        self.independents_after["frequencies"] = after["ssb_frequency"].values + lo
        self.dependents_after["signal"] = after["signal_Re"].values + 1j * after["signal_Im"].values

    def _analyze_default(self):
        # Analyze before measurement
        with DatasetAnalysis(self.data_loc_before, f"{self.name}_before") as ds:
            ret_before = ResonatorSpectroscopy.add_mag_and_unwind_and_fit(
                self.independents_before["frequencies"],
                self.dependents_before["signal"],
                self._fit_cls,
                "Resonator Spectroscopy Before Pi"
            )

            self.unwind_signal_before = ret_before.signal_unwind
            self.magnitude_before = ret_before.magnitude
            self.fit_result_before = ret_before.fit_result
            self.snr_before = ret_before.snr
            self.fit_problem_before = fit_reliability_problem(ret_before)

            self.f0_before = self.fit_result_before.params["f_0"].value

            ds.add(
                fit_curve=ret_before.fit_curve,
                fit_result=self.fit_result_before,
                params=serialize_fit_params(self.fit_result_before.params),
                snr=float(self.snr_before)
            )
            ds.add_figure(f"{self.name}_before", fig=ret_before.fig)

            image_path_before = ds._new_file_path(ds.savefolders[1], f"{self.name}_before", suffix="png")
            self.figure_paths.append(image_path_before)

        # Analyze after measurement
        with DatasetAnalysis(self.data_loc_after, f"{self.name}_after") as ds:
            ret_after = ResonatorSpectroscopy.add_mag_and_unwind_and_fit(
                self.independents_after["frequencies"],
                self.dependents_after["signal"],
                self._fit_cls,
                "Resonator Spectroscopy After Pi"
            )

            self.unwind_signal_after = ret_after.signal_unwind
            self.magnitude_after = ret_after.magnitude
            self.fit_result_after = ret_after.fit_result
            self.snr_after = ret_after.snr
            self.fit_problem_after = fit_reliability_problem(ret_after)

            self.f0_after = self.fit_result_after.params["f_0"].value

            ds.add(
                fit_curve=ret_after.fit_curve,
                fit_result=self.fit_result_after,
                params=serialize_fit_params(self.fit_result_after.params),
                snr=float(self.snr_after)
            )
            ds.add_figure(f"{self.name}_after", fig=ret_after.fig)

            image_path_after = ds._new_file_path(ds.savefolders[1], f"{self.name}_after", suffix="png")
            self.figure_paths.append(image_path_after)

        # Calculate chi
        self.measured_chi = self.f0_before - self.f0_after

        # Create combined plot
        with DatasetAnalysis(self.data_loc_before, f"{self.name}_combined") as ds:
            fig_combined, ax_combined = plt.subplots()
            ax_combined.set_title(f"Resonator Spec Before/After Pi (χ = {self.measured_chi:.3f} MHz)")
            ax_combined.set_xlabel("Frequency (MHz)")
            ax_combined.set_ylabel("Signal Magnitude (A.U.)")

            ax_combined.plot(
                self.independents_before["frequencies"],
                np.abs(self.unwind_signal_before),
                label="Before Pi",
                alpha=0.7
            )
            ax_combined.plot(
                self.independents_before["frequencies"],
                np.abs(self.fit_result_before.eval()),
                label="Before Pi Fit",
                linestyle="--"
            )
            ax_combined.plot(
                self.independents_after["frequencies"],
                np.abs(self.unwind_signal_after),
                label="After Pi",
                alpha=0.7
            )
            ax_combined.plot(
                self.independents_after["frequencies"],
                np.abs(self.fit_result_after.eval()),
                label="After Pi Fit",
                linestyle="--"
            )
            ax_combined.legend()

            ds.add_figure(f"{self.name}_combined", fig=fig_combined)

            image_path_combined = ds._new_file_path(ds.savefolders[1], f"{self.name}_combined", suffix="png")
            self.figure_paths.append(image_path_combined)

    def _check_fit_quality(self, snr, fit_result, freqs, check_name, fit_problem=None) -> CheckResult:
        threshold = self.snr_threshold()
        snr_passed = snr >= threshold

        problems = f0_fit_problems(fit_result, freqs, self.max_fit_param_error())
        passed = snr_passed and not problems and fit_problem is None
        parts = [f"SNR={snr:.3f} (threshold={threshold:.3f})"]
        parts.extend(problems)
        if fit_problem:
            parts.append(fit_problem)
        return CheckResult(check_name, passed, "; ".join(parts))

    def _check_quality_before(self) -> CheckResult:
        return self._check_fit_quality(self.snr_before, self.fit_result_before,
                                       self.independents_before["frequencies"], "quality_check_before",
                                       self.fit_problem_before)

    def _check_quality_after(self) -> CheckResult:
        return self._check_fit_quality(self.snr_after, self.fit_result_after,
                                       self.independents_after["frequencies"], "quality_check_after",
                                       self.fit_problem_after)

    def _check_fit_in_range(self, freqs, fit_result, check_name) -> CheckResult:
        freqs = np.asarray(freqs, dtype=float)
        f0 = fit_result.params["f_0"].value
        fmin = float(np.min(freqs))
        fmax = float(np.max(freqs))
        passed = fmin <= f0 <= fmax
        return CheckResult(check_name, passed, f"f_0={f0:.6g}, sweep=[{fmin:.6g}, {fmax:.6g}]")

    def _check_fit_in_range_before(self) -> CheckResult:
        return self._check_fit_in_range(
            self.independents_before["frequencies"],
            self.fit_result_before,
            "fit_in_range_before",
        )

    def _check_fit_in_range_after(self) -> CheckResult:
        return self._check_fit_in_range(
            self.independents_after["frequencies"],
            self.fit_result_after,
            "fit_in_range_after",
        )

    def _check_detuning(self) -> CheckResult:
        threshold = self.detuning_threshold()
        passed = abs(self.measured_chi) >= threshold
        return CheckResult(
            "detuning_check", passed,
            f"χ={self.measured_chi:.3f} MHz (abs={abs(self.measured_chi):.3f}, threshold={threshold:.3f}); "
            f"f_0 before={self.f0_before:.3f} MHz, f_0 after={self.f0_after:.3f} MHz"
        )

    def correct(self, result: EvaluateResult) -> EvaluateResult:
        # Pull figures before super() auto-appends the last one.
        # figure_paths order after analyze(): [0]=before, [1]=after, [2]=combined
        plot_before = self.figure_paths[0].resolve() if len(self.figure_paths) >= 1 else None
        plot_after  = self.figure_paths[1].resolve() if len(self.figure_paths) >= 2 else None
        plot_combined = self.figure_paths[2].resolve() if len(self.figure_paths) >= 3 else None
        self.figure_paths.clear()  # prevent auto-append

        header = (f"## Resonator Spectroscopy Before/After Pi\n"
                  f"Frequencies: {self.start_freq():.3f}–{self.end_freq():.3f} MHz\n"
                  f"Data Path Before: `{self.data_loc_before}`\n"
                  f"Data Path After: `{self.data_loc_after}`\n\n")
        self.report_output.extend([header, plot_combined])

        result = super().correct(result)  # adds check table; no auto-figure since list is empty
        
        # FIXME: units for qick and OPX need to be reconciled here
        self.report_output.append(
            f"**χ: {self.measured_chi:.3f} MHz** "
            f"(f_0 before: {self.f0_before:.3f} MHz, f_0 after: {self.f0_after:.3f} MHz)\n\n"
        )

        self.report_output.extend([
            f"**Before Pi Measurement (SNR: {self.snr_before:.3f}, f_0: {self.f0_before:.3f} MHz):**\n"
            f"```\n{str(self.fit_result_before.lmfit_result.fit_report())}\n```\n\n",
            plot_before,
            f"**After Pi Measurement (SNR: {self.snr_after:.3f}, f_0: {self.f0_after:.3f} MHz):**\n"
            f"```\n{str(self.fit_result_after.lmfit_result.fit_report())}\n```\n\n",
            plot_after,
        ])

        return result
