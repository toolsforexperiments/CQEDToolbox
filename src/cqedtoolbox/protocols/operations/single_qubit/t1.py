import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike
import matplotlib.pyplot as plt

plt.switch_backend("agg")

from labcore.analysis import DatasetAnalysis
from labcore.analysis.fitfuncs.generic import ExponentialDecay
from labcore.measurement.sweep import sweep_parameter
from labcore.measurement.record import record_as
from labcore.data.datadict_storage import datadict_from_hdf5, load_as_xr

from labcore.protocols.base import (
    ProtocolOperation, OperationStatus, serialize_fit_params,
    CorrectionParameter, CheckResult, Correction, EvaluateResult, PlatformTypes
)
from cqedtoolbox.protocols.parameters import (
    Repetition,
    T1Steps,
    QubitGain,
    ReadoutGain,
    ReadoutLength,
    T1,
    Delay,
    NEchos,
)
from cqedtoolbox.measurement_lib.opx.advanced.qubit_tuneup import measure_t1
from cqedtoolbox.measurement_lib.qick.single_transmon_v2 import T1Program
from cqedtoolbox.readout.qubit_readout import rotate_complex_qubit_data


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CorrectionParameter subclasses
# ---------------------------------------------------------------------------

@dataclass
class SNRMinThreshold(CorrectionParameter):
    name: str = field(default="t1_snr_min_threshold", init=False)
    description: str = field(default="Minimum SNR for a valid T1 fit component", init=False)

    def _qick_getter(self): return self.params.corrections.t1.snr_min()
    def _qick_setter(self, v): self.params.corrections.t1.snr_min(v)
    def _dummy_getter(self): return self.params.corrections.t1.snr_min()
    def _dummy_setter(self, v): self.params.corrections.t1.snr_min(v)
    def _opx_getter(self): return self.params.corrections.t1.snr_min()
    def _opx_setter(self, v): self.params.corrections.t1.snr_min(v)


@dataclass
class MaxFitParamError(CorrectionParameter):
    name: str = field(default="t1_max_fit_param_error", init=False)
    description: str = field(default="Maximum allowed fractional fit parameter error (e.g. 1.0 = 100%)", init=False)

    def _qick_getter(self): return self.params.corrections.t1.max_fit_param_error()
    def _qick_setter(self, v): self.params.corrections.t1.max_fit_param_error(v)
    def _dummy_getter(self): return self.params.corrections.t1.max_fit_param_error()
    def _dummy_setter(self, v): self.params.corrections.t1.max_fit_param_error(v)
    def _opx_getter(self): return self.params.corrections.t1.max_fit_param_error()
    def _opx_setter(self, v): self.params.corrections.t1.max_fit_param_error(v)


@dataclass
class DelayIncreaseFactor(CorrectionParameter):
    name: str = field(default="t1_delay_factor", init=False)
    description: str = field(default="Factor by which to increase delay between shots", init=False)

    def _qick_getter(self): return self.params.corrections.t1.delay_factor()
    def _qick_setter(self, v): self.params.corrections.t1.delay_factor(v)
    def _dummy_getter(self): return self.params.corrections.t1.delay_factor()
    def _dummy_setter(self, v): self.params.corrections.t1.delay_factor(v)
    def _opx_getter(self): return self.params.corrections.t1.delay_factor()
    def _opx_setter(self, v): self.params.corrections.t1.delay_factor(v)


@dataclass
class MaxDelayIncreases(CorrectionParameter):
    name: str = field(default="t1_max_delay_increases", init=False)
    description: str = field(default="Maximum number of delay increases to try", init=False)

    def _qick_getter(self): return int(self.params.corrections.t1.max_delay_increases())
    def _qick_setter(self, v): self.params.corrections.t1.max_delay_increases(v)
    def _dummy_getter(self): return int(self.params.corrections.t1.max_delay_increases())
    def _dummy_setter(self, v): self.params.corrections.t1.max_delay_increases(v)
    def _opx_getter(self): return int(self.params.corrections.t1.max_delay_increases())
    def _opx_setter(self, v): self.params.corrections.t1.max_delay_increases(v)


@dataclass
class AveragingIncreaseFactor(CorrectionParameter):
    name: str = field(default="t1_averaging_factor", init=False)
    description: str = field(default="Factor by which to increase repetitions", init=False)

    def _qick_getter(self): return self.params.corrections.t1.averaging_factor()
    def _qick_setter(self, v): self.params.corrections.t1.averaging_factor(v)
    def _dummy_getter(self): return self.params.corrections.t1.averaging_factor()
    def _dummy_setter(self, v): self.params.corrections.t1.averaging_factor(v)
    def _opx_getter(self): return self.params.corrections.t1.averaging_factor()
    def _opx_setter(self, v): self.params.corrections.t1.averaging_factor(v)


@dataclass
class MaxAveragingIncreases(CorrectionParameter):
    name: str = field(default="t1_max_averaging_increases", init=False)
    description: str = field(default="Maximum number of averaging increases to try", init=False)

    def _qick_getter(self): return int(self.params.corrections.t1.max_averaging_increases())
    def _qick_setter(self, v): self.params.corrections.t1.max_averaging_increases(v)
    def _dummy_getter(self): return int(self.params.corrections.t1.max_averaging_increases())
    def _dummy_setter(self, v): self.params.corrections.t1.max_averaging_increases(v)
    def _opx_getter(self): return int(self.params.corrections.t1.max_averaging_increases())
    def _opx_setter(self, v): self.params.corrections.t1.max_averaging_increases(v)


# ---------------------------------------------------------------------------
# Correction subclasses
# ---------------------------------------------------------------------------

class IncreaseDelayCorrection(Correction):
    name = "increase_delay"
    description = "Increase delay between shots"
    triggered_by = "quality_check"

    def __init__(self, delay_param, factor_param, max_increases_param):
        self.delay_param = delay_param
        self.factor_param = factor_param
        self.max_increases_param = max_increases_param
        self._original_delay: float | None = None
        self._count = 0
        self._last_change: str = ""

    def can_apply(self) -> bool:
        return self._count < int(self.max_increases_param())

    def apply(self) -> None:
        if self._original_delay is None:
            self._original_delay = self.delay_param()
        factor = self.factor_param()
        old = self.delay_param()
        new = self._original_delay * (factor ** (self._count + 1))
        self.delay_param(new)
        self._count += 1
        self._last_change = f"delay: {old} → {new}"

    def report_output(self) -> str:
        return self._last_change

    def reset(self) -> None:
        if self._original_delay is not None:
            self.delay_param(self._original_delay)
        self._count = 0


class IncreaseAveragingCorrection(Correction):
    name = "increase_averaging"
    description = "Increase number of repetitions and reset delay"
    triggered_by = "quality_check"

    def __init__(self, reps_param, delay_correction: IncreaseDelayCorrection,
                 factor_param, max_increases_param):
        self.reps_param = reps_param
        self.delay_correction = delay_correction
        self.factor_param = factor_param
        self.max_increases_param = max_increases_param
        self._original_reps: int | None = None
        self._count = 0
        self._last_change: str = ""

    def can_apply(self) -> bool:
        return self._count < int(self.max_increases_param())

    def apply(self) -> None:
        if self._original_reps is None:
            self._original_reps = int(self.reps_param())
        factor = self.factor_param()
        old = int(self.reps_param())
        new = int(self._original_reps * (factor ** (self._count + 1)))
        self.reps_param(new)
        self._count += 1
        self._last_change = f"reps: {old} → {new}"
        self.delay_correction.reset()

    def report_output(self) -> str:
        return self._last_change

    # TODO: Move correction restoration and terminal cleanup into labcore's
    # correction lifecycle, including cleanup when an attempt raises or is
    # interrupted (currently restore() only runs from correct()).
    def restore(self) -> None:
        if self._original_reps is not None:
            self.reps_param(self._original_reps)
        self._original_reps = None
        self._count = 0
        self._last_change = ""


# ---------------------------------------------------------------------------
# Synthetic data helper
# ---------------------------------------------------------------------------

@dataclass
class SyntheticT1Data:
    t1: float
    amp: complex
    offset: complex
    noise_amp: float
    repetitions: int

    def generate(self, delays: ArrayLike) -> ArrayLike:
        signal = self.amp * np.exp(-delays / self.t1) + self.offset
        noise_amp = self.noise_amp / np.sqrt(self.repetitions)
        return signal + noise_amp * (np.random.randn() + 1j * np.random.randn())


# ---------------------------------------------------------------------------
# Operation
# ---------------------------------------------------------------------------

class T1Operation(ProtocolOperation):
    """T1 (energy relaxation) measurement.

    WARNING — ``sweep`` on QICK does NOT set ``n_echoes``.
    The QICK program reads ``n_echoes`` from the configuration when the sweep RUNS. ``measure()`` sets
    ``n_echoes = 0`` (T1: no echo pulses) for its run and restores the previous value afterwards; the sweep
    returned by ``sweep`` does not. You MUST set ``n_echoes`` to 0 yourself before running it,
    otherwise the measurement silently runs the wrong pulse sequence.
    """

    _SIM_T1 = 20.0
    _SIM_AMP = 0.35 + 0.35j
    _SIM_NOISE_AMP = 0.5
    _SIM_OFFSET = 0.4 + 0.4j

    def __init__(self, params, name: str | None = None):
        super().__init__(name=name)

        self.params = params

        self._register_inputs(
            repetitions=Repetition(params),
            steps=T1Steps(params),
            qubit_gain=QubitGain(params),
            readout_gain=ReadoutGain(params),
            readout_length=ReadoutLength(params),
            delay=Delay(params),
        )
        self._register_outputs(
            t1=T1(params)
        )

        self._register_correction_params(
            snr_min_threshold=SNRMinThreshold(params),
            max_fit_param_error=MaxFitParamError(params),
            delay_increase_factor=DelayIncreaseFactor(params),
            max_delay_increases=MaxDelayIncreases(params),
            averaging_increase_factor=AveragingIncreaseFactor(params),
            max_averaging_increases=MaxAveragingIncreases(params),
        )

        self._increase_delay = IncreaseDelayCorrection(
            self.delay,
            self.delay_increase_factor,
            self.max_delay_increases,
        )
        self._increase_averaging = IncreaseAveragingCorrection(
            self.repetitions,
            self._increase_delay,
            self.averaging_increase_factor,
            self.max_averaging_increases,
        )

        self._register_check("quality_check", self._check_quality,
                             [self._increase_delay, self._increase_averaging])

        self._register_success_update(self.t1, lambda: self.fit_result.params["tau"].value)
        self._register_success_update(self.delay, lambda: 10 * self.fit_result.params["tau"].value)

        self.independents = {"delays": []}
        self.dependents = {"signal": []}

        self.fit_result = None
        self.residuals = None
        self.snr = None

    def _build_sweep_dummy(self):
        """Synthetic T1 sweep. Returns the sweep without running or saving it (see ``sweep``)."""
        delays = np.linspace(0, 5 * self._SIM_T1, int(self.steps()))
        generator = SyntheticT1Data(
            t1=self._SIM_T1,
            amp=self._SIM_AMP,
            offset=self._SIM_OFFSET,
            noise_amp=self._SIM_NOISE_AMP,
            repetitions=int(self.repetitions()),
        )
        return sweep_parameter("delays", delays, record_as(generator.generate, "signal"))

    def _build_sweep_qick(self):
        """QICK T1Program. Returns the sweep without running or saving it (see ``sweep``).

        WARNING — ``sweep`` on QICK does NOT set ``n_echoes``.
        The QICK program reads ``n_echoes`` from the configuration when the sweep RUNS. ``measure()`` sets
        ``n_echoes = 0`` (T1: no echo pulses) for its run and restores the previous value afterwards; the sweep
        returned by ``sweep`` does not. You MUST set ``n_echoes`` to 0 yourself before running it,
        otherwise the measurement silently runs the wrong pulse sequence.
        """
        return T1Program()

    def _build_sweep_opx(self):
        """OPX T1 sweep. Returns the sweep without running or saving it (see ``sweep``)."""
        return measure_t1(return_sweep=True)

    def measure(self) -> Path:
        """On QICK, run with ``n_echoes = 0`` (T1: no echo pulses) and restore the previous value afterwards.

        The QICK program reads ``n_echoes`` when the sweep runs; ``self.sweep`` alone does not set it.
        """
        if self.platform_type != PlatformTypes.QICK:
            return super().measure()
        n_echoes = NEchos(self.params)
        previous_n_echoes = n_echoes()
        n_echoes(0)
        try:
            return super().measure()
        finally:
            n_echoes(previous_n_echoes)

    def _load_data_dummy(self):
        data = load_as_xr(self.data_loc)
        rotated = rotate_complex_qubit_data(data)[0]
        self.independents["delays"] = rotated["delays"].values
        self.dependents["signal"] = rotated["signal"].values

    def _load_data_qick(self):
        data = load_as_xr(self.data_loc)
        rotated = rotate_complex_qubit_data(data)[0]
        self.independents["delays"] = rotated["t"].values
        self.dependents["signal"] = rotated["signal"].values

    def _load_data_opx(self):
        data = load_as_xr(self.data_loc)
        if "repetition" in data.dims:
            data = data.mean("repetition")
        data, _ = rotate_complex_qubit_data(data)
        self.independents["delays"] = data["delay"].values
        self.dependents["signal"] = data["signal"].values

    def _fit_exponential(self, delays, signal, fig_title="") -> tuple:
        fit = ExponentialDecay(delays, signal)
        fit_result = fit.run(fit)
        fit_curve = fit_result.eval()
        residuals = signal - fit_curve
        amp = fit_result.params["A"].value
        noise = np.std(residuals)
        snr = np.abs(amp / (4 * noise))

        fig, ax = plt.subplots()
        ax.set_title(fig_title)
        if self.platform_type == PlatformTypes.OPX:
            ax.set_xlabel("Delay (ns)")
        else:
            ax.set_xlabel("Delay (μs)")
        ax.set_ylabel("Rotated Signal (A.U)")
        ax.plot(delays, signal, label="Data")
        ax.plot(delays, fit_curve, label="Fit")
        ax.legend()

        return fit_result, residuals, snr, fig

    def _analyze_default(self):
        with DatasetAnalysis(self.data_loc, self.name) as ds:
            self.fit_result, self.residuals, self.snr, fig = self._fit_exponential(
                self.independents["delays"],
                self.dependents["signal"],
                "T1 Measurement"
            )

            # Save all fit results
            ds.add(
                fit_result=self.fit_result,
                params=serialize_fit_params(self.fit_result.params),
                snr=float(self.snr)
            )

            ds.add_figure(self.name, fig=fig)
            image_path = ds._new_file_path(ds.savefolders[1], self.name, suffix="png")
            self.figure_paths.append(image_path)

    def _check_quality(self) -> CheckResult:
        snr_min = self.snr_min_threshold()
        max_error = self.max_fit_param_error()
        param = self.fit_result.params["tau"]
        bad_param = None
        if param.stderr is None:
            bad_param = "tau(no stderr)"
        elif param.value == 0 or abs(param.stderr / param.value) > max_error:
            pct = abs(param.stderr / param.value) * 100 if param.value != 0 else float("inf")
            bad_param = f"tau({pct:.0f}%)"
        passed = self.snr >= snr_min and bad_param is None
        parts = [f"SNR={self.snr:.3f} (threshold={snr_min:.1f})"]
        if bad_param:
            parts.append(f"high-error param: {bad_param}")

        return CheckResult("quality_check", passed, "; ".join(parts))

    def correct(self, result: EvaluateResult) -> EvaluateResult:
        figure = self.figure_paths[0] if self.figure_paths else None
        self.figure_paths.clear()

        snr_min = self.snr_min_threshold()
        self.report_output.append(
            f"## T1 Measurement\n"
            f"Measured T1 relaxation time with SNR threshold: {snr_min:.1f}\n"
            f"Data Path: `{self.data_loc}`\n\n"
        )

        self.report_output.append("### Rotated Signal Fit\n")
        if figure:
            self.report_output.append(figure)
        self.report_output.append(
            f"SNR={self.snr:.3f}\n\n"
            f"**Fit Report:**\n```\n{str(self.fit_result.lmfit_result.fit_report())}\n```\n\n"
        )

        result = super().correct(result)  # adds check table + success update lines
        if result.status in (OperationStatus.SUCCESS, OperationStatus.FAILURE):
            self._increase_averaging.restore()
        return result
