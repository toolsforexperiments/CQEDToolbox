"""Sweep builders for the OPX single-qubit tune-up measurements.

Each ``*_opx_sweep`` function reads its settings from the parameter manager and returns the
sweep without running it. ``qubit_tuneup.py`` has the ``measure_*`` functions that run these sweeps
with ``run_measurement``; protocol operations import the builders from here.
"""

import numpy as np

from labcore.measurement.sweep import sweep_parameter

from cqedtoolbox.measurement_lib.opx import single_transmon
from cqedtoolbox.setup_measurements import getp, param_from_name


# constants
SCRIPT = "qubit_tuneup"

# Shot delay (ns) for resonator spectroscopy: the qubit isn't driven, so no need to wait for it to relax.
RESONATOR_SPEC_REPETITION_DELAY = 10_000


def pulse_resonator_spec_opx_sweep():
    """Build the pulsed resonator spec sweep without running it."""
    # things we infer automatically
    qn = getp("active.qubit", None)
    roif = getp(f"{qn}.readout.IF")
    bw = int(getp(f"{qn}.readout.bandwidth"))
    step = int(bw / 8)
    range = bw * int(getp(f"scripts.{SCRIPT}.resonator_spec_range"))
    start = roif - range // 2
    stop = roif + range // 2

    nreps = int(getp("opx.default_reps"))
    batchsize = int(getp("opx.default_batch"))

    return single_transmon.pulsed_resonator_spec(
        start=start,
        stop=stop,
        step=step,
        n_reps=nreps,
        collector_options=dict(batchsize=batchsize),
    )


def pulse_resonator_spec_vs_readout_amp_opx_sweep():
    """Build the pulsed resonator spec vs readout amplitude sweep without running it."""
    # things we infer automatically
    qn = getp("active.qubit", None)
    roif = getp(f"{qn}.readout.IF")
    bw = int(getp(f"{qn}.readout.bandwidth"))
    step = int(bw / 8)
    range = bw * int(getp(f"scripts.{SCRIPT}.resonator_spec_range"))
    start = roif - range // 2
    stop = roif + range // 2

    nreps = int(getp("opx.default_reps"))

    ro_amp = param_from_name(f"{qn}.readout.short.amp")
    a0 = getp(f"scripts.{SCRIPT}.resonator_spec_vs_amp_a0")
    a1 = getp(f"scripts.{SCRIPT}.resonator_spec_vs_amp_a1")
    na = getp(f"scripts.{SCRIPT}.resonator_spec_vs_amp_na")



    measurement = single_transmon.pulsed_resonator_spec(
        start=start,
        stop=stop,
        step=step,
        n_reps=nreps,
        collector_options=dict(batchsize=nreps),
    )

    return sweep_parameter(ro_amp, np.linspace(a0, a1, na)) @ measurement


def pulse_resonator_spec_after_pi_pulse_opx_sweep():
    """Build the pulsed resonator spec after pi pulse sweep without running it."""
    # things we infer automatically
    qn = getp("active.qubit", None)
    roif = getp(f"{qn}.readout.IF")
    bw = int(getp(f"{qn}.readout.bandwidth"))
    step = int(bw / 8)
    range = bw * int(getp(f"scripts.{SCRIPT}.resonator_spec_range"))
    start = roif - range // 2
    stop = roif + range // 2

    nreps = int(getp("opx.default_reps"))
    batchsize = int(getp("opx.default_batch"))

    return single_transmon.pulsed_resonator_spec_after_pi_pulse(
        start=start,
        stop=stop,
        step=step,
        n_reps=nreps,
        collector_options=dict(batchsize=batchsize),
    )


def qubit_ssb_spec_saturation_opx_sweep():
    """Build the saturation spec sweep without running it."""
    qn = getp("active.qubit", None)

    qnif = getp(f"{qn}.IF")
    step = int(getp(f"scripts.{SCRIPT}.saturation_spec_step"))
    range = int(getp(f"scripts.{SCRIPT}.saturation_spec_range"))
    start = qnif - range // 2
    stop = qnif + range // 2


    nreps = int(getp("opx.default_reps"))
    batchsize = int(getp("opx.default_batch"))

    return single_transmon.qubit_ssb_spec_saturation(
        start=start,
        stop=stop,
        step=step,
        n_reps=nreps,
        collector_options=dict(batchsize=batchsize),
    )


def power_rabi_opx_sweep():
    """Build the power Rabi sweep without running it."""
    da = getp(f"scripts.{SCRIPT}.rabi_step", 0.05)
    rng = getp(f"scripts.{SCRIPT}.rabi_range", 2)
    nreps = int(getp("opx.default_reps"))
    batchsize = int(getp("opx.default_batch"))

    return single_transmon.qubit_power_rabi(
        start=-rng,
        stop=rng,
        step=da,
        n_reps=nreps,
        collector_options=dict(batchsize=batchsize),
    )


def pi_spec_opx_sweep():
    """Build the pi spec sweep without running it."""
    qn = getp("active.qubit", None)
    duration = getp(f"scripts.{SCRIPT}.pispec_pulselen")
    fc = getp(f"{qn}.IF")
    frange = getp(f"scripts.{SCRIPT}.qubit_spec_range")

    # dynamically make a weaker pipulse to narrow the line
    try:
        weaken_by = duration / (
            getp(f"{qn}.pulses.pi.sigma") * getp(f"{qn}.pulses.pi.nsigma")
        )
    except:
        weaken_by = duration / (
            getp(f"{qn}.pulses.pi.len")
        )
    amplitude = 1.0 / weaken_by

    # crudely estimate the linewidth; then roughly 5 pts per linewidth
    w = int(1.5 / (duration) * 1e9)
    fstep = int(w / 5)

    nreps = int(getp("opx.default_reps"))
    batchsize = int(getp("opx.default_batch"))
    return single_transmon.qubit_ssb_spec_pi(
        start=int(fc - frange / 2),
        stop=int(fc + frange / 2),
        step=fstep,
        amplitude=amplitude,
        duration=duration // 4,
        n_reps=nreps,
        collector_options=dict(batchsize=batchsize),
    )


def t1_opx_sweep():
    """Build the T1 sweep without running it."""
    qn = getp("active.qubit", None)
    start = 16
    stop = getp(f"{qn}.T1") * 5
    npts = 5 * getp(f"scripts.{SCRIPT}.pts_per_t1") + 1

    nreps = int(getp("opx.default_reps"))
    batchsize = int(getp("opx.default_batch"))
    return single_transmon.qubit_T1(
        start=start,
        stop=stop,
        npts=npts,
        n_reps=nreps,
        collector_options=dict(batchsize=batchsize),
    )


def _t2_detuning_and_timing(n_echos):
    """Return (detuning_MHz, max_delay, npts) for a T2 sweep with ``n_echos`` echo pulses."""
    qn = getp("active.qubit", None)
    nppp = getp(f"scripts.{SCRIPT}.t2_nppp")
    if n_echos == 0:
        max_delay = getp(f"{qn}.T2R") * 3
        oscillations = getp(f"scripts.{SCRIPT}.oscillations_per_t2r")
        t2 = getp(f"{qn}.T2R")
    else:
        max_delay = getp(f"{qn}.T2E") * 3
        oscillations = getp(f"scripts.{SCRIPT}.oscillations_per_t2e")
        t2 = getp(f"{qn}.T2E")
    
    period = int(t2 / oscillations)
    step = period // nppp
    npts = max_delay // step
    detuning = 1.0 / period * 1e3
    return detuning, max_delay, npts


def t2_opx_sweep(n_echos):
    """Build the T2 sweep (Ramsey for ``n_echos=0``, echo otherwise) without running it."""
    detuning, max_delay, npts = _t2_detuning_and_timing(n_echos)

    nreps = int(getp("opx.default_reps"))
    batchsize = int(getp("opx.default_batch"))
    return single_transmon.qubit_T2(
        start=16,
        stop=max_delay,
        npts=npts,
        n_reps=nreps,
        detuning_MHz=detuning,
        n_echos=n_echos,
        collector_options=dict(batchsize=batchsize),
    )


# calls readout calibration measurement
def readout_calibration_opx_sweep(n_reps):
    """Build the readout calibration sweep without running it."""
    return single_transmon.readout_calibration(n_reps=n_reps, collector_options=dict(batchsize=n_reps))
