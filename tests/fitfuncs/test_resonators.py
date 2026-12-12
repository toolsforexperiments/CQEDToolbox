"""Starting-guess robustness for the resonator fits.

Each simulated trace is rotated through 36 constant phase offsets. The fits used to fail at the offsets
where the edge phase sits near +-pi, because the phase slope guess was taken from wrapped phase.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from cqedtoolbox.fitfuncs.resonators import (
    HangerResponseBruno,
    ReflectionResponse,
    TransmissionResponse,
    _edge_phase,
)

F0 = 5.4187e9
SPAN = 10e6
DELAY = 3e-9  # leftover cable delay after the caller's unwinding
N_OFFSETS = 36


def _hanger_ideal(x, Q_i, Q_e_mag, theta=0.2, transmission_slope=0.0):
    s = HangerResponseBruno.model(x, A=1.0, f_0=F0, Q_i=Q_i, Q_e_mag=Q_e_mag, theta=theta,
                                  phase_offset=0.0, phase_slope=0.0, transmission_slope=transmission_slope)
    Q_c = 1 / np.real(1 / (Q_e_mag * np.exp(-1j * theta)))
    Q_l = 1 / (1 / Q_c + 1 / Q_i)
    return s, F0 / Q_l


def _reflection_ideal(x, Q_i, Q_e):
    s = ReflectionResponse.model(x, A=1.0, f_0=F0, Q_i=Q_i, Q_e=Q_e, phase_offset=0.0, phase_slope=0.0)
    return s, F0 * (1 / Q_i + 1 / Q_e)


def _transmission_ideal(x, Q_t, Q_e):
    s = TransmissionResponse.model(x, f_0=F0, Q_t=Q_t, Q_e=Q_e, phase_offset=0.0, phase_slope=0.0)
    return s / np.max(np.abs(s)), F0 / Q_t


CASES = {
    "hanger": (HangerResponseBruno, lambda x: _hanger_ideal(x, 2e4, 1e4)),
    "hanger_shallow": (HangerResponseBruno, lambda x: _hanger_ideal(x, 2e4, 4e5)),
    "hanger_tilted": (HangerResponseBruno, lambda x: _hanger_ideal(x, 2e4, 4e5, transmission_slope=0.1 * F0 / SPAN)),
    "reflection_undercoupled": (ReflectionResponse, lambda x: _reflection_ideal(x, 3e3, 2e4)),
    "reflection_overcoupled": (ReflectionResponse, lambda x: _reflection_ideal(x, 2e4, 3e3)),
    "transmission": (TransmissionResponse, lambda x: _transmission_ideal(x, 5e3, 1e4)),
}


@pytest.mark.parametrize("unit", [1.0, 1e-6], ids=["Hz", "MHz"])
@pytest.mark.parametrize("npts", [81, 401])
@pytest.mark.parametrize("case", list(CASES))
def test_f0_at_all_phase_offsets(case, npts, unit):
    fit_cls, ideal = CASES[case]
    x = np.linspace(F0 - SPAN / 2, F0 + SPAN / 2, npts)
    s, kappa = ideal(x)
    rng = np.random.default_rng(1234)
    noise = 0.005

    failed = []
    for k in range(N_OFFSETS):
        phi = 2 * np.pi * k / N_OFFSETS
        data = 25 * s * np.exp(1j * (phi + 2 * np.pi * DELAY * (x - x[0])))
        data = data + 25 * noise * (rng.normal(size=npts) + 1j * rng.normal(size=npts)) / np.sqrt(2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = fit_cls(x * unit, data).run()
        f0 = result.params["f_0"].value / unit
        if not abs(f0 - F0) < kappa / 4:
            failed.append((k, (f0 - F0) / 1e6))

    assert not failed, f"f_0 off by more than kappa/4 at (offset index, error in MHz): {failed}"


@pytest.mark.parametrize("unit", [1.0, 1e-6], ids=["Hz", "MHz"])
def test_edge_phase_recovers_slope_and_offset_through_wraps(unit):
    x = np.linspace(F0 - SPAN / 2, F0 + SPAN / 2, 81)
    slope = 2 * np.pi * 40e-9  # 40 ns: the phase wraps several times across the window
    for k in range(N_OFFSETS):
        phi = 2 * np.pi * k / N_OFFSETS - np.pi
        data = np.exp(1j * (phi + slope * (x - F0)))
        got_slope, got_offset = _edge_phase(x * unit, data, x_ref=F0 * unit)
        assert got_slope * unit == pytest.approx(slope, rel=1e-6)
        assert np.angle(np.exp(1j * (got_offset - phi))) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("Q_i, Q_e", [(3e3, 2e4), (2e4, 3e3)], ids=["undercoupled", "overcoupled"])
def test_reflection_guess_picks_coupling_regime(Q_i, Q_e):
    x = np.linspace(F0 - SPAN / 2, F0 + SPAN / 2, 81)
    s, _ = _reflection_ideal(x, Q_i, Q_e)
    for k in range(12):
        guess = ReflectionResponse.guess(x, 25 * s * np.exp(1j * 2 * np.pi * k / 12))
        assert (guess["Q_i"] < guess["Q_e"]) == (Q_i < Q_e)
