"""Pi-pulse shape options shared by the QICK programs and the protocol parameters.

This module must not import ``qick`` so that it can be imported on machines
without QICK installed (e.g. OPX setups that use ``protocols.parameters``).
"""

PI_PULSE_SHAPES = ("gaussian", "flattop")


def normalize_pi_pulse_shape(shape) -> str:
    """Return the pi-pulse shape as one of ``PI_PULSE_SHAPES``.

    The shape is stripped and lower-cased before validation. There is no default:
    the shape must be set in the parameter manager (``{qubit}.pulses.pi.pulse_shape``).

    :param shape: The configured shape, or None if it is not set.
    :return: 'gaussian' or 'flattop'.
    :raises ValueError: If ``shape`` is None or not one of ``PI_PULSE_SHAPES``.
    """
    if shape is None:
        raise ValueError(
            f"pulses.pi.pulse_shape is not set; expected one of {PI_PULSE_SHAPES}."
        )
    shape = str(shape).strip().lower()
    if shape not in PI_PULSE_SHAPES:
        raise ValueError(
            f"Unknown pi pulse shape {shape!r}; expected one of {PI_PULSE_SHAPES}."
        )
    return shape
