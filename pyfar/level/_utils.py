"""Reusable helper functions for the individual processing steps shared
between many of the standardized level functions.
"""

import numpy as np
import pyfar as pf
import scipy.ndimage
from typing import Literal


def _check_signal(signal, allow_complex: bool):
    """Raises a TypeError if not a pyfar.Signal, otherwise returns
    the signal with type hinting.
    If allow_complex is False, raises a ValueError if the signal is complex.
    Pass allow_complex by name to make the decision obvious at the call site.
    """
    if not isinstance(signal, pf.Signal):
        raise TypeError("'signal' parameter must be a pyfar.Signal")
    signal: pf.Signal = signal
    if not allow_complex and signal.complex:
        raise ValueError("'signal' parameter must be real-valued")
    return signal


def _check_finite_number(value, name: str, positive: bool = False):
    """Raises an error if `value` is not a finite real number
    or, if `positive` is ``True``, not greater than zero.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"'{name}' must be a real number.")
    if not np.isfinite(value):
        raise ValueError(f"'{name}' must be finite.")
    if positive and value <= 0:
        raise ValueError(f"'{name}' must be positive.")


def _apply_frequency_weighting(signal, frequency_weighting):
    """Applies frequency weighting to the signal
    or raises a ValueError if the weighting name is invalid.
    """
    if frequency_weighting == "Z":
        return signal
    elif frequency_weighting in ["A", "C"]:
        return pf.dsp.filter.frequency_weighting_filter(
            signal, frequency_weighting)
    else:
        raise ValueError("Frequency weighting must be 'A', 'C', or 'Z'")


def _apply_multi_band(signal, num_octave_band_fractions: int | None):
    """Applies fractional octave band filtering to the signal or does
    nothing if `num_octave_band_fractions` is None.
    """
    if num_octave_band_fractions is None:
        return signal
    return pf.dsp.filter.fractional_octave_bands(
        signal, num_octave_band_fractions)


def _apply_oversampling(signal, oversampling: float | None):
    """Applies oversampling to the signal or does nothing if `oversampling`
    is None. Raises a ValueError if `oversampling` is not greater than 1.
    """
    if oversampling is None:
        return signal
    elif not isinstance(oversampling, (int, float)):
        raise TypeError("Oversampling must be a number.")
    elif oversampling > 1:
        return pf.dsp.resample(
            signal, signal.sampling_rate * oversampling, "time")
    else:
        raise ValueError(
            "Oversampling must be greater than 1 or None")


def _time_weighting_to_constant(time_weighting: str):
    """Parses the time weighting string and returns the corresponding
    time constant in seconds if the weighting is valid, otherwise raises
    an error.
    """
    if not isinstance(time_weighting, str):
        raise TypeError("Time weighting must be a string.")
    if time_weighting == "F":
        time_constant = 0.125
    elif time_weighting == "S":
        time_constant = 1
    else:
        raise ValueError("Time weighting must be 'F' or 'S'")
    return time_constant


def _energies_to_levels(energies: np.ndarray,
                        reference_pressure: float,
                        replace_zeros: bool = False):
    """Converts energies to levels in dB relative to the reference pressure.
    Raises an error if the reference pressure is zero.
    If `replace_zeros` is ``True``, zeros in the energies are replaced with
    the float epsilon to avoid ``-inf`` values and resulting numpy warnings.
    """
    if reference_pressure == 0:
        raise ValueError("Reference pressure must not be zero.")
    if replace_zeros:
        energies = np.where(
            energies == 0, np.finfo(energies.dtype).eps, energies)
    return 10 * np.log10(energies / reference_pressure**2)


def _moving_average(array: np.ndarray,
                    window_size: int,
                    axis: int = -1,
                    cyclic: bool = False,
                    center_window: bool = False,
                    ):
    """Efficiently calculates the moving average of an array along
    an axis.
    If `cyclic` is ``True``, the array is treated as if it were periodic
    (like a cyclic convolution). If ``False`` (default), edges are
    zero-padded, leading to fade-like boundary effects.
    If `center_window` is ``True``, the window is centered on the current
    sample. If ``False`` (default), the window is causal, meaning it only
    considers past values, same as the `convolve` functions in `numpy`,
    `scipy.signal`, and `pyfar.dsp`.
    """
    if (not isinstance(window_size, int)):
        raise TypeError("Window size must be an integer.")
    if window_size < 1:
        raise ValueError("Window size must be a positive integer.")
    if not isinstance(cyclic, bool):
        raise TypeError("'cyclic' parameter must be a boolean.")
    if not isinstance(center_window, bool):
        raise TypeError("'center_window' parameter must be a boolean.")

    # If the input are integers, the outputs are too (rounded), which
    # we never want in floating point audio.
    if np.issubdtype(array.dtype, np.integer):
        array = array.astype(np.float64)

    if center_window:
        origin = 0  # 0 means the window is centered
    else:
        # For a causal window, the window needs to be shifted back
        if window_size % 2 == 1:
            origin = window_size // 2
        else:
            # since scipy.ndimage is designed for images, which normally
            # use odd window sizes, even sizes are finnicky...
            origin = window_size // 2 - 1

    mode = "wrap" if cyclic else "constant"

    # This is effectively the same as a convolution with a rectangular window,
    # but more efficient, especially for long windows.
    # Unlike convolve, this function has a built-in "wrap" mode, but no
    # "full" mode
    result = scipy.ndimage.uniform_filter1d(
        array, size=window_size, axis=axis, mode=mode, origin=origin)
    return result


def _combine_levels(levels, axis: int | tuple[int, ...] | None,
                    operation: Literal["mean", "sum"]):
    levels = np.asarray(levels)
    if np.issubdtype(levels.dtype, np.complexfloating):
        raise ValueError("Levels must be real-valued.")
    if levels.size == 0:
        raise ValueError("Levels must not be empty.")

    energies = 10 ** (levels / 10)
    if operation == "mean":
        combined_energy = np.mean(energies, axis=axis)
    elif operation == "sum":
        combined_energy = np.sum(energies, axis=axis)

    combined_level = 10 * np.log10(combined_energy)
    return combined_level
