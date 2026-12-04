import pytest
import pyfar as pf
import numpy as np
import numpy.testing as npt


@pytest.mark.parametrize("calibrator_level", [94, 114])
@pytest.mark.parametrize("rms", [0.1, 0.5])
def test_level_sensitivity_calibration_values(calibrator_level, rms):
    recording = pf.signals.sine(
        1000, 48000, amplitude=rms * np.sqrt(2), sampling_rate=48000)
    correction_factor = pf.level.sensitivity_calibration(
        recording, calibrator_level)

    calibrator_rms = 20e-6 * 10**(calibrator_level / 20)
    npt.assert_allclose(correction_factor, calibrator_rms / rms)


def test_level_sensitivity_calibration_reference_pressure():
    """A calibrator level relative to 1 Pa must give the same correction
    factor as the equivalent level relative to 20 µPa.
    """
    recording = pf.signals.sine(
        1000, 48000, amplitude=0.1, sampling_rate=48000)
    level_spl = 94
    level_re_1pa = level_spl + 20 * np.log10(20e-6)

    factor_spl = pf.level.sensitivity_calibration(recording, level_spl)
    factor_1pa = pf.level.sensitivity_calibration(
        recording, level_re_1pa, reference_pressure=1)

    npt.assert_allclose(factor_spl, factor_1pa)


def test_level_sensitivity_calibration_converts_levels():
    """The corrected calibrator recording itself must have the calibrator
    level.
    """
    recording = pf.signals.sine(
        1000, 48000, amplitude=[0.05, 0.3], sampling_rate=48000)
    correction_factor = pf.level.sensitivity_calibration(recording, 94)

    calibrated = recording * correction_factor
    level = pf.level.equivalent_continuous_level(calibrated, "Z")

    npt.assert_allclose(level, [94, 94])


def test_level_sensitivity_calibration_removes_dc():
    recording = pf.signals.sine(
        1000, 48000, amplitude=0.1, sampling_rate=48000)
    # add DC in the time domain, pyfar arithmetic uses the frequency domain
    recording_dc = pf.Signal(recording.time + 0.05, recording.sampling_rate)

    npt.assert_allclose(
        pf.level.sensitivity_calibration(recording_dc),
        pf.level.sensitivity_calibration(recording))


@pytest.mark.parametrize("amplitude", [
    0.1, [0.1, 0.2], [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]])
def test_level_sensitivity_calibration_output_shapes(amplitude):
    recording = pf.signals.sine(1000, 4800, amplitude=amplitude)
    output = pf.level.sensitivity_calibration(recording)
    assert output.shape == recording.cshape


def test_level_sensitivity_calibration_input_does_not_change():
    """Check that the function does not change the input,
    e.g. while removing the DC.
    """
    pure_sine = pf.signals.sine(1000, 4800, amplitude=0.1)
    with_dc = pf.Signal(pure_sine.time + 0.05, pure_sine.sampling_rate)
    original = with_dc.copy()
    pf.level.sensitivity_calibration(with_dc)
    assert with_dc == original


@pytest.mark.parametrize(("kwargs", "err_type", "match"), [
    ({"signal": np.ones(10)}, TypeError, "pyfar.Signal"),
    ({"calibrator_level": "94"}, TypeError, "calibrator_level"),
    ({"calibrator_level": True}, TypeError, "calibrator_level"),
    ({"calibrator_level": np.nan}, ValueError, "calibrator_level"),
    ({"calibrator_level": np.inf}, ValueError, "calibrator_level"),
    ({"reference_pressure": None}, TypeError, "reference_pressure"),
    ({"reference_pressure": 0}, ValueError, "reference_pressure"),
    ({"reference_pressure": -1}, ValueError, "reference_pressure"),
    ({"reference_pressure": np.inf}, ValueError, "reference_pressure"),
])
def test_level_sensitivity_calibration_invalid_inputs(kwargs, err_type, match):
    kwargs = {
        "signal": pf.signals.sine(1000, 4800, amplitude=0.1), **kwargs}
    with pytest.raises(err_type, match=match):
        pf.level.sensitivity_calibration(**kwargs)


def test_level_sensitivity_calibration_silent_channel():
    recording = pf.signals.sine(1000, 4800, amplitude=[0.1, 0])
    with pytest.raises(ValueError, match="silent"):
        pf.level.sensitivity_calibration(recording)
