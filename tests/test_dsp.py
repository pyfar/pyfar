import numpy as np
import numpy.testing as npt
import scipy.signal as sgn
import pytest
import pyfar
import warnings

from pyfar.signals import impulse
from pyfar.classes.warnings import PyfarDeprecationWarning
from pyfar import dsp
import pyfar as pf


def test_phase_rad(sine_plus_impulse):
    """Test the function returning the phase of a signal in radians."""
    phase = dsp.phase(sine_plus_impulse, deg=False, unwrap=False)
    truth = np.angle(sine_plus_impulse.freq)
    npt.assert_allclose(phase, truth, rtol=1e-10)


def test_phase_deg(sine_plus_impulse):
    """Test the function returning the phase of a signal in degrees."""
    phase = dsp.phase(sine_plus_impulse, deg=True, unwrap=False)
    truth = np.degrees(np.angle(sine_plus_impulse.freq))
    npt.assert_allclose(phase, truth, rtol=1e-10)


def test_phase_unwrap(sine_plus_impulse):
    """Test the function returning the unwrapped phase of a signal."""
    phase = dsp.phase(sine_plus_impulse, deg=False, unwrap=True)
    truth = np.unwrap(np.angle(sine_plus_impulse.freq))
    npt.assert_allclose(phase, truth, rtol=1e-10)


def test_phase_deg_unwrap(sine_plus_impulse):
    """Test the function returning the unwrapped phase of a signal in deg."""
    phase = dsp.phase(sine_plus_impulse, deg=True, unwrap=True)
    truth = np.degrees(np.unwrap(np.angle(sine_plus_impulse.freq)))
    npt.assert_allclose(phase, truth, rtol=1e-10)


def test_phase_rad_complex(sine_plus_impulse_complex):
    """Test the function returning the phase of a signal in radians."""
    phase = dsp.phase(sine_plus_impulse_complex, deg=False, unwrap=False)
    truth = np.angle(sine_plus_impulse_complex.freq)
    npt.assert_allclose(phase, truth, rtol=1e-10)


def test_phase_deg_complex(sine_plus_impulse_complex):
    """Test the function returning the phase of a signal in degrees."""
    phase = dsp.phase(sine_plus_impulse_complex, deg=True, unwrap=False)
    truth = np.degrees(np.angle(sine_plus_impulse_complex.freq))
    npt.assert_allclose(phase, truth, rtol=1e-10)


def test_phase_unwrap_complex(sine_plus_impulse_complex):
    """Test the function returning the unwrapped phase of a signal."""
    phase = dsp.phase(sine_plus_impulse_complex, deg=False, unwrap=True)
    truth = np.unwrap(np.angle(sine_plus_impulse_complex.freq))
    npt.assert_allclose(phase, truth, rtol=1e-10)


def test_phase_deg_unwrap_complex(sine_plus_impulse_complex):
    """Test the function returning the unwrapped phase of a signal in deg."""
    phase = dsp.phase(sine_plus_impulse_complex, deg=True, unwrap=True)
    truth = np.degrees(np.unwrap(np.angle(sine_plus_impulse_complex.freq)))
    npt.assert_allclose(phase, truth, rtol=1e-10)


def test_group_delay_single_channel(impulse_group_delay):
    """Test the function returning the group delay of a signal,
    single channel.
    """
    signal = impulse_group_delay[0]

    with pytest.raises(ValueError, match="Invalid method"):
        dsp.group_delay(signal, method='invalid')

    with pytest.raises(ValueError, match="not supported"):
        dsp.group_delay(signal, method='fft', frequencies=[1, 2, 3])

    grp = dsp.group_delay(signal, method='scipy')
    assert grp.shape == (1, signal.n_bins)
    npt.assert_allclose(
        grp[0, :], impulse_group_delay[1].flatten(), rtol=1e-10, atol=1e-10)

    grp = dsp.group_delay(signal, method='fft')
    assert grp.shape == (1, signal.n_bins)
    npt.assert_allclose(
        grp[0, :], impulse_group_delay[1].flatten(), rtol=1e-10, atol=1e-10)

    grp = dsp.group_delay(
        signal, method='fft')
    assert grp.shape == (1, signal.n_bins)
    npt.assert_allclose(
        grp[0, :], impulse_group_delay[1].flatten(), rtol=1e-10, atol=1e-10)


def test_complex_group_delay_single_channel(impulse_complex_group_delay):
    """Test the function returning the group delay of a signal,
    single channel.
    """
    signal = impulse_complex_group_delay[0]

    grp = dsp.group_delay(signal, method='scipy')
    assert grp.shape == (1, signal.n_bins)
    npt.assert_allclose(grp[0], impulse_complex_group_delay[1].flatten(),
                        rtol=1e-10, atol=1e-10)

    grp = dsp.group_delay(signal, method='fft')
    assert grp.shape == (1, signal.n_bins)
    npt.assert_allclose(grp[0], impulse_complex_group_delay[1].flatten(),
                        rtol=1e-10, atol=1e-10)


def test_group_delay_two_channel(impulse_group_delay_two_channel):
    """Test the function returning the group delay of a signal,
    two channels.
    """
    signal = impulse_group_delay_two_channel[0]
    grp = dsp.group_delay(signal, method='scipy')
    assert grp.shape == (signal.cshape + (signal.n_bins,))
    npt.assert_allclose(grp, impulse_group_delay_two_channel[1], rtol=1e-10)

    grp = dsp.group_delay(signal, method='fft')
    assert grp.shape == (signal.cshape + (signal.n_bins,))
    npt.assert_allclose(grp, impulse_group_delay_two_channel[1], rtol=1e-10)


def test_group_delay_two_by_two_channel(
        impulse_group_delay_two_by_two_channel):
    """Test the function returning the group delay of a signal,
    2-by-2 channels.
    """
    signal = impulse_group_delay_two_by_two_channel[0]
    grp = dsp.group_delay(signal)
    assert grp.shape == (signal.cshape + (signal.n_bins,))
    npt.assert_allclose(
        grp, impulse_group_delay_two_by_two_channel[1], rtol=1e-10)


def test_group_delay_custom_frequencies(impulse_group_delay):
    """Test the function returning the group delay of a signal,
    called for specific frequencies.
    """
    signal = impulse_group_delay[0]
    # Single frequency, of type int
    frequency = 1000
    frequency_idx = np.abs(signal.frequencies-frequency).argmin()
    grp = dsp.group_delay(signal, frequency, method='scipy')
    assert grp.shape == (1, 1)
    npt.assert_allclose(
        grp, impulse_group_delay[1][0, frequency_idx], atol=1e-10)

    # Multiple frequencies
    frequency = np.array([1000, 2000])
    frequency_idx = np.abs(
        signal.frequencies-frequency[..., np.newaxis]).argmin(axis=-1)
    grp = dsp.group_delay(signal, frequency, method='scipy')
    assert grp.shape == (1, 2)
    npt.assert_allclose(
        grp[0, :], impulse_group_delay[1][0, frequency_idx], atol=1e-10)


@pytest.mark.parametrize("shape", [(4, 1), (1, 4), (1, ), (1, 1)])
def test_group_delay_cshape(shape):
    """
    Test if group delay function keeps cshape of signals of shape `m x n`
    with `m = 1` or `n = 1`.
    """
    impulse = pf.signals.impulse(256, 0, np.ones(shape))

    grp = dsp.group_delay(impulse)

    assert grp.shape == (*impulse.cshape, impulse.n_bins)


def test_linear_phase():
    # test signal
    N = 64
    fs = 44100
    x = pf.signals.impulse(N, sampling_rate=fs)

    # test default parameters
    y = dsp.linear_phase(x, N/2)
    # test output
    assert isinstance(y, pf.Signal)
    npt.assert_allclose(dsp.group_delay(y)[0, :], N / 2 * np.ones(y.n_bins))
    # test if input did not change
    npt.assert_allclose(x.time, pf.signals.impulse(N).time)

    # test group delay in seconds
    y = dsp.linear_phase(x, N / 2 / fs, unit="s")
    npt.assert_allclose(dsp.group_delay(y)[0, :], N / 2 * np.ones(y.n_bins))

    # test assertion
    with pytest.raises(TypeError, match="signal must be a pyfar Signal"):
        dsp.linear_phase(1, 0)
    with pytest.raises(ValueError, match="unit is km"):
        dsp.linear_phase(x, N / 2 / fs, unit="km")


def test_linear_phase_multichannel():
    # test signal
    N = 64
    fs = 44100
    x = pf.signals.impulse(N, [0, 0], sampling_rate=fs)

    # test with scalar group delay
    y = dsp.linear_phase(x, N/2)
    npt.assert_allclose(dsp.group_delay(y[0])[0, :], N / 2 * np.ones(y.n_bins))
    npt.assert_allclose(dsp.group_delay(y[1])[0, :], N / 2 * np.ones(y.n_bins))

    # test with array like group delay
    y = dsp.linear_phase(x, [N/2, N/4])
    npt.assert_allclose(dsp.group_delay(y[0])[0, :], N / 2 * np.ones(y.n_bins))
    npt.assert_allclose(dsp.group_delay(y[1])[0, :], N / 4 * np.ones(y.n_bins))


def test_zero_phase():
    """Test zero phase generation."""
    # generate test signal and zero phase version
    signal = pf.Signal([0, 0, 0, 2], 44100)
    signal_zero = dsp.zero_phase(signal)
    # assert type and id
    assert isinstance(signal_zero, pf.Signal)
    assert id(signal) != id(signal_zero)
    # assert freq data
    assert np.any(np.abs(np.imag(signal.freq)) > 1e-15)
    assert np.all(np.abs(np.imag(signal_zero.freq)) == 0)
    # assert time data
    npt.assert_allclose(signal_zero.time, np.atleast_2d([2, 0, 0, 0]))


def test_zero_phase_assertion():
    """Test assertion when passing a TimeData object."""
    with pytest.raises(TypeError, match="Input data has to be of type"):
        dsp.zero_phase(pf.TimeData([1, 0, 0], [0, 1, 3]))


def test__cross_fade():
    """
    Test private cross_fade function used for regularized spectrum inversion.
    """

    # test that result before and after cross fade region does not change
    first = np.ones(5001)
    idx_1 = 500
    second = np.ones(5001)*2
    idx_2 = 1000

    res = dsp.dsp._cross_fade(first, second, [idx_1, idx_2])
    np.testing.assert_array_almost_equal(first[:idx_1], res[:idx_1])
    np.testing.assert_array_almost_equal(second[idx_2:], res[idx_2:])

    idx_1 = 501
    idx_2 = 1000
    res = dsp.dsp._cross_fade(first, second, [idx_1, idx_2])
    np.testing.assert_array_almost_equal(first[:idx_1], res[:idx_1])
    np.testing.assert_array_almost_equal(second[idx_2:], res[idx_2:])

    # test that cross-fading onces yields ones, i.e., cross-fade sums to one
    res = dsp.dsp._cross_fade(first, first, [idx_1, idx_2])
    npt.assert_array_almost_equal(res, first)


def test_regularized_spectrum_inversion(impulse):
    """Test regularized_spectrum_inversion."""
    with pytest.warns(PyfarDeprecationWarning, match="will be deprecated"):
        res = dsp.regularized_spectrum_inversion(impulse * 2, [200, 10e3])

    ind = impulse.find_nearest_frequency([200, 10e3])
    npt.assert_allclose(
        res.freq[:, ind[0]:ind[1]],
        np.ones((1, ind[1]-ind[0]), dtype=complex)*0.5)

    npt.assert_allclose(res.freq[:, 0], [0.25])
    npt.assert_allclose(res.freq[:, -1], [0.25])


def test_regularized_spectrum_inversion_complex(impulse_complex):
    """Test regularized_spectrum_inversion for complex input signals."""
    with pytest.warns(PyfarDeprecationWarning, match="will be deprecated"):
        res = dsp.regularized_spectrum_inversion(
            impulse_complex * 2, [200, 10e3])

    ind = impulse_complex.find_nearest_frequency([200, 10e3])
    npt.assert_allclose(
        res.freq[:, ind[0]:ind[1]],
        np.ones((1, ind[1]-ind[0]), dtype=complex)*0.5)

    npt.assert_allclose(res.freq[:, 0], [0.25])
    npt.assert_allclose(res.freq[:, -1], [0.25])


def test_regularized_spectrum_inversion_assertions(impulse):
    """Test regularized_spectrum_inversion errors."""
    with pytest.raises(
            ValueError, match='needs to be of type pyfar.Signal'):
        with pytest.warns(PyfarDeprecationWarning, match="will be deprecated"):
            dsp.regularized_spectrum_inversion('error', (1, 2))

    with pytest.raises(
            ValueError, match='lower and upper limits'):
        with pytest.warns(PyfarDeprecationWarning, match="will be deprecated"):
            dsp.regularized_spectrum_inversion(impulse, (2))

    with pytest.raises(
            TypeError, match="The normalized parameter"):
        with pytest.warns(PyfarDeprecationWarning, match="will be deprecated"):
            dsp.regularized_spectrum_inversion(
                impulse, [200, 10e3], normalized=1)


def test_regularized_spectrum_inversion_normalized(impulse):
    """Test normalized parameter of regularized_spectrum_inversion."""
    impulse.fft_norm = 'amplitude'

    # normalized -> True
    with pytest.warns(PyfarDeprecationWarning, match="will be deprecated"):
        res = dsp.regularized_spectrum_inversion(
            impulse * 2, [200, 10e3], normalized=True)
    ind = impulse.find_nearest_frequency([200, 10e3])
    npt.assert_allclose(
        res.freq[:, ind[0]:ind[1]],
        np.ones((1, ind[1]-ind[0]), dtype=complex)*0.5*0.5*impulse.n_samples)
    # normalized -> False
    with pytest.warns(PyfarDeprecationWarning, match="will be deprecated"):
        res = dsp.regularized_spectrum_inversion(
            impulse * 2, [200, 10e3], normalized=False)
    ind = impulse.find_nearest_frequency([200, 10e3])
    npt.assert_allclose(
        res.freq[:, ind[0]:ind[1]],
        np.ones((1, ind[1]-ind[0]), dtype=complex)*0.5)


@pytest.mark.parametrize("shift_samples", [2, -2, 0])
@pytest.mark.parametrize("unit", ["samples", "s"])
def test_time_shift_cyclic(shift_samples, unit):
    """Test cyclic time shift using samples and seconds."""
    # generate test signal
    sampling_rate = 100
    delay = 2
    n_samples = 10
    test_signal = impulse(n_samples, delay=delay, sampling_rate=sampling_rate)

    # apply shift
    shift = shift_samples if unit == "samples" else shift_samples/sampling_rate
    shifted = dsp.time_shift(test_signal, shift, unit=unit)

    # compare to reference
    ref = impulse(
        n_samples, delay=delay+shift_samples, sampling_rate=sampling_rate)

    npt.assert_allclose(shifted.time, ref.time)


@pytest.mark.parametrize("shift_samples", [2, -2, 0])
@pytest.mark.parametrize("unit", ["samples", "s"])
def test_time_shift_cyclic_complex(shift_samples, unit):
    """Test cyclic time shift using samples and seconds."""
    # generate test signal
    sampling_rate = 100
    delay = 2
    n_samples = 10
    test_signal = impulse(n_samples, delay=delay, sampling_rate=sampling_rate)
    test_signal.complex = True

    # apply shift
    shift = shift_samples if unit == "samples" else shift_samples/sampling_rate
    shifted = dsp.time_shift(test_signal, shift, unit=unit)

    # compare to reference
    ref = impulse(
        n_samples, delay=delay+shift_samples, sampling_rate=sampling_rate)
    ref.complex = True

    npt.assert_allclose(shifted.time, ref.time)


@pytest.mark.parametrize("shift", [2, -2, 0])
@pytest.mark.parametrize("pad_value", [0, np.nan])
def test_time_shift_linear(shift, pad_value):
    """Test linear time shift with different pad values."""
    # generate test signal
    sampling_rate = 100
    delay = 2
    n_samples = 10
    test_signal = impulse(n_samples, delay=delay, sampling_rate=sampling_rate)

    # apply shift
    shifted = dsp.time_shift(
        test_signal, shift, "linear", "samples", pad_value)

    # compare to reference
    ref = impulse(
        n_samples, delay=delay+shift, sampling_rate=sampling_rate)

    if pad_value != 0 and shift != 0:
        ref = pf.TimeData(ref.time, ref.times)
    if shift == 2:
        ref.time[0, :2] = pad_value
    elif shift == -2:
        ref.time[0, -2:] = pad_value

    npt.assert_allclose(shifted.time, ref.time)
    assert type(shifted) is type(ref)


@pytest.mark.parametrize("shift", [2, -2, 0])
@pytest.mark.parametrize("pad_value", [0, np.nan])
def test_time_shift_linear_complex(shift, pad_value):
    """Test linear time shift with different pad values."""
    # generate test signal
    sampling_rate = 100
    delay = 2
    n_samples = 10
    test_signal = impulse(n_samples, delay=delay, sampling_rate=sampling_rate)
    test_signal.complex = True

    # apply shift
    shifted = dsp.time_shift(
        test_signal, shift, "linear", "samples", pad_value)

    # compare to reference
    ref = impulse(
        n_samples, delay=delay+shift, sampling_rate=sampling_rate)
    ref.complex = True

    if pad_value != 0 and shift != 0:
        ref = pf.TimeData(ref.time, ref.times, is_complex=True)
    if shift == 2:
        ref.time[0, :2] = pad_value
    elif shift == -2:
        ref.time[0, -2:] = pad_value

    npt.assert_allclose(shifted.time, ref.time)
    assert type(shifted) is type(ref)


@pytest.mark.parametrize("shift_samples", [(
    [1, 2, 3]), (np.array([1, 2, 3]))])
def test_time_shift_multi_dim(shift_samples):
    """Test with multi-channel signal and shift values as list and np.array."""
    delay = 2
    n_samples = 10

    # multi-dim signal with individual shifts
    test_signal = impulse(
        n_samples, delay=delay, amplitude=np.ones((2, 3)))
    shifted = dsp.time_shift(test_signal, shift_samples, unit='samples')
    ref = impulse(n_samples, delay=delay+np.array(shift_samples),
                  amplitude=np.ones((2, 3)))

    npt.assert_allclose(shifted.time, ref.time, atol=1e-16)


def test_time_shift_assertions():
    """Test assertions for shift_time."""

    # wrong mode
    with pytest.raises(ValueError, match="mode is 'cut'"):
        dsp.time_shift(impulse(10), 2, mode='cut')

    # wrong unit
    with pytest.raises(ValueError, match="unit is 'kg'"):
        dsp.time_shift(impulse(10), 2, unit='kg')

    # shift value exceeding signal length with both modes
    with pytest.raises(ValueError, match="Can not shift"):
        dsp.time_shift(impulse(10), 20, mode='linear')

    dsp.time_shift(impulse(10), 20, mode='cyclic')


def test_time_window_default():
    """Test time_window function with default values."""
    sig = pyfar.Signal(np.ones(10), 2)
    sig_win = dsp.time_window(sig, interval=(0, sig.n_samples-1))
    time_win = np.atleast_2d(sgn.windows.hann(10, sym=True))
    npt.assert_allclose(sig_win.time, time_win)


def test_time_window_complex():
    """Test time_window function with default values."""
    sig = pyfar.Signal(np.ones(10), 2, is_complex=True)
    sig_win = dsp.time_window(sig, interval=(0, sig.n_samples-1))
    time_win = np.atleast_2d(sgn.windows.hann(10, sym=True)).astype(complex)
    assert sig_win.complex is True
    npt.assert_allclose(sig_win.time, time_win)


def test_time_window_input():
    """Test errors when calling with incorrect parameters."""
    sig = pyfar.Signal(np.ones(5), 2)
    with pytest.raises(TypeError, match='signal'):
        dsp.time_window([1., 2.], interval=(0, 4))
    with pytest.raises(ValueError, match='shape'):
        dsp.time_window(sig, interval=(0, 4), shape='top')
    with pytest.raises(TypeError, match='crop'):
        dsp.time_window(sig, interval=(0, 4), crop='t')
    with pytest.raises(ValueError, match='unit'):
        dsp.time_window(sig, interval=[0, 1], unit='kg')
    with pytest.raises(TypeError, match='interval'):
        dsp.time_window(sig, interval=1)
    with pytest.raises(ValueError, match='contain'):
        dsp.time_window(sig, interval=[1, 2, 3])
    with pytest.raises(ValueError, match='longer'):
        dsp.time_window(sig, interval=[1, 11])
    m = "invalid literal for int"
    with pytest.raises(ValueError, match=m):
        dsp.time_window(sig, interval=['a', 'b'])


def test_time_window_interval_types():
    sig = pyfar.Signal(np.ones(10), 2)
    dsp.time_window(sig, interval=(1, 2))
    dsp.time_window(sig, interval=[1, 2])
    dsp.time_window(sig, interval=(1, 2, 3, 4))
    dsp.time_window(sig, interval=[1, 2, 3, 4])


def test_time_window_interval_order_error():
    """Test errors for incorrect order of values in interval."""
    sig = pyfar.Signal(np.ones(10), 2)
    with pytest.raises(ValueError, match='ascending'):
        dsp.time_window(sig, interval=[2, 1])
    with pytest.raises(ValueError, match='ascending'):
        dsp.time_window(sig, interval=[1, 2, 3, 0])


def test_time_window_interval_unit_error():
    """Test errors for incorrect boundaries in combinations with unit."""
    sig = pyfar.Signal(np.ones(10), 2)
    with pytest.raises(ValueError, match='than signal'):
        dsp.time_window(sig, interval=[0, 11], unit='samples')
    with pytest.raises(ValueError, match='than signal'):
        dsp.time_window(sig, interval=[0, 6], unit='s')


def test_time_window_crop_none():
    """Test crop option 'none'."""
    sig = pyfar.Signal(np.ones(10), 2)
    sig_win = dsp.time_window(sig, interval=[1, 3], crop='none')
    assert sig_win.n_samples == 10


def test_time_window_crop_interval():
    """Test truncation of windowed signal to interval."""
    sig = pyfar.Signal(np.ones(10), 2)
    sig_win = dsp.time_window(
        sig, interval=[1, 3], shape='symmetric', unit='samples',
        crop='window')
    assert sig_win.n_samples == 3
    sig_win = dsp.time_window(
        sig, interval=[0.5, 1.5], shape='symmetric', unit='s',
        crop='window')
    assert sig_win.n_samples == 3
    sig_win = dsp.time_window(
        sig, interval=[1, 3], shape='left', crop='window')
    assert sig_win.n_samples == 9
    sig_win = dsp.time_window(
        sig, interval=[1, 3], shape='right', crop='window')
    assert sig_win.n_samples == 4


def test_time_window_crop_end():
    """Test crop option 'end'."""
    sig = pyfar.Signal(np.ones(10), 2)
    sig_win = dsp.time_window(
        sig, interval=[1, 3], shape='symmetric', unit='samples',
        crop='end')
    assert sig_win.n_samples == 4
    sig_win = dsp.time_window(
        sig, interval=[0.5, 1.5], shape='symmetric', unit='s',
        crop='end')
    assert sig_win.n_samples == 4
    sig_win = dsp.time_window(
        sig, interval=[1, 3], shape='left', crop='end')
    assert sig_win.n_samples == 10
    sig_win = dsp.time_window(
        sig, interval=[1, 3], shape='right', crop='end')
    assert sig_win.n_samples == 4


def test_time_window_symmetric():
    """Test window option symmetric."""
    sig = pyfar.Signal(np.ones(10), 2)
    sig_win = dsp.time_window(
        sig, interval=[1, 5], window='hann', shape='symmetric',
        crop='window')
    time_win = np.atleast_2d(sgn.windows.hann(5, sym=True))
    npt.assert_allclose(sig_win.time, time_win)


def test_time_window_symmetric_zero():
    """Test window option symmetric_zero."""
    sig = pyfar.Signal(np.ones(12), 2)
    sig_win = dsp.time_window(
        sig, window='triang', interval=[2, 4], shape='symmetric_zero')
    time_win = np.array([[1, 1, 1, 0.75, 0.25, 0, 0, 0, 0.25, 0.75, 1, 1]])
    npt.assert_allclose(sig_win.time, time_win)


def test_time_window_left():
    """Test window options left."""
    sig = pyfar.Signal(np.ones(7), 1)
    # Odd number of samples, crop='none'
    sig_win = dsp.time_window(
        sig, window='triang', interval=[2, 4], shape='left', crop='none')
    time_win = np.array([[0, 0, 0.25, 0.75, 1, 1, 1]])
    npt.assert_allclose(sig_win.time, time_win)
    # Even number of samples, crop='none'
    sig_win = dsp.time_window(
        sig, window='triang', interval=[2, 5], shape='left', crop='none')
    time_win = np.array([[0, 0, 1/6, 3/6, 5/6, 1, 1]])
    npt.assert_allclose(sig_win.time, time_win)
    # crop -> 'end'
    sig_win = dsp.time_window(
        sig, window='triang', interval=[2, 5], shape='left', crop='end')
    time_win = np.array([[0, 0, 1/6, 3/6, 5/6, 1, 1]])
    npt.assert_allclose(sig_win.time, time_win)
    # crop -> 'window'
    sig_win = dsp.time_window(
        sig, window='triang', interval=[2, 5], shape='left', crop='window')
    time_win = np.array([[1/6, 3/6, 5/6, 1, 1]])
    npt.assert_allclose(sig_win.time, time_win)


def test_time_window_right():
    """Test window options right."""
    sig = pyfar.Signal(np.ones(7), 1)
    # Odd number of samples, crop='none'
    sig_win = dsp.time_window(
        sig, window='triang', interval=[2, 4], shape='right', crop='none')
    time_win = np.array([[1, 1, 1, 0.75, 0.25, 0, 0]])
    npt.assert_allclose(sig_win.time, time_win)
    # Even number of samples, crop='none'
    sig_win = dsp.time_window(
        sig, window='triang', interval=[2, 5], shape='right', crop='none')
    time_win = np.array([[1, 1, 1, 5/6, 3/6, 1/6, 0]])
    npt.assert_allclose(sig_win.time, time_win)
    # crop -> 'end'
    sig_win = dsp.time_window(
        sig, window='triang', interval=[2, 5], shape='right', crop='end')
    time_win = np.array([[1, 1, 1, 5/6, 3/6, 1/6]])
    npt.assert_allclose(sig_win.time, time_win)
    # crop -> 'window'
    sig_win = dsp.time_window(
        sig, window='triang', interval=[2, 5], shape='right', crop='window')
    time_win = np.array([[1, 1, 1, 5/6, 3/6, 1/6]])
    npt.assert_allclose(sig_win.time, time_win)


def test_time_window_interval_four_values():
    """Test time_window with four values given in interval."""
    sig = pyfar.Signal(np.ones(9), 1)
    sig_win = dsp.time_window(
        sig, window='triang', interval=[1, 3, 6, 7], crop='none')
    time_win = np.array([[0, 0.25, 0.75, 1, 1, 1, 1, 0.5, 0]])
    npt.assert_allclose(sig_win.time, time_win)
    sig = pyfar.Signal(np.ones(10), 1)
    sig_win = dsp.time_window(
        sig, window='triang', interval=[1, 3, 6, 7], crop='none')
    time_win = np.array([[0, 0.25, 0.75, 1, 1, 1, 1, 0.5, 0, 0]])
    npt.assert_allclose(sig_win.time, time_win)


def test_time_window_multichannel():
    """Test time_window of multichannel signal."""
    time = np.array(
        [[[1, 1, 1, 1], [2, 2, 2, 2]], [[3, 3, 3, 3], [4, 4, 4, 4]]])
    sig = pyfar.Signal(time, 1)
    sig_win = dsp.time_window(
        sig, window='triang', interval=[1, 2], shape='symmetric',
        crop='window')
    time_win = np.array(
        [[[0.5, 0.5], [1, 1]], [[1.5, 1.5], [2, 2]]])
    npt.assert_allclose(sig_win.time, time_win)


@pytest.mark.parametrize("crop", ['none', 'window', 'end'])
def test_time_window_return_window(crop):
    """Test return window parameter."""
    sig = pyfar.Signal(np.ones(10), 44100)
    sig_win, win = dsp.time_window(
        sig, interval=(4, 8), crop=crop, return_window=True)
    assert isinstance(win, pyfar.Signal)
    assert sig_win.sampling_rate == win.sampling_rate
    npt.assert_allclose(sig_win.time, win.time)
    assert 'interval=(4, 8)' in win.comment
    assert "window='hann'," in win.comment
    assert "shape='symmetric'," in win.comment
    assert "unit='samples'," in win.comment
    assert f"crop='{crop}'" in win.comment
    assert 'Time window with parameters' in win.comment


def test_time_window_return_window_error():
    """Test return window with non bool parameter."""
    sig = pyfar.Signal(np.ones(10), 44100)
    with pytest.raises(TypeError, match="boolean"):
        dsp.time_window(sig, interval=(4, 8), return_window='a')


def test_time_crop_signal_types():
    """
    Raise TypeError if `signal` is not a pyfar.Signal or pyfar.TimeData
    instance.
    """
    signal = "signal"
    with pytest.raises(TypeError, match='has to be of type'):
        dsp.time_crop(signal, interval=(1, 2))


@pytest.mark.parametrize("signal", [pyfar.Signal(np.ones(10), 2),
                                     pf.TimeData([1, 2], [1, 2])])
@pytest.mark.parametrize("interval", [(1, 2), [1, 2], np.array([1, 2])])
def test_time_crop_interval_types(signal, interval):
    """Accept list, tuple or np.array for `interval`."""
    dsp.time_crop(signal, interval)


@pytest.mark.parametrize("signal", [pyfar.Signal(np.ones(10), 2),
                                     pf.TimeData([1, 2], [1, 2])])
def test_time_crop_interval_type_error(signal):
    """Raise ValueError if the `interval` is of the wrong data type."""
    with pytest.raises(TypeError, match='has to be of type'):
        dsp.time_crop(signal, interval=5)


@pytest.mark.parametrize("signal", [pyfar.Signal(np.ones(10), 2),
                                     pf.TimeData([1, 2], [1, 2])])
def test_time_crop_interval_order_error(signal):
    """Raise ValueError if `interval` start value >= end value."""
    with pytest.raises(ValueError, match='smaller than the end point'):
        dsp.time_crop(signal, interval=[2, 1])


@pytest.mark.parametrize("signal", [pyfar.Signal(np.ones(10), 2),
                                     pf.TimeData([1, 2], [1, 2])])
def test_time_crop_interval_entries_error(signal):
    """Raise ValueError if `interval` does not contain exactly two entries."""
    with pytest.raises(ValueError, match = '2 entries'):
        dsp.time_crop(signal, interval=[1, 2, 3])


@pytest.mark.parametrize("signal", [pyfar.Signal(np.ones(10), 2),
                                     pf.TimeData([1, 2], [1, 2])])
def test_time_crop_interval_boundaries_errors(signal):
    """Raise ValueError if `interval` has negative values."""
    with pytest.raises(ValueError, match='boundaries must be non-negative'):
        dsp.time_crop(signal, interval=[-1, 0])
    with pytest.raises(ValueError, match='boundaries must be non-negative'):
        dsp.time_crop(signal, interval=[-2, -1])


@pytest.mark.parametrize("signal", [pyfar.Signal(np.ones(10), 2),
                                     pf.TimeData([1, 2], [1, 2])])
def test_time_crop_unit_error(signal):
    """Raise ValueError for invalid `unit` argument."""
    with pytest.raises(ValueError, match="but has to be 'samples' or 's'"):
        dsp.time_crop(signal, interval = [0, 6], unit='seconds')
    with pytest.raises(ValueError, match= "but has to be 'samples' or 's'"):
        dsp.time_crop(signal, interval = [0, 6], unit=2)


@pytest.mark.parametrize(("interval", "unit"), [([1.7, 3.8], 's'),
                                                ([1, 3], 'samples')])
def test_time_crop_time_data(interval, unit):
    """
    Test the `time_crop` function with a signal of type pf.TimeData
    and different units.
    """
    signal = pf.TimeData([10, 20, 30, 40], [1.5, 2.1, 3.2, 3.7])
    cropped = dsp.time_crop(signal, interval, unit)
    assert (cropped.time == np.array((20, 30, 40))).all()
    assert (cropped.times == np.array((2.1, 3.2, 3.7))).all()


@pytest.mark.parametrize(("interval", "unit"), [([0.0209, 0.021], 's'),
                                                ([922, 926], 'samples')])
def test_time_crop_signal(interval, unit):
    """
    Test the `time_crop` function with a signal of type pf.Signal
    and different units.
    """
    signal = pf.signals.sine(100, 44100)
    cropped = dsp.time_crop(signal, interval, unit)
    right_time = (np.array((0.5395507432, 0.5514913743, 0.5633200581,
                             0.5750343933, 0.5866320022)))
    assert np.allclose(right_time, cropped.time)


@pytest.mark.parametrize("signal", [pf.signals.sine(100, 44100),
                                     pf.TimeData([1, 2], [4, 5])])
def test_time_crop_unit_seconds_error(signal):
    """
    Raise ValueError if the unit is 's' and if the interval
    is out of the limits of signal.times.
    """
    with pytest.raises(ValueError, match='Interval is out of' \
    ' the boundaries'):
        dsp.time_crop(signal, interval=[2, 3], unit='s')

@pytest.mark.parametrize("signal", [pyfar.Signal(np.ones((1,1,10)), 2),
                                     pf.TimeData(np.ones((1,1,3)), [1, 2, 3])])
def test_time_crop_multidim(signal):
    """
    Test the `time_crop` function with a multi-dimensional signal.
    """
    cropped = dsp.time_crop(signal, interval=[1, 2], unit='samples')
    assert cropped.n_samples == 2
    assert cropped.cshape == signal.cshape

def test_kaiser_window_beta():
    """Test function call."""
    A = 51
    beta = dsp.kaiser_window_beta(A)
    beta_true = 0.1102*(A-8.7)
    assert beta == beta_true
    A = 30
    beta = dsp.kaiser_window_beta(A)
    beta_true = 0.5842*(A-21)**0.4+0.07886*(A-21)
    assert beta == beta_true
    A = 10
    beta = dsp.kaiser_window_beta(A)
    beta_true = 0.0
    assert beta == beta_true


def test_minimum_phase_against_reference():
    # tests are separated since their reliability depends on the type of
    # filters. The homomorphic method works best for filters with odd numbers
    # of taps. Hilbert_2 approximates the ideal minimum phase
    input_data = [0, 0, 0, 0, 1, 0, 0, 0, 0]
    output = [1, 0, 0, 0, 0]
    min_phase = pyfar.dsp.minimum_phase(
        pyfar.Signal(input_data, 44100))

    npt.assert_allclose(
        min_phase.time.flatten(), np.array(output, dtype=float),
        rtol=1e-10, atol=1e-10)


def test_minimum_phase_nfft():

    with pytest.raises(ValueError, match="n_fft is 5 but must be at least 6"):
        pf.dsp.minimum_phase(pf.Signal([0, 1, 0, 0, 0, 0], 44100), 5)


def test_minimum_phase_truncation():
    # test truncation parameter
    n_samples = 9
    imp_minphase = pyfar.dsp.minimum_phase(
        pyfar.signals.impulse(n_samples), truncate=False)

    assert imp_minphase.n_samples == n_samples


def test_minimum_phase_multidim():
    # test multidim (only shape is tested because output is tested above)
    n_samples = 8
    imp_linphase = pyfar.signals.impulse(
        n_samples+1, delay=int(n_samples/2), amplitude=np.ones((2, 3)))
    imp_minphase = pyfar.dsp.minimum_phase(
        imp_linphase, truncate=False)

    imp_zerophase = pyfar.signals.impulse(
        n_samples+1, amplitude=np.ones((2, 3)))

    npt.assert_allclose(imp_minphase.time, imp_zerophase.time, atol=1e-10)


def test_minimum_phase_complex():
    """
    Test if a complex minimum phase FIR filter is recovered from a complex
    non-minimum phase FIR filter with the same magnitude response.
    """
    zeros = [.5j, -.3 + .2j]
    h_min = np.poly(zeros)
    # mirror the first zero to the outside of the unit circle and scale the
    # filter to keep the magnitude response
    h_max = np.poly([1 / np.conj(zeros[0]), zeros[1]]) * np.abs(zeros[0])

    # zero padding is required to avoid errors from sampling the magnitude
    # spectrum in the linear phase step of minimum_phase
    n_samples = 65
    signal = pf.Signal(
        np.pad(h_max, (0, n_samples - h_max.size)), 44100, is_complex=True)
    min_phase = pf.dsp.minimum_phase(signal)

    assert min_phase.complex
    expected = np.pad(h_min, (0, min_phase.n_samples - h_min.size))
    npt.assert_allclose(min_phase.time[0], expected, atol=1e-12)


@pytest.mark.parametrize("is_complex", [False, True])
def test_impulse_response_delay(is_complex):
    """Test delay of an ideal impulse."""
    n_samples = 2**10
    snr = 60
    start_sample = np.array([24])

    ir = pf.signals.impulse(n_samples, delay=start_sample)
    noise = pf.signals.noise(n_samples, rms=10**(-snr/20), seed=1)
    if is_complex:
        ir.fft_norm = 'none'
        noise.fft_norm = 'none'
        ir.complex = is_complex

    start_sample_est = dsp.find_impulse_response_delay(ir)
    npt.assert_allclose(start_sample_est, start_sample, atol=1e-6)

    ir_awgn = ir + noise
    start_sample_est = dsp.find_impulse_response_delay(ir_awgn)
    npt.assert_allclose(start_sample_est, start_sample, atol=1e-2)


@pytest.mark.parametrize('sign', [1, -1])
def test_impulse_response_delay_sinc(sign):
    """Test delay of a band-limited sinc function shifted by 1/2 samples."""
    sr = 44100
    n_samples = 128
    samples = np.arange(n_samples)
    delay_samples = n_samples // 2 + 1/2

    sinc = np.sinc(samples - delay_samples)
    win = sgn.get_window('hann', n_samples, fftbins=False)

    # Impulse responses with large negative peaks require special handling in
    # `find_impulse_response_delay`. This makes tests the special case.
    sinc *= sign

    ir = pf.Signal(sinc*win, sr)
    start_samples = pf.dsp.find_impulse_response_delay(ir)
    npt.assert_allclose(start_samples, delay_samples, atol=1e-3, rtol=1e-4)


def test_impulse_response_delay_issue_940() -> None:
    """Tests for RankWarning in find_impulse_response_delay."""

    # Excerpt of FABIAN data: hato=0, impulse_response[6062,1], samples 27:34
    FABIAN_RANKWARNING_EXCERPT = [
        0.3407039517121523,
        1.1500420942968828,
        0.585657128821697,
        0.6286972629823807,
        0.49017625565202205,
        -1.0273296093527513,
        -0.4464563950932513,
    ]

    ir = pf.Signal(FABIAN_RANKWARNING_EXCERPT, 44100)

    with warnings.catch_warnings(record=True) as utils_warnings:
        warnings.simplefilter("always")
        delay = pf.dsp.find_impulse_response_delay(ir)

    assert not any(
        type(w.message).__name__ == "RankWarning" for w in utils_warnings
    ), "RankWarning should not be emitted for this data!"
    assert delay.shape == (1,)


def test_impulse_response_delay_ignores_negative_gradient_crossing():
    """Zero crossing search uses the nearest positive-gradient crossing."""
    from pyfar.dsp.dsp import _estimate_zero_crossing

    lags = np.arange(5)
    values = np.array([1, -1, -0.5, 0.5, 1])

    root = _estimate_zero_crossing(lags, values, argmax=1, order=1)

    npt.assert_allclose(root, 2.5)


def test_impulse_response_delay_multidim():
    """Ideal multi-dimensional Signal of ideal impulses."""
    n_samples = 2**10
    snr = 60

    start_sample = [[14, 12, 16], [24, 5, 43]]
    ir = pf.signals.impulse(n_samples, delay=start_sample)

    noise = pf.signals.noise(n_samples, rms=10**(-snr/20), seed=1)

    ir_awgn = ir + noise
    start_sample_est = dsp.find_impulse_response_delay(ir_awgn)

    npt.assert_allclose(start_sample_est, start_sample, atol=1e-2)


@pytest.mark.parametrize("shape", [(4, 1), (1, 4), (1, ), (1, 1)])
def test_impulse_response_delay_cshape(shape):
    """
    Test if find_impulse_response_delay function keeps cshape of signals of
    shape `m x n` with `m = 1` or `n = 1`.
    """
    ir = pf.signals.impulse(256, 24, np.ones(shape))
    start_sample = dsp.find_impulse_response_delay(ir)

    assert start_sample.shape == ir.cshape


def test_impulse_response_start_insufficient_snr():
    n_samples = 2**9
    snr = 15

    ir = pf.signals.impulse(n_samples, 20)
    noise = pf.signals.noise(n_samples, rms=10**(-snr/20))
    ir_noise = ir + noise

    with pytest.warns(UserWarning, match='The SNR'):
        dsp.find_impulse_response_start(ir_noise)


def test_impulse_response_start():
    n_samples = 2**10
    ir = np.zeros(n_samples)
    snr = 60

    rng = np.random.default_rng()
    rand = rng.standard_normal((n_samples))
    noise = pf.Signal(rand * 10**(-snr/20), 44100)

    start_sample = 24
    ir[start_sample] = 1

    ir = pf.Signal(ir, 44100)

    start_sample_est = dsp.find_impulse_response_start(ir)
    assert start_sample_est.dtype == int
    assert start_sample_est == start_sample - 1

    ir_awgn = ir + noise
    start_sample_est = dsp.find_impulse_response_start(ir_awgn)
    assert start_sample_est == start_sample - 1


def test_impulse_response_theshold():
    n_samples = 2**10
    ir = np.zeros(n_samples)

    start_sample = 24
    ir[start_sample] = 1
    ir[start_sample-4:start_sample] = 10**(-5/10)

    ir = pf.Signal(ir, 44100)

    start_sample_est = dsp.find_impulse_response_start(ir, threshold=20)
    assert start_sample_est == start_sample - 4 - 1


def test_impulse_response_train():
    n_samples = 256
    # The start_sample is the last first below the threshold
    start_sample = 25
    delays = np.array([14, 22, 26, 30, 33])
    amplitudes = np.array([-40, -21, -6, 0, -9], dtype=float)

    ir = pf.signals.impulse(n_samples, delays, 10**(amplitudes/20))
    ir.time = np.sum(ir.time, axis=0)
    awgn = pf.signals.noise(n_samples, rms=10**(-60/20))
    ir += awgn

    start_sample_est = dsp.find_impulse_response_start(ir, threshold=20)

    assert start_sample_est == start_sample


def test_impulse_response_start_multidim():
    n_samples = 2**10
    n_channels = 3
    ir = np.zeros((n_channels, n_samples))

    snr = 60

    rng = np.random.default_rng()
    rand = rng.standard_normal((n_channels, n_samples))
    noise = pf.Signal(
        rand * 10**(-snr/20), 44100)

    start_sample = [24, 5, 43]
    ir[[0, 1, 2], start_sample] = 1

    ir = pf.Signal(ir, 44100)

    ir_awgn = ir + noise
    start_sample_est = dsp.find_impulse_response_start(ir_awgn)

    npt.assert_allclose(start_sample_est, np.array(start_sample) - 1)

    ir = np.zeros((2, n_channels, n_samples))

    rng = np.random.default_rng()
    rand = rng.standard_normal((2, n_channels, n_samples))
    noise = pf.Signal(
        rand * 10**(-snr/20), 44100)

    start_sample_1 = [24, 5, 43]
    ir[0, [0, 1, 2], start_sample_1] = 1
    start_sample_2 = [14, 12, 16]
    ir[1, [0, 1, 2], start_sample_2] = 1

    ir = pf.Signal(ir, 44100)

    start_samples = np.vstack((start_sample_1, start_sample_2))

    ir_awgn = ir + noise
    start_sample_est = dsp.find_impulse_response_start(ir_awgn)

    npt.assert_allclose(start_sample_est, start_samples - 1)


@pytest.mark.parametrize("shape", [(4, 1), (1, 4), (1, ), (1, 1)])
def test_impulse_response_start_cshape(shape):
    """
    Test if find_impulse_response_start function keeps cshape of signals of
    shape `m x n` with `m = 1` or `n = 1`.
    """
    ir = pf.signals.impulse(256, 24, np.ones(shape))
    start_sample = dsp.find_impulse_response_start(ir)

    assert start_sample.shape == ir.cshape


def test_impulse_response_start_multidim_complex():
    n_samples = 2**10
    n_channels = 3
    ir = np.zeros((n_channels, n_samples), dtype=complex)

    snr = 60
    rng = np.random.default_rng()
    noise = pf.Signal(
        rng.standard_normal((n_channels, n_samples)) * 10**(-snr/20), 44100)

    start_sample_real = [24, 5, 43]
    ir[[0, 1, 2], start_sample_real] = 1

    start_sample_imag = [14, 3, 20]
    ir[[0, 1, 2], start_sample_imag] = 1j

    ir = pf.Signal(ir, 44100, is_complex=True)

    ir_awgn = ir + noise
    start_sample_est = dsp.find_impulse_response_start(ir_awgn)

    npt.assert_allclose(start_sample_est[0, :],
                        np.array(start_sample_real) - 1)
    npt.assert_allclose(start_sample_est[1, :],
                        np.array(start_sample_imag) - 1)

    ir = np.zeros((2, n_channels, n_samples), dtype=complex)
    rng = np.random.default_rng()
    noise = pf.Signal(
        rng.standard_normal((n_channels, n_samples)) * 10**(-snr/20), 44100)

    start_sample_real_1 = [24, 5, 43]
    start_sample_imag_1 = [14, 3, 20]
    ir[0, [0, 1, 2], start_sample_real_1] = 1
    ir[0, [0, 1, 2], start_sample_imag_1] = 1j
    start_sample_real_2 = [14, 12, 16]
    start_sample_imag_2 = [35, 7, 3]
    ir[1, [0, 1, 2], start_sample_real_2] = 1
    ir[1, [0, 1, 2], start_sample_imag_2] = 1j

    ir = pf.Signal(ir, 44100, is_complex=True)

    start_samples_real = np.vstack((start_sample_real_1, start_sample_real_2))
    start_samples_imag = np.vstack((start_sample_imag_1, start_sample_imag_2))

    ir_awgn = ir + noise
    start_sample_est = dsp.find_impulse_response_start(ir_awgn)

    npt.assert_allclose(start_sample_est[0, :, :], start_samples_real - 1)
    npt.assert_allclose(start_sample_est[1, :, :], start_samples_imag - 1)


def test_convolve_default():
    x = pf.Signal([1, 0.5, 0.25, 0], 44100)
    y = pf.Signal([1, -1, 0], 44100)

    res = dsp.convolve(x, y)
    desired = np.array([[1, -0.5, -0.25, -0.25, 0, 0]])
    np.testing.assert_allclose(res.time, desired, atol=1e-10)


def test_convolve_complex():
    """Test dsp.convolve with complex signals with default parameters."""
    x = pf.Signal([1, 0.5, 0.25, 0], 44100, is_complex=True)
    y = pf.Signal([1, -1, 0], 44100, is_complex=True)

    res = dsp.convolve(x, y)
    desired = np.array([[1, -0.5, -0.25, -0.25, 0, 0]], dtype='complex')
    np.testing.assert_allclose(res.time, desired, atol=1e-10)


def test_convolve_sampling_rate_error():
    x = pf.Signal([1, 0.5, 0.25, 0], 44100)
    y = pf.Signal([1, 0.5, 0.25, 0], 48000)

    with pytest.raises(ValueError, match="sampling rates"):
        dsp.convolve(x, y)


def test_convolve_fft_norm_error():
    x = pf.Signal([1, 0.5, 0.25, 0], 44100, fft_norm='unitary')
    y = pf.Signal([1, 0.5, 0.25, 0], 44100, fft_norm='amplitude')

    with pytest.raises(ValueError, match="fft_norm"):
        dsp.convolve(x, y)


@pytest.mark.parametrize("method", ['overlap_add', 'fft'])
@pytest.mark.parametrize(("mode", "desired"), [
    ('full', np.array([[1, -0.5, 0.1, -0.35, -0.05, 0.01]])),
    ('cut', np.array([[1, -0.5, 0.1, -0.35]])),
    ('cyclic', np.array([[0.95, -0.49, 0.1, -0.35]]))])
def test_convolve_mode_and_method(method, mode, desired):
    x = pf.Signal([1, 0.5, 0.5, 0.1], 44100)
    y = pf.Signal([1, -1, 0.1], 44100)
    res = dsp.convolve(x, y, mode=mode, method=method)
    np.testing.assert_allclose(res.time, desired, atol=1e-10)


@pytest.mark.parametrize("method", ['overlap_add', 'fft'])
@pytest.mark.parametrize(("mode", "desired"), [
    ('full', np.array([[1, -0.5, 0.1, -0.35, -0.05, 0.01]], dtype='complex')),
    ('cut', np.array([[1, -0.5, 0.1, -0.35]], dtype='complex')),
    ('cyclic', np.array([[0.95, -0.49, 0.1, -0.35]], dtype='complex'))])
def test_convolve_mode_and_method_complex(method, mode, desired):
    """Test convolve with complex signals with various methods and modes."""
    x = pf.Signal([1, 0.5, 0.5, 0.1], 44100, is_complex=True)
    y = pf.Signal([1, -1, 0.1], 44100, is_complex=True)
    res = dsp.convolve(x, y, mode=mode, method=method)
    np.testing.assert_allclose(res.time, desired, atol=1e-10)


@pytest.mark.parametrize("method", ['overlap_add', 'fft'])
@pytest.mark.parametrize(("mode", "desired"), [
    ('full', np.array([[1, -0.5, 0.1, -0.35, -0.05, 0.01]], dtype='complex')),
    ('cut', np.array([[1, -0.5, 0.1, -0.35]], dtype='complex')),
    ('cyclic', np.array([[0.95, -0.49, 0.1, -0.35]], dtype='complex'))])
def test_convolve_mode_and_method_real_complex(method, mode, desired):
    """Test convolve with complex signals with various methods and modes."""
    x = pf.Signal([1, 0.5, 0.5, 0.1], 44100, is_complex=False)
    y = pf.Signal([1, -1, 0.1], 44100, is_complex=True)
    res = dsp.convolve(x, y, mode=mode, method=method)
    np.testing.assert_allclose(res.time, desired, atol=1e-10)


@pytest.mark.parametrize("method", ['overlap_add', 'fft'])
@pytest.mark.parametrize("mode", ['full', 'cut', 'cyclic'])
@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("n_samples", [1, 4])
@pytest.mark.parametrize("is_complex", [False, True])
def test_convolve_single_sample(method, mode, swap, n_samples, is_complex):
    """Test all convolution modes where one signal has a single sample."""
    data = np.array([1., -.5, .25, 2.])[:n_samples]
    data = np.stack((data, -data))[:, np.newaxis, :]
    gains = np.array([[0.], [1.], [.25]])
    if is_complex:
        gains = gains * (1 + 1j)
    signal = pf.Signal(data, 44100, fft_norm='unitary')
    kernel = pf.Signal(gains, 44100, is_complex=is_complex)
    operands = (kernel, signal) if swap else (signal, kernel)
    result = dsp.convolve(*operands, mode=mode, method=method)
    np.testing.assert_allclose(result.time, data * gains, atol=1e-14)
    assert result.n_samples == n_samples
    assert result.sampling_rate == signal.sampling_rate
    assert result.fft_norm == signal.fft_norm
    assert result.complex == is_complex


def test_convolve_mismatching_cdims():
    """
    Test if convolve works with broadcastable signals with different cdims.
    """
    # generate and convolve signals
    signal_a = pf.signals.impulse(1, amplitude=np.atleast_2d([1, 2]))
    signal_b = pf.Signal([1, -1], 44100)
    result = pf.dsp.convolve(signal_a, signal_b)
    # check the result
    npt.assert_almost_equal(result.time[0, 0].flatten(), [1, -1])
    npt.assert_almost_equal(result.time[0, 1].flatten(), [2, -2])


def test_convolve_mode_error():
    x = pf.Signal([1, 0.5, 0.25, 0], 44100)
    y = pf.Signal([1, -1, 0], 44100)

    with pytest.raises(ValueError, match='Invalid mode'):
        dsp.convolve(x, y, mode='invalid')


def test_convolve_method_error():
    x = pf.Signal([1, 0.5, 0.25, 0], 44100)
    y = pf.Signal([1, -1, 0], 44100)

    with pytest.raises(ValueError, match='Invalid method'):
        dsp.convolve(x, y, method='invalid')
