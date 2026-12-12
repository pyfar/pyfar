import pyfar as pf
from pyfar.dsp import spectrogram
import pytest
import numpy as np
import numpy.testing as npt


def test_assertions(sine):
    """Test assertions due to wrong input data."""

    with pytest.raises(
            TypeError, match="Input data has to be of type: Signal."):
        spectrogram([1, 2, 3])

    with pytest.raises(
            ValueError, match="window_length exceeds signal length"):
        spectrogram(pf.Signal(1, 44100))

    with pytest.raises(TypeError, match="The normalize parameter"):
        spectrogram(sine, normalize=1)


def test_return_values():
    """Test return values of the spectrogram with default parameters."""
    # test signal and spectrogram
    signal = pf.signals.sine(256, 2*1024, sampling_rate=1024)
    signal.fft_norm = 'amplitude'
    freqs, times, spectro = pf.dsp.spectrogram(signal,  window='rect')

    # check frequencies and times
    npt.assert_allclose(freqs, np.arange(513))
    npt.assert_allclose(times, [0, 512/1024, 1])

    # check middle slice
    npt.assert_allclose(spectro[0, :256, 1], 0, atol=1e-13)
    npt.assert_allclose(spectro[0, 256, 1], 1, atol=1e-13)
    npt.assert_allclose(spectro[0, 257:, 1], 0, atol=1e-13)


def test_return_values_complex():
    """Test return values of the spectrogram with default parameters."""
    # test signal and spectrogram
    signal = pf.signals.sine(256, 2*1024, sampling_rate=1024)
    signal.fft_norm = "none"
    signal.complex = True
    signal.fft_norm = 'amplitude'
    freqs, times, spectro = pf.dsp.spectrogram(signal,  window='rect')

    # check frequencies and times
    npt.assert_allclose(freqs,
                        np.concatenate((np.arange(-512, 0),
                                        np.arange(0, 512))))
    npt.assert_allclose(times, [0, 512/1024, 1])

    # A real sine in a two-sided spectrum has half its amplitude
    # at each of the positive and negative frequencies.
    expected = np.zeros_like(spectro)
    expected[0, [256, 768], :] = .5
    npt.assert_allclose(spectro, expected, atol=1e-13)


@pytest.mark.parametrize('length', [63, 64])
@pytest.mark.parametrize('frames', [1, 3])
def test_spectrogram_amplitude(length, frames):
    """Apply one-sided scaling to frequency bins in every frame."""
    time = np.arange(frames * length)
    signal = pf.Signal(np.cos(2*np.pi*5*time/length), 6400,
                       fft_norm='amplitude')
    _, _, result = spectrogram(signal, window='rect', window_length=length,
                               window_overlap_fct=0)
    npt.assert_allclose(result[0, 5, :], 1)


@pytest.mark.parametrize('length', [63, 64])
@pytest.mark.parametrize('normalize', [True, False])
def test_complex_spectrogram_channels(length, normalize):
    """Keep distinct signed tones aligned with their channels."""
    bins = np.array([5, -11])
    time = np.arange(3 * length)
    data = np.exp(2j*np.pi*bins[:, None]*time/length)
    signal = pf.Signal(data, 6400, is_complex=True, fft_norm='amplitude')
    freqs, _, result = spectrogram(
        signal, window='rect', window_length=length, window_overlap_fct=0,
        normalize=normalize)
    peaks = freqs[np.argmax(result, axis=-2)]
    npt.assert_allclose(peaks, np.tile(bins[:, None]*6400/length, (1, 3)))
    npt.assert_allclose(result.max(axis=-2), 1 if normalize else length)


@pytest.mark.parametrize(("window", "value"), [
    ('rect', [0, 1, 0]),         # rect window does not spread energy
    ('hann', [.5, 1, .5])])      # hann window spreads energy
def test_window(window, value):
    """Test return values of the spectrogram with default parameters."""
    # test signal and spectrogram
    signal = pf.signals.sine(256, 2*1024, sampling_rate=1024)
    signal.fft_norm = 'amplitude'
    _, _, spectro = pf.dsp.spectrogram(signal, window=window)

    # check middle slice
    npt.assert_allclose(spectro[0, 255:258, 1], value, atol=1e-13)


def test_normalize(sine):
    """Test normalize parameter."""
    sine.fft_norm = 'amplitude'
    assert pf.dsp.spectrogram(sine)[-1].max() < 1
    assert pf.dsp.spectrogram(sine, normalize=False)[-1].max() > 1


@pytest.mark.parametrize('shape', [(2, 1), (1, 2), (1,), (1, 1)])
def test_spectrogram_shape(shape):
    """Test cshape of spectrogram returns."""
    impulse = pf.signals.impulse(2048, 0, np.ones((shape)))
    freq, time, spectro = pf.dsp.spectrogram(impulse)

    assert spectro.shape == (*shape, *freq.shape, *time.shape)
    assert time.ndim == 1
    assert freq.ndim == 1

