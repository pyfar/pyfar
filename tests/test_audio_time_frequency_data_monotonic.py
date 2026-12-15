import numpy as np
import numpy.testing as npt
import pytest

from pyfar import FrequencyData, TimeData


@pytest.mark.parametrize("data_type", [TimeData, FrequencyData])
@pytest.mark.parametrize(
    "times_freqs",
    [
        np.array([9, 2], dtype=np.uint64),
        np.array([np.iinfo(np.int64).max, -2], dtype=np.int64),
    ],
    ids=["unsigned", "signed-overflow"],
)
def test_decreasing_integer_times_or_frequencies(data_type, times_freqs):
    """Test ValueError for decreasing times or frequencies, including overflow
    when subtracting the integer values.
    """
    with pytest.raises(ValueError, match="increasing"):
        data_type([1, 2], times_freqs)


@pytest.mark.parametrize("frequencies", [[[400, 200]], [[400, 400]]])
def test_frequency_data_non_increasing_2d_frequencies(frequencies):
    """Test ValueError for decreasing or equal frequencies."""
    with pytest.raises(ValueError, match="increasing"):
        FrequencyData([1, 2], frequencies)


@pytest.mark.parametrize(("data_type", "attr"), [
    (TimeData, "times"), (FrequencyData, "frequencies"),
])
@pytest.mark.parametrize("times_freqs", [
    [[2, 9]],
    [4],
    np.array([np.iinfo(np.int64).min, np.iinfo(np.int64).max]),
])
def test_increasing_times_or_frequencies_unchanged(
        data_type, attr, times_freqs):
    """Test that valid times or frequencies retain their values and dtype."""
    expected = np.asarray(times_freqs).ravel()
    result = getattr(data_type(np.ones(expected.size), times_freqs), attr)
    assert result.shape == expected.shape
    assert result.dtype == expected.dtype
    npt.assert_array_equal(result, expected)
