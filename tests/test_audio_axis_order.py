import numpy as np
import numpy.testing as npt
import pytest

from pyfar import FrequencyData, TimeData


@pytest.mark.parametrize("constructor", [TimeData, FrequencyData])
@pytest.mark.parametrize(
    "axis",
    [
        np.array([9, 2], dtype=np.uint64),
        np.array([np.iinfo(np.int64).max, -2], dtype=np.int64),
    ],
    ids=["unsigned", "signed-overflow"],
)
def test_descending_integer_axis_is_rejected(constructor, axis):
    """Reject decreasing coordinates regardless of integer dtype."""
    with pytest.raises(ValueError, match="increasing"):
        constructor([1, 2], axis)


@pytest.mark.parametrize("axis", [[[400, 200]], [[400, 400]]])
def test_invalid_frequency_row_is_rejected(axis):
    """Validate ordering after flattening a single-row frequency grid."""
    with pytest.raises(ValueError, match="increasing"):
        FrequencyData([1, 2], axis)


@pytest.mark.parametrize(("constructor", "attr"), [
    (TimeData, "times"), (FrequencyData, "frequencies"),
])
@pytest.mark.parametrize("axis", [
    [[2, 9]],
    [4],
    np.array([np.iinfo(np.int64).min, np.iinfo(np.int64).max]),
])
def test_valid_coordinate_axis_keeps_values(constructor, attr, axis):
    """Accept increasing and singleton axes without converting coordinates."""
    expected = np.asarray(axis).ravel()
    result = getattr(constructor(np.ones(expected.size), axis), attr)
    npt.assert_array_equal(result, expected, strict=True)
