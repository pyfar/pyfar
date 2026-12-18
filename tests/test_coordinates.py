import numpy as np
import numpy.testing as npt
import pytest
import matplotlib.pyplot as plt

from pyfar.classes.coordinates import (sph2cart, cart2sph, cyl2cart)
from pyfar import (deg2rad, rad2deg)
from pyfar import Coordinates
import pyfar.classes.coordinates as coordinates


def test_coordinates_init():
    """Test initialization of empty coordinates object."""
    coords = Coordinates()
    assert isinstance(coords, Coordinates)


def test_coordinates_init_val():
    """Test initializing Coordinates with values of different type and size."""

    # test input: scalar
    c1 = 1
    # test input: 2 element vectors
    c2 = [1, 2]                        # list
    c3 = np.asarray(c2)                # flat np.array
    # test input: 3 element vector
    c6 = [1, 2, 3]
    # test input: 2D matrix
    c7 = np.array([[1, 2, 3], [1, 2, 3]])
    # test input: 3D matrix
    c8 = np.array([[[1, 2, 3], [1, 2, 3]],
                   [[1, 2, 3], [1, 2, 3]]])

    # tests that have to path
    # input scalar coordinate
    Coordinates(c1, c1, c1)
    # input list of coordinates
    Coordinates(c2, c2, c2)
    # input scalar and lists
    Coordinates(c1, c2, c2)
    # input flat np.arrays
    Coordinates(c3, c3, c3)
    # input non flat vectors
    # input 2D data
    Coordinates(c1, c1, c7)
    # input 3D data
    Coordinates(c1, c1, c8)
    # input (3,) and (2, 3) data
    Coordinates(c6, c6, c7)

    # tests that have to fail
    with pytest.raises(ValueError, match="shape mismatch"):
        Coordinates(c2, c2, c6)
    with pytest.raises(ValueError, match="shape mismatch"):
        Coordinates(c2, c2, c8)


def test_coordinates_init_val_and_comment():
    """Test initialization with comment."""
    coords = Coordinates(1, 1, 1, comment='try this')
    assert isinstance(coords, Coordinates)
    assert coords.comment == 'try this'


def test_coordinates_init_val_and_weights():
    """Test initialization with weights."""
    # correct number of weights
    coords = Coordinates([1, 2], 0, 0, weights=[.5, .5])
    assert isinstance(coords, Coordinates)
    npt.assert_allclose(coords.weights, [.5, .5])

    # incorrect number of weights
    with pytest.raises(AssertionError):
        Coordinates([1, 2], 0, 0, weights=.5)


def test_show():
    """Test if possible calls of show() pass."""
    coords = Coordinates([-1, 0, 1], 0, 0)
    # show without mask
    coords.show()
    # show with mask as list
    coords.show([1, 0, 1])
    # show with index as list
    coords.show([0, 1])
    # show with mask as ndarray
    coords.show(np.array([1, 0, 1], dtype=bool))
    # show with index as ndarray
    coords.show(np.array([0, 1], dtype=int))

    plt.close("all")


def test_setter_weights():
    """Test setting weights."""
    coords = Coordinates([1, 2], 0, 0)
    coords.weights = [.5, .5]
    assert (coords.weights == np.array([.5, .5])).all()


def test_setter_comment():
    """Test setting the comment."""
    coords = Coordinates()
    coords.comment = 'now this'
    assert coords.comment == 'now this'


def test_cshape():
    """Test the cshape attribute."""
    # empty
    coords = Coordinates()
    assert coords.cshape == (0,)
    # 2D points
    coords = Coordinates([1, 0], [1, 1], [0, 1])
    assert coords.cshape == (2,)
    # 3D points
    coords = Coordinates([[1, 2, 3], [4, 5, 6]], 1, 1)
    assert coords.cshape == (2, 3)


def test_cdim():
    """Test the cdim attribute."""
    # empty
    coords = Coordinates()
    assert coords.cdim == 0
    # 2D points
    coords = Coordinates([1, 0], 1, 1)
    assert coords.cdim == 1
    # 3D points
    coords = Coordinates([[1, 2, 3], [4, 5, 6]], 1, 1)
    assert coords.cdim == 2


def test_csize():
    """Test the csize attribute."""
    # 0 points
    coords = Coordinates()
    assert coords.csize == 0
    # two points
    coords = Coordinates([1, 0], 1, 1)
    assert coords.csize == 2
    # 6 points in two dimensions
    coords = Coordinates([[1, 2, 3], [4, 5, 6]], 1, 1)
    assert coords.csize == 6


def test_getitem():
    """Test getitem with different parameters."""
    # test without weights
    coords = Coordinates([1, 2], 0, 0)
    new = coords[0]
    assert isinstance(new, Coordinates)
    npt.assert_allclose(new.cartesian, np.atleast_2d([1, 0, 0]))

    # test with weights
    coords = Coordinates([1, 2], 0, 0, weights=[.1, .9])
    new = coords[0]
    assert isinstance(new, Coordinates)
    npt.assert_allclose(new.cartesian, np.atleast_2d([1, 0, 0]))
    assert new.weights == np.array(.1)

    # test with 3D array
    coords = Coordinates([[1, 2, 3, 4, 5], [2, 3, 4, 5, 6]], 0, 0)
    new = coords[0:1]
    assert isinstance(new, Coordinates)
    assert new.cshape == (1, 5)

    # test if sliced object stays untouched
    coords = Coordinates([0, 1], [0, 1], [0, 1])
    new = coords[0]
    new.x = 2
    assert coords.cshape == (2,)
    npt.assert_allclose(coords.cartesian[0], np.array([0, 0, 0]))



@pytest.mark.parametrize(("rot_type", "rot"), [
    ('quat', [0, 0, 1 / np.sqrt(2), 1 / np.sqrt(2)]),
    ('matrix',  [[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
    ('rotvec', [0, 0, 90]),
    ('z', 90)])
def test_rotation(rot_type, rot):
    """Test rotation with different formats."""
    c = Coordinates(1, 0, 0)
    c.rotate(rot_type, rot)
    npt.assert_allclose(c.cartesian, np.atleast_2d([0, 1, 0]), atol=1e-15)


def test_rotation_assertion():
    """Test rotation with unknown rotation type."""
    c = Coordinates(1, 0, 0)
    # test with unknown type
    match = "rotation must be 'quat', 'matrix', 'rotvec', or"
    with pytest.raises(ValueError, match=match):
        c.rotate('urgh', 90)


def test_inverse_rotation():
    """Test the inverse rotation."""
    xyz = np.concatenate((np.ones((2, 4, 1)),
                          np.zeros((2, 4, 1)),
                          np.zeros((2, 4, 1))), -1)
    c = Coordinates(xyz[..., 0].copy(), xyz[..., 1].copy(), xyz[..., 2].copy())
    c.rotate('z', 90)
    c.rotate('z', 90, inverse=True)
    npt.assert_allclose(c.cartesian, xyz, atol=1e-15)


def test_converters():
    """
    Test if converters can handle numbers (correctness of the conversion is
    tested in test_setter_and_getter_with_conversion).
    """
    coordinates.cart2sph(0, 0, 1)
    coordinates.sph2cart(0, 0, 1)
    coordinates.cart2cyl(0, 0, 1)
    coordinates.cyl2cart(0, 0, 1)


def test_disabled_property_slicing():
    """Test if slicing is disabled for properties."""
    x = [1, 1]
    coordinates = Coordinates(x, 0, 0)
    coordinates.x[0] = 0
    npt.assert_equal(coordinates.x, x)

    azimuth = [0, 0.3]
    coordinates = Coordinates.from_spherical_elevation(azimuth, 0, 1)
    coordinates.azimuth[0] = 1
    npt.assert_equal(coordinates.azimuth, azimuth)


@pytest.mark.parametrize(
    ("points_1", "points_2", "points_3", "actual", "expected"), [
        (1, 1, 1,                Coordinates(1, 1, -1),                 False),
        ([1, 1], [1, 1], [1, 1], Coordinates([1, 1], [1, 1], [1, 2]),   False),
        (
            [1, 1], [1, 1], [1, 1],
            Coordinates([1, 1.0], [1, 1.0], [1, 1]),
            True),
    ])
def test___eq___differInPoints(
        points_1, points_2, points_3, actual, expected):
    """This function checks against 3 different pairings of Coordinates."""
    coordinates = Coordinates(points_1, points_2, points_3)
    comparison = coordinates == actual
    assert comparison == expected


def test___eq___differInWeights_notEqual():
    coordinates = Coordinates(1, 2, 3, weights=.5)
    actual = Coordinates(1, 2, 3, weights=0.0)
    assert not coordinates == actual


def test___eq___differInShComment_notEqual():
    coordinates = Coordinates(1, 2, 3, comment="Madre mia!")
    actual = Coordinates(1, 2, 3, comment="Oh my woooooosh!")
    assert not coordinates == actual


def test___eq___differInShape():
    coordinates = Coordinates([1, 1], 2, 3)
    actual = Coordinates(1, 2, 3)
    assert not coordinates == actual


def test___eq___differInShape_empty():
    coordinates = Coordinates()
    actual = Coordinates(comment="Oh my woooooosh!")
    assert not coordinates == actual


def test_comment_setter_type_error():
    """Test setting the comment with a non-string type."""
    coords = Coordinates()
    with pytest.raises(TypeError, match="comment has to be of type string"):
        coords.comment = 123  # non-string type


def test_comment_setter_valid():
    """Test setting the comment with a valid string."""
    coords = Coordinates()
    coords.comment = 'This is a valid comment'
    assert coords.comment == 'This is a valid comment'


def test_comment_init():
    """Test initializing Coordinates with a comment."""
    coords = Coordinates(comment='Initial comment')
    assert coords.comment == 'Initial comment'


def test_comment_empty_string():
    """Test setting the comment to an empty string."""
    coords = Coordinates()
    coords.comment = ''
    assert coords.comment == ''


def test__check_empty():
    """Test the check_empty method."""
    coords = Coordinates()
    with pytest.raises(ValueError, match="Object is empty."):
        coords._check_empty()
    coords = Coordinates(1, 1, 1)
    coords._check_empty()


@pytest.mark.parametrize(
    ("values", "lower_limit", "upper_limit", "expected"),
    [
        (np.array([0, np.pi]), 0.0, np.pi, np.array([0, np.pi])),
        (np.array([np.pi+np.finfo(float).eps]), 0.0, np.pi, np.array([np.pi])),
        (np.array([0-np.finfo(float).eps]), 0.0, np.pi, np.array([0])),
    ],
)
def test_check_array_limits(values, lower_limit, upper_limit, expected):
    """Test _check_array_limits with valid inputs."""
    result = coordinates._check_array_limits(values, lower_limit, upper_limit)
    npt.assert_allclose(result, expected)


@pytest.mark.parametrize(
    ("values", "lower_limit", "upper_limit", "error"),
    [
        (np.array([0.1, 0.2, -0.3]), 0.0, 1.0, 'below'),
        (np.array([0.1, 0.2, 1.3]), 0.0, 1.0, 'above'),
    ],
)
def test_check_array_limits_raises_value_error(
        values, lower_limit, upper_limit, error):
    """Test _check_array_limits raises ValueError for out of range values."""
    with pytest.raises(ValueError, match=f"one or more values are {error}"):
        coordinates._check_array_limits(values, lower_limit, upper_limit)


def test___eq___copy():
    coordinates = Coordinates(1, 2, 3, comment="Madre mia!")
    actual = coordinates.copy()
    assert coordinates == actual


@pytest.mark.parametrize(
    ("x", "y", "z", "radius", "radius_z"), [
        (1, 0, 0, 1, 1),
        (-1, 0, 0, 1, 1),
        (0, 2, 0, 2, 2),
        (0, 3, 4, 5, 3),
        (0, 0, 0, 0, 0),
    ])
def test_getter_radii_from_cart(x, y, z, radius, radius_z):
    coords = Coordinates(x, y, z)
    np.testing.assert_allclose(coords.radius, radius, atol=1e-15)
    np.testing.assert_allclose(coords.rho, radius_z, atol=1e-15)


@pytest.mark.parametrize(
    ("x", "y", "z", "radius", "radius_z"), [
        (1, 0, 0, 1, 1),
        (-1, 0, 0, 1, 1),
        (0, 2, 0, 2, 2),
        (0, 3, 4, 5, 3),
        (0, 0, 0, 0, 0),
    ])
def test_setter_radii_from_cart(x, y, z, radius, radius_z):
    coords = Coordinates(0, 0, 0)
    coords.x = x
    coords.y = y
    coords.z = z
    np.testing.assert_allclose(coords.radius, radius, atol=1e-15)
    np.testing.assert_allclose(coords.rho, radius_z, atol=1e-15)


@pytest.mark.parametrize(
    ("x", "y", "z", "azimuth", "elevation"), [
        (1, 0, 0, 0, 0),
        (-1, 0, 0, np.pi, 0),
        (0, 1, 0, np.pi/2, 0),
        (0, -1, 0, 3*np.pi/2, 0),
        (0, 0, 1, 0, np.pi/2),
        (0, 0, -1, 0, -np.pi/2),
    ])
def test_getter_sph_top_from_cart(x, y, z, azimuth, elevation):
    coords = Coordinates(x, y, z)
    colatitude = np.pi/2 - elevation
    np.testing.assert_allclose(coords.azimuth, azimuth, atol=1e-15)
    np.testing.assert_allclose(coords.elevation, elevation, atol=1e-15)
    np.testing.assert_allclose(coords.colatitude, colatitude, atol=1e-15)
    np.testing.assert_allclose(
        coords.spherical_elevation,
        np.atleast_2d([azimuth, elevation, 1]), atol=1e-15)
    np.testing.assert_allclose(
        coords.spherical_colatitude,
        np.atleast_2d([azimuth, colatitude, 1]), atol=1e-15)
    coords = Coordinates(0, 5, 0)
    coords.azimuth = azimuth
    coords.elevation = elevation
    coords.radius = 1
    colatitude = np.pi/2 - elevation
    np.testing.assert_allclose(coords.x, x, atol=1e-15)
    np.testing.assert_allclose(coords.y, y, atol=1e-15)
    np.testing.assert_allclose(coords.z, z, atol=1e-15)


@pytest.mark.parametrize(
    ("x", "y", "z", "frontal", "upper"), [
        (0, 1, 0, 0, np.pi/2),
        (0, -1, 0, np.pi, np.pi/2),
        (0, 0, 1, np.pi/2, np.pi/2),
        (0, 0, -1, 3*np.pi/2, np.pi/2),
        (1, 0, 0, 0, 0),
        (-1, 0, 0, 0, np.pi),
    ])
def test_getter_sph_front_from_cart(x, y, z, frontal, upper):
    coords = Coordinates(x, y, z)
    np.testing.assert_allclose(coords.frontal, frontal, atol=1e-15)
    np.testing.assert_allclose(coords.upper, upper, atol=1e-15)
    np.testing.assert_allclose(
        coords.spherical_front, np.atleast_2d([frontal, upper, 1]), atol=1e-15)
    coords = Coordinates(0, 5, 0)
    coords.frontal = frontal
    coords.upper = upper
    coords.radius = 1
    np.testing.assert_allclose(coords.x, x, atol=1e-15)
    np.testing.assert_allclose(coords.y, y, atol=1e-15)
    np.testing.assert_allclose(coords.z, z, atol=1e-15)


@pytest.mark.parametrize(
    ("x", "y", "z", "lateral", "polar"), [
        (0, 1, 0, np.pi/2, 0),
        (0, -1, 0, -np.pi/2, 0),
        (0, 0, 1, 0, np.pi/2),
        (0, 0, -1, 0, -np.pi/2),
        (1, 0, 0, 0, 0),
        (-1, 0, 0, 0, np.pi),
    ])
def test_getter_sph_side_from_cart(x, y, z, lateral, polar):
    coords = Coordinates(x, y, z)
    np.testing.assert_allclose(coords.lateral, lateral, atol=1e-15)
    np.testing.assert_allclose(coords.polar, polar, atol=1e-15)
    np.testing.assert_allclose(
        coords.spherical_side, np.atleast_2d([lateral, polar, 1]), atol=1e-15)
    coords = Coordinates(0, 5, 0)
    coords.lateral = lateral
    coords.polar = polar
    coords.radius = 1
    np.testing.assert_allclose(coords.x, x, atol=1e-15)
    np.testing.assert_allclose(coords.y, y, atol=1e-15)
    np.testing.assert_allclose(coords.z, z, atol=1e-15)


# index, limits and name of the bounded angle for each spherical convention
SPHERICAL_LIMITED_ANGLES = [
    ("spherical_elevation", 1, -np.pi/2, np.pi/2, "elevation angle"),
    ("spherical_colatitude", 1, 0, np.pi, "colatitude angle"),
    ("spherical_side", 0, -np.pi/2, np.pi/2, "lateral angle"),
    ("spherical_front", 1, 0, np.pi, "upper angle"),
]


@pytest.mark.parametrize(("side", "direction"), [("below", -1), ("above", 1)])
@pytest.mark.parametrize(
    ("convention", "index", "lower_limit", "upper_limit", "_name"),
    SPHERICAL_LIMITED_ANGLES)
def test_spherical_setter_does_not_modify_input(
        convention, index, lower_limit, upper_limit, _name, side, direction):
    """Clipping the bounded angle must not write into the assigned array."""
    limit = lower_limit if side == "below" else upper_limit

    # The next float beyond the limit is within the tolerance and gets clipped.
    # limit + direction*eps would round back onto the limit for np.pi.
    value = np.array([[0.5, 0.5, 1.]])
    value[0, index] = np.nextafter(limit, direction * np.inf)
    original = value.copy()

    setattr(Coordinates(), convention, value)
    npt.assert_equal(value, original)


@pytest.mark.parametrize(("side", "direction"), [("below", -1), ("above", 1)])
@pytest.mark.parametrize(
    ("convention", "index", "lower_limit", "upper_limit", "name"),
    SPHERICAL_LIMITED_ANGLES)
def test_spherical_setter_error_names_angle(
        convention, index, lower_limit, upper_limit, name, side, direction):
    """The error message names the angle that is out of range."""
    limit = lower_limit if side == "below" else upper_limit
    value = np.array([[0.5, 0.5, 1.]])
    value[0, index] = limit + direction * 0.1

    with pytest.raises(ValueError, match=f"one or more {name} are {side}"):
        setattr(Coordinates(), convention, value)


@pytest.mark.parametrize(
    "convention", [
        "spherical_elevation", "spherical_colatitude",
        "spherical_side", "spherical_front",
    ])
def test_spherical_setter_multidimensional(convention):
    """Assigning a spherical grid preserves the Cartesian points and shape."""
    original = Coordinates([[1, 2, 3], [4, 5, 6]], 1, -1)
    result = Coordinates()
    setattr(result, convention, getattr(original, convention))
    npt.assert_allclose(result.cartesian, original.cartesian)


@pytest.mark.parametrize(
    ("x", "actual"), [
        (0, np.array([0])),
        (np.ones((1,)), np.ones((1,))),
        (np.ones((3,)), np.ones((3,))),
        (np.ones((1, 2)), np.ones((1, 2))),
        (np.ones((1, 1)), np.ones((1, 1))),
        (np.ones((2, 1)), np.ones((2, 1))),
        (np.ones((3, 2, 1)), np.ones((3, 2, 1))),
        (np.ones((1, 1, 1)), np.ones((1, 1, 1))),
        (np.ones((1, 2, 3)), np.ones((1, 2, 3))),
    ])
def test_coordinates_squeeze(x, actual):
    coords = Coordinates(x, 0, 1)
    np.testing.assert_allclose(coords.x, actual, atol=1e-15)
    np.testing.assert_allclose(coords.x.shape, actual.shape, atol=1e-15)
    np.testing.assert_allclose(coords.y.shape, actual.shape, atol=1e-15)
    np.testing.assert_allclose(coords.z.shape, actual.shape, atol=1e-15)
    np.testing.assert_allclose(coords.y, 0, atol=1e-15)
    np.testing.assert_allclose(coords.z, 1, atol=1e-15)


@pytest.mark.parametrize(
    ("x", "y", "z"), [
        (0, 1, 0),
        (0, -1, 0),
        (0., 0, 1),
        (0, .0, -1),
        (1, 0, 0),
        (-1, 0, 0),
        (np.ones((2, 3, 1)), np.zeros((2, 3, 1)), np.ones((2, 3, 1))),
    ])
def test_cart_setter_same_size(x, y, z):
    coords = Coordinates(x, y, z)
    np.testing.assert_allclose(coords.x, x, atol=1e-15)
    np.testing.assert_allclose(coords.y, y, atol=1e-15)
    np.testing.assert_allclose(coords.z, z, atol=1e-15)
    if x is np.array:
        np.testing.assert_allclose(
            coords.cartesian.shape[:-1], x.shape, atol=1e-15)
    np.testing.assert_allclose(coords.cartesian.shape[-1], 3, atol=1e-15)
    np.testing.assert_allclose(coords.cartesian[..., 0], coords.x, atol=1e-15)
    np.testing.assert_allclose(coords.cartesian[..., 1], coords.y, atol=1e-15)
    np.testing.assert_allclose(coords.cartesian[..., 2], coords.z, atol=1e-15)


@pytest.mark.parametrize(
    ("x", "y", "z"), [
        (np.ones((2, 3, 1)), 10, -1),
        (np.ones((2,)), 2, 1),
    ])
def test_cart_setter_different_size(x, y, z):
    coords = Coordinates(x, y, z)
    np.testing.assert_allclose(coords.x, x, atol=1e-15)
    np.testing.assert_allclose(coords.y, y, atol=1e-15)
    np.testing.assert_allclose(coords.z, z, atol=1e-15)
    if x is np.array:
        np.testing.assert_allclose(
            coords.cartesian.shape[:-1], x.shape, atol=1e-15)
    np.testing.assert_allclose(coords.cartesian.shape[-1], 3, atol=1e-15)
    np.testing.assert_allclose(coords.cartesian[..., 0], coords.x, atol=1e-15)
    np.testing.assert_allclose(coords.cartesian[..., 1], coords.y, atol=1e-15)
    np.testing.assert_allclose(coords.cartesian[..., 2], coords.z, atol=1e-15)


@pytest.mark.parametrize(
    ("x", "y", "z"), [
        (np.ones((3, 1)), 7, 3),
        (np.ones((1, 2)), 5, 1),
        (np.ones((1, 1)), 5, 1),
    ])
def test_cart_setter_different_size_with_flatten(x, y, z):
    coords = Coordinates(x, y, z)
    shape = x.shape
    np.testing.assert_allclose(coords.x, x, atol=1e-15)
    np.testing.assert_allclose(coords.y, np.ones(shape)*y, atol=1e-15)
    np.testing.assert_allclose(coords.z, np.ones(shape)*z, atol=1e-15)
    if x is np.array:
        np.testing.assert_allclose(
            coords.cartesian.shape[:-1], x.shape, atol=1e-15)
    np.testing.assert_allclose(coords.cartesian.shape[-1], 3, atol=1e-15)


@pytest.mark.parametrize(
    ("x", "y", "z"), [
        (0, 1, 0),
        (0, -1, 0),
        (0., 0, 1),
        (0, .0, -1),
        (1, 0, 0),
        (-1, 0, 0),
        (np.ones((2, 3, 1)), 10, -1),
        (np.ones((2,)), 2, 1),
        (np.ones((2, 3, 1)), np.zeros((2, 3, 1)), np.ones((2, 3, 1))),
    ])
def test__array__getter(x, y, z):
    coords = Coordinates(x, y, z)
    np.testing.assert_allclose(
        np.array(coords)[..., 0], x, atol=1e-15)
    np.testing.assert_allclose(
        np.array(coords)[..., 1], y, atol=1e-15)
    np.testing.assert_allclose(
        np.array(coords)[..., 2], z, atol=1e-15)


@pytest.mark.parametrize(
    ("x", "y", "z"), [
        (np.ones((3, 1)), 7, 3),
        (np.ones((1, 2)), 5, 1),
        (np.ones((1, 1)), 5, 1),
    ])
def test__array__getter_with_flatten(x, y, z):
    coords = Coordinates.from_cartesian(x, y, z)
    np.testing.assert_allclose(
        np.array(coords)[..., 0], x, atol=1e-15)
    np.testing.assert_allclose(
        np.array(coords)[..., 1], y, atol=1e-15)
    np.testing.assert_allclose(
        np.array(coords)[..., 2], z, atol=1e-15)


def test__getitem__():
    """Test getitem with different parameters."""
    # test without weights
    coords = Coordinates([1, 2], 0, 0)
    new = coords[0]
    assert isinstance(new, Coordinates)
    np.testing.assert_allclose(new.x, 1)
    np.testing.assert_allclose(new.y, 0)
    np.testing.assert_allclose(new.z, 0)


def test__getitem__weights():
    # test with weights
    coords = Coordinates([1, 2], 0, 0, weights=[.1, .9])
    new = coords[0]
    assert isinstance(new, Coordinates)
    np.testing.assert_allclose(new.x, 1)
    np.testing.assert_allclose(new.y, 0)
    np.testing.assert_allclose(new.z, 0)
    assert new.weights == np.array(.1)


def test__getitem__3D_array():
    # test with 3D array
    coords = Coordinates([[1, 2, 3, 4, 5], [2, 3, 4, 5, 6]], 0, 0)
    new = coords[0:1]
    assert isinstance(new, Coordinates)
    assert new.cshape == (1, 5)


def test__getitem__untouched():
    # test if sliced object stays untouched
    coords = Coordinates([0, 1], [0, 1], [0, 1])
    new = coords[0]
    new.x = 2
    assert coords.cshape == (2,)
    np.testing.assert_allclose(coords.x[0], 0)
    np.testing.assert_allclose(coords.y[0], 0)
    np.testing.assert_allclose(coords.z[0], 0)


def test__repr__comment():
    coords = Coordinates([0, 1], [0, 1], [0, 1], comment="Madre Mia!")
    x = coords.__repr__()
    assert 'Madre Mia!' in x


@pytest.mark.parametrize(
    ("coordinate", "minimum", "maximum"), [
        ('azimuth', 0, 2*np.pi),
        ('polar', -np.pi/2, 3*np.pi/2),
        ('frontal', 0, 2*np.pi),
    ])
def test_angle_limits_cyclic(coordinate, minimum, maximum):
    """Test different queries for find slice."""
    # spherical grid
    d = np.arange(-4*np.pi, 4*np.pi, np.pi/4)
    c = Coordinates(d, 0, 1)
    c.__setattr__(coordinate, d)
    attr = c.__getattribute__(coordinate)
    desired = (d - minimum) % (maximum - minimum) + minimum
    np.testing.assert_allclose(attr, desired, atol=2e-14)


@pytest.mark.parametrize(
    ("coordinate", "minimum", "maximum"), [
        ('azimuth', 0, 2*np.pi),
        ('polar', -np.pi/2, 3*np.pi/2),
        ('frontal', 0, 2*np.pi),
        ('radius', 0, np.inf),
        ('rho', 0, np.inf),
    ])
def test_angle_cyclic_limits(coordinate, minimum, maximum):
    """Test different queries for find slice."""
    # spherical grid
    d = np.arange(-4*np.pi, 4*np.pi, np.pi/4)
    c = Coordinates(d, 0, 1)
    c.__setattr__(coordinate, d)
    attr = c.__getattribute__(coordinate)
    assert all(attr <= maximum)
    assert all(attr >= minimum)


@pytest.mark.parametrize(
    ("coordinate", "minimum", "maximum"), [
        ('colatitude', 0, np.pi),
        ('upper', 0, np.pi),
        ('elevation', -np.pi/2, np.pi/2),
        ('lateral', -np.pi/2, np.pi/2),
        ('radius', 0, np.inf),
        ('rho', 0, np.inf),
    ])
@pytest.mark.parametrize(
    'eps_min', [
        (0),
        (np.finfo(float).eps),
    ])
@pytest.mark.parametrize(
    'eps_max', [
        (0),
        (np.finfo(float).eps),
    ])
def test_angle_limits_rounded_by_2eps(
        coordinate, minimum, maximum, eps_min, eps_max):
    """Test different queries for find slice."""
    # spherical grid
    if maximum == np.inf:
        d = np.arange(minimum, np.pi/4, 4*np.pi)
    else:
        d = np.arange(minimum, np.pi/4, maximum)
    d[0] -= eps_min
    d[-1] += eps_max
    c = Coordinates(d, 0, 1)
    c.__setattr__(coordinate, d)
    attr = c.__getattribute__(coordinate)
    assert all(attr <= maximum)
    assert all(attr >= minimum)


def test__repr__dim():
    coords = Coordinates([0, 1], [0, 1], [0, 1])
    x = coords.__repr__()
    assert '1D' in x
    assert '2' in x
    assert '(2,)' in x


@pytest.mark.parametrize('x', [0, 1, -1.])
@pytest.mark.parametrize('y', [0, 1, -1.])
@pytest.mark.parametrize('z', [0, 1, -1.])
def test_coordinates_init_from_cartesian(x, y, z):
    coords = Coordinates.from_cartesian(x, y, z)
    npt.assert_allclose(coords._x, x)
    npt.assert_allclose(coords._y, y)
    npt.assert_allclose(coords._z, z)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('radius', [0.5, 1, 2, 1e20])
@pytest.mark.parametrize(('azimuth', 'colatitude', 'direction'), [
    (0, np.pi / 2, [1, 0, 0]),
    (np.pi / 2, np.pi / 2, [0, 1, 0]),
    (np.pi, np.pi / 2, [-1, 0, 0]),
    (3 * np.pi / 2, np.pi / 2, [0, -1, 0]),
    (0, 0, [0, 0, 1]),
    (0, np.pi, [0, 0, -1]),
])
def test_sph2cart_radius_scaled_axis_zeros(
        dtype, radius, azimuth, colatitude, direction):
    actual = np.asarray(sph2cart(
        dtype(azimuth), dtype(colatitude), dtype(radius)))[:, 0]
    assert actual.dtype == dtype
    npt.assert_array_equal(actual, np.asarray(direction, dtype=dtype)
                           * dtype(radius))


def test_sph2cart_mixed_radii_broadcast():
    radius = np.array([[0.5], [2], [1e6]])
    x, y, z = sph2cart(
        [0, np.pi / 2, np.pi, 3 * np.pi / 2], np.pi / 2, radius)
    npt.assert_array_equal(x, radius * [1, 0, -1, 0])
    npt.assert_array_equal(y, radius * [0, 1, 0, -1])
    npt.assert_array_equal(z, np.zeros_like(radius))


@pytest.mark.parametrize('radius', [0.5, 2, 1e12])
def test_sph2cart_near_axis_component(radius):
    x, y, z = sph2cart(1e-10, np.pi / 2, radius)
    npt.assert_allclose(x, [radius])
    npt.assert_allclose(y, [radius * np.sin(1e-10)], atol=0)
    npt.assert_array_equal(z, [0])


def test_sph2cart_radius_scaled_integer_radii():
    radius = np.array([0, 2, np.iinfo(np.int64).max])
    x, y, z = sph2cart(np.pi, np.pi / 2, radius)
    npt.assert_array_equal(x, -radius.astype(float))
    npt.assert_array_equal(y, np.zeros(3))
    npt.assert_array_equal(z, np.zeros(3))


@pytest.mark.parametrize('converter', ['spherical', 'cylindrical'])
@pytest.mark.parametrize('radius', [0.5, 1.])
def test_coordinate_zero_tolerance_floor(converter, radius):
    eps = np.finfo(float).eps
    azimuth = np.array([0.75, 1.5]) * eps / radius
    if converter == 'spherical':
        _, y, _ = sph2cart(azimuth, np.pi / 2, radius)
    else:
        _, y, _ = cyl2cart(azimuth, 1, radius)
    assert y[0] == 0
    assert y[1] > eps


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('radius', [0.5, 2, 1e20])
def test_cyl2cart_radius_scaled_axis_zeros(dtype, radius):
    height = np.array([1e-4, 0, -1e-4, 2], dtype=dtype)
    original = height.copy()
    x, y, z = cyl2cart(
        np.array([0, np.pi / 2, np.pi, 3 * np.pi / 2], dtype=dtype),
        height, dtype(radius))
    npt.assert_array_equal(x, dtype(radius) * np.array([1, 0, -1, 0]))
    npt.assert_array_equal(y, dtype(radius) * np.array([0, 1, 0, -1]))
    npt.assert_array_equal(z, original)
    npt.assert_array_equal(height, original)
    assert x.dtype == y.dtype == z.dtype == dtype


@pytest.mark.parametrize(('convention', 'angles', 'direction'), [
    ('spherical_elevation', [np.pi, 0], [-1, 0, 0]),
    ('spherical_colatitude', [np.pi, np.pi / 2], [-1, 0, 0]),
    ('spherical_side', [0, np.pi], [-1, 0, 0]),
    ('spherical_front', [np.pi / 2, np.pi / 2], [0, 0, 1]),
])
@pytest.mark.parametrize('radius', [2, 1e6])
def test_spherical_radius_scaled_constructors_and_setters(
        convention, angles, direction, radius):
    expected = np.asarray([direction]) * radius
    coords = getattr(Coordinates, 'from_' + convention)(*angles, radius)
    npt.assert_array_equal(coords.cartesian, expected)
    coords = Coordinates(1, 2, 3)
    setattr(coords, convention, np.asarray([[*angles, radius]]))
    npt.assert_array_equal(coords.cartesian, expected)


@pytest.mark.parametrize('x', [0, 1, -1.])
@pytest.mark.parametrize('y', [0, 1, -1.])
@pytest.mark.parametrize('z', [0, 1, -1.])
@pytest.mark.parametrize('weights', [1])
@pytest.mark.parametrize('comment', ['0'])
def test_coordinates_init_from_cartesian_with(x, y, z, weights, comment):
    coords = Coordinates.from_cartesian(x, y, z, weights, comment)
    npt.assert_allclose(coords._x, x)
    npt.assert_allclose(coords._y, y)
    npt.assert_allclose(coords._z, z)
    assert coords.comment == comment
    assert coords.weights == weights


@pytest.mark.parametrize('x', [0, 1, -1.])
@pytest.mark.parametrize('y', [0, 1, -1.])
@pytest.mark.parametrize('z', [0, 1, -1.])
def test_coordinates_init_from_spherical_colatitude(x, y, z):
    upper, frontal, rad = cart2sph(x, y, z)
    coords = Coordinates.from_spherical_colatitude(upper, frontal, rad)
    # use atol here because of numerical rounding issues introduced in
    # the coordinate conversion
    npt.assert_allclose(coords._x, x, atol=1e-15)
    npt.assert_allclose(coords._y, y, atol=1e-15)
    npt.assert_allclose(coords._z, z, atol=1e-15)


@pytest.mark.parametrize('x', [0, 1, -1.])
@pytest.mark.parametrize('y', [0, 1, -1.])
@pytest.mark.parametrize('z', [0, 1, -1.])
@pytest.mark.parametrize('weights', [1])
@pytest.mark.parametrize('comment', ['0'])
def test_coordinates_init_from_spherical_colatitude_with(
        x, y, z, weights, comment):
    upper, frontal, rad = cart2sph(x, y, z)
    coords = Coordinates.from_spherical_colatitude(
        upper, frontal, rad, weights, comment)
    # use atol here because of numerical rounding issues introduced in
    # the coordinate conversion
    npt.assert_allclose(coords._x, x, atol=1e-15)
    npt.assert_allclose(coords._y, y, atol=1e-15)
    npt.assert_allclose(coords._z, z, atol=1e-15)
    assert coords.comment == comment
    assert coords.weights == weights


@pytest.mark.parametrize('azimuth', [0, np.pi, -np.pi, 3*np.pi])
@pytest.mark.parametrize('elevation', [0, np.pi/2, -np.pi/2])
@pytest.mark.parametrize('radius', [0, 1, -1.])
@pytest.mark.parametrize('weights', [1])
@pytest.mark.parametrize('comment', ['0'])
def test_coordinates_init_from_spherical_elevation_with(
        azimuth, elevation, radius, weights, comment):
    coords = Coordinates.from_spherical_elevation(
        azimuth, elevation, radius, weights, comment)
    # use atol here because of numerical rounding issues introduced in
    # the coordinate conversion
    x, y, z = sph2cart(azimuth, np.pi / 2 - elevation, radius)
    npt.assert_allclose(coords._x, x, atol=1e-15)
    npt.assert_allclose(coords._y, y, atol=1e-15)
    npt.assert_allclose(coords._z, z, atol=1e-15)
    assert coords.comment == comment
    assert coords.weights == weights


@pytest.mark.parametrize('lateral', [0, np.pi/2, -np.pi/2])
@pytest.mark.parametrize('polar', [0, np.pi, -np.pi, 3*np.pi])
@pytest.mark.parametrize('radius', [0, 1, -1.])
@pytest.mark.parametrize('weights', [1])
@pytest.mark.parametrize('comment', ['0'])
def test_coordinates_init_from_spherical_side_with(
        lateral, polar, radius, weights, comment):
    coords = Coordinates.from_spherical_side(
        lateral, polar, radius, weights, comment)
    # use atol here because of numerical rounding issues introduced in
    # the coordinate conversion
    x, z, y = sph2cart(polar, np.pi / 2 - lateral, radius)
    npt.assert_allclose(coords._x, x, atol=1e-15)
    npt.assert_allclose(coords._y, y, atol=1e-15)
    npt.assert_allclose(coords._z, z, atol=1e-15)
    assert coords.comment == comment
    assert coords.weights == weights


@pytest.mark.parametrize('frontal', [0, np.pi, -np.pi, 3*np.pi])
@pytest.mark.parametrize('upper', [0, np.pi/2, np.pi])
@pytest.mark.parametrize('radius', [0, 1, -1.])
@pytest.mark.parametrize('weights', [1])
@pytest.mark.parametrize('comment', ['0'])
def test_coordinates_init_from_spherical_front_with(
        frontal, upper, radius, weights, comment):
    coords = Coordinates.from_spherical_front(
        frontal, upper, radius, weights, comment)
    # use atol here because of numerical rounding issues introduced in
    # the coordinate conversion
    y, z, x = sph2cart(frontal, upper, radius)
    npt.assert_allclose(coords._x, x, atol=1e-15)
    npt.assert_allclose(coords._y, y, atol=1e-15)
    npt.assert_allclose(coords._z, z, atol=1e-15)
    assert coords.comment == comment
    assert coords.weights == weights


@pytest.mark.parametrize('azimuth', [0, np.pi, -np.pi, 3*np.pi])
@pytest.mark.parametrize('z', [0, 1, -1.])
@pytest.mark.parametrize('rho', [0, 1, -1.])
@pytest.mark.parametrize('weights', [1])
@pytest.mark.parametrize('comment', ['0'])
def test_coordinates_init_from_cylindrical_with(
        azimuth, z, rho, weights, comment):
    coords = Coordinates.from_cylindrical(
        azimuth, z, rho, weights, comment)
    # use atol here because of numerical rounding issues introduced in
    # the coordinate conversion
    x, y, z = cyl2cart(azimuth, z, rho)
    npt.assert_allclose(coords._x, x, atol=1e-15)
    npt.assert_allclose(coords._y, y, atol=1e-15)
    npt.assert_allclose(coords._z, z, atol=1e-15)
    assert coords.comment == comment
    assert coords.weights == weights


@pytest.mark.parametrize('azimuth', [0, np.pi, -np.pi, 3*np.pi])
@pytest.mark.parametrize('elevation', [0, np.pi/2, -np.pi/2])
@pytest.mark.parametrize('radius', [0, 1, -1.])
def test_coordinates_init_from_spherical_elevation(azimuth, elevation, radius):
    coords = Coordinates.from_spherical_elevation(azimuth, elevation, radius)
    # use atol here because of numerical rounding issues introduced in
    # the coordinate conversion
    x, y, z = sph2cart(azimuth, np.pi / 2 - elevation, radius)
    npt.assert_allclose(coords._x, x, atol=1e-15)
    npt.assert_allclose(coords._y, y, atol=1e-15)
    npt.assert_allclose(coords._z, z, atol=1e-15)


@pytest.mark.parametrize('lateral', [0, np.pi/2, -np.pi/2])
@pytest.mark.parametrize('polar', [0, np.pi, -np.pi, 3*np.pi])
@pytest.mark.parametrize('radius', [0, 1, -1.])
def test_coordinates_init_from_spherical_side(lateral, polar, radius):
    coords = Coordinates.from_spherical_side(lateral, polar, radius)
    # use atol here because of numerical rounding issues introduced in
    # the coordinate conversion
    x, z, y = sph2cart(polar, np.pi / 2 - lateral, radius)
    npt.assert_allclose(coords._x, x, atol=1e-15)
    npt.assert_allclose(coords._y, y, atol=1e-15)
    npt.assert_allclose(coords._z, z, atol=1e-15)


@pytest.mark.parametrize('frontal', [0, np.pi, -np.pi, 3*np.pi])
@pytest.mark.parametrize('upper', [0, np.pi/2, np.pi])
@pytest.mark.parametrize('radius', [0, 1, -1.])
def test_coordinates_init_from_spherical_front(frontal, upper, radius):
    coords = Coordinates.from_spherical_front(frontal, upper, radius)
    # use atol here because of numerical rounding issues introduced in
    # the coordinate conversion
    y, z, x = sph2cart(frontal, upper, radius)
    npt.assert_allclose(coords._x, x, atol=1e-15)
    npt.assert_allclose(coords._y, y, atol=1e-15)
    npt.assert_allclose(coords._z, z, atol=1e-15)


@pytest.mark.parametrize('azimuth', [0, np.pi, -np.pi, 3*np.pi])
@pytest.mark.parametrize('z', [0, 1, -1.])
@pytest.mark.parametrize('radius_z', [0, 1, -1.])
def test_coordinates_init_from_cylindrical(azimuth, z, radius_z):
    coords = Coordinates.from_cylindrical(azimuth, z, radius_z)
    # use atol here because of numerical rounding issues introduced in
    # the coordinate conversion
    x, y, z = cyl2cart(azimuth, z, radius_z)
    npt.assert_allclose(coords._x, x, atol=1e-15)
    npt.assert_allclose(coords._y, y, atol=1e-15)
    npt.assert_allclose(coords._z, z, atol=1e-15)


def test_angle_conversion_wrong_input():
    """Test input checks when converting from deg to rad and vice versa."""

    # test input checks (common functionality, needs to be tested for
    # only one function)
    # 1. input data has the wrong shape
    with pytest.raises(ValueError, match='coordinates must be of shape'):
        deg2rad(np.ones((2, 4)))
    # 2. invalid domain
    with pytest.raises(ValueError, match='domain must be'):
        deg2rad(np.ones((2, 3)), 'wrong')


@pytest.mark.parametrize(("rad", "deg"), [
        # flat array
        (np.array([0, np.pi, 1]), np.array([0, 180, 1])),
        # 2D array
        (np.array([[0, np.pi, 1], [np.pi, 0, 2]]),
         np.array([[0, 180, 1], [180, 0, 2]])),
        # list
        ([0, np.pi, 1], np.array([0, 180, 1]))])
def test_angle_conversion_rad2deg_spherical(rad, deg):
    """Test angle conversion from rad to deg and spherical coordinates."""

    # copy input
    rad_copy = rad.copy()
    # convert
    deg_actual = rad2deg(rad)
    # check that input did not change
    npt.assert_equal(rad_copy, rad)
    # check output values
    npt.assert_allclose(deg_actual, np.atleast_2d(deg))
    # check type and shape
    assert isinstance(deg_actual, np.ndarray)
    assert deg_actual.ndim >= 2
    assert deg_actual.shape[-1] == 3


def test_angle_conversion_rad2deg_cylindrical():
    """
    Test angle conversion from rad to deg and cylindrical coordinates. Only
    the result is checked. Everything else is tested above.
    """

    # copy input
    rad = np.array([np.pi, 1, 2])
    # convert
    deg = rad2deg(rad, 'cylindrical')
    # check output values
    npt.assert_allclose(deg, np.atleast_2d([180, 1, 2]))


def test_angle_conversion_deg2rad():
    """
    Test angle conversion from rad to deg. Only spherical coordinates are used
    and the result is checked. Everything else is tested above.
    """

    # copy input
    deg = np.array([180, 360, 1])
    # convert
    rad = deg2rad(deg)
    # check output values
    npt.assert_allclose(rad, np.atleast_2d([np.pi, 2*np.pi, 1]))


def test__repr__comment_empty():
    coords = Coordinates()
    x = coords.__repr__()
    assert 'Empty Coordinates object' in x


def test__repr__weights():
    coords = Coordinates(0, 0, 0, weights=1)
    x = coords.__repr__()
    assert 'Contains sampling weights' in x
