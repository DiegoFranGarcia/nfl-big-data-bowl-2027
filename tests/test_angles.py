import numpy as np
import pytest

from hipflip.angles import (angle_diff, circular_mean, flip_180, smooth_angle,
                            turn_rate, unwrap_deg, wrap180, wrap360)


def test_wrap360():
    assert np.allclose(wrap360([-10, 0, 360, 370, 725]), [350, 0, 0, 10, 5])


def test_wrap180_range():
    out = wrap180(np.arange(-720, 721, 15))
    assert out.min() > -180 and out.max() <= 180
    assert wrap180(-180) == 180


@pytest.mark.parametrize("a,b,expected", [
    (350, 10, 20), (10, 350, -20), (90, 270, 180), (0, 0, 0), (179, -179, 2),
])
def test_angle_diff_wraps(a, b, expected):
    assert angle_diff(a, b) == pytest.approx(expected)


def test_unwrap_is_continuous_and_keeps_nans():
    u = unwrap_deg([340, 350, 0, 10, np.nan, 20])
    assert np.allclose(u[:4], [340, 350, 360, 370])
    assert np.isnan(u[4]) and u[5] == pytest.approx(380)


def test_circular_mean_across_seam():
    assert circular_mean([350, 10]) == pytest.approx(0, abs=1e-9) or \
        circular_mean([350, 10]) == pytest.approx(360)
    assert circular_mean([80, 100]) == pytest.approx(90)
    assert np.isnan(circular_mean([np.nan]))


def test_smooth_angle_does_not_average_to_180():
    # A naive mean of 350 and 10 would give 180; the wrap-safe one stays near 0.
    out = smooth_angle([350, 10, 350, 10, 350], window=3)
    assert np.all(np.abs(wrap180(out)) < 10)


def test_flip_180_twice_returns_original():
    a = np.array([0, 45.5, 180, 359.9])
    assert np.allclose(flip_180(flip_180(a)), a)
    assert np.allclose(flip_180([0, 90]), [180, 270])


def test_turn_rate_10hz():
    r = turn_rate([350, 10, 30], dt=0.1)
    assert np.isnan(r[0]) and np.allclose(r[1:], [200, 200])
