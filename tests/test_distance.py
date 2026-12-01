from percepta.geometry.distance import estimate_distance


def test_pinhole_distance():
    estimate = estimate_distance(800, 0.3, 120)
    assert estimate.status == "ok"
    assert estimate.distance_m == 2.0


def test_small_box_is_unavailable():
    estimate = estimate_distance(800, 0.3, 2)
    assert estimate.distance_m is None
    assert estimate.status == "box_too_small"


def test_nonpositive_dimensions_are_unavailable():
    estimate = estimate_distance(0, 0.3, 20)
    assert estimate.distance_m is None
    assert estimate.status == "invalid_dimensions"
