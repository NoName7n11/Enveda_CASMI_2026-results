import math

from casmi_tf.data_audit import formula_mass, peak_hash


def test_formula_mass():
    assert abs(formula_mass("C6H12O6") - 180.06339) < 1e-4   # glucose
    assert abs(formula_mass("CH4") - 16.0313) < 1e-3
    assert math.isnan(formula_mass("C6H12O6+")) and math.isnan(formula_mass("Xx2")) and math.isnan(formula_mass(None))


def test_peak_hash_ignores_order_and_small_peaks():
    a = peak_hash([100.001, 200.0, 300.0], [1.0, 0.5, 0.2], k=2)
    b = peak_hash([200.0, 100.0009, 50.0], [0.5, 1.0, 0.01], k=2)
    assert a == b and a != peak_hash([100.0, 250.0], [1.0, 0.5], k=2)
