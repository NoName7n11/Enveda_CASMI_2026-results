import math

import numpy as np

from casmi_tf.pool import formula_mass, window


def test_formula_mass():
    assert abs(formula_mass("C20H34O2") - 306.25588) < 1e-4  # matches COCONUT exact_molecular_weight
    assert abs(formula_mass("C14H17NO5S") - 311.08274) < 1e-4
    assert math.isnan(formula_mass("C6H5O+"))
    assert math.isnan(formula_mass("C6Xx"))


def test_window():
    m = np.array([100.0, 300.0, 300.002, 300.01, 500.0])
    a, b = window(m, 300.0, ppm=10)  # +-0.003
    assert (a, b) == (1, 3)


def test_from_smiles_keys_and_formula():
    from casmi_tf.pool import _from_smiles
    d = _from_smiles(["CCO", "not a smiles", "c1ccccc1"], [None, None, "UHOVQNZJYSORNB-UHFFFAOYSA-N"])
    assert d.formula.tolist() == ["C2H6O", "C6H6"]
    assert d.inchikey14.tolist() == ["LFQSCWFLJHTTHZ", "UHOVQNZJYSORNB"]
