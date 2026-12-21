import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi_tf import library  # noqa: E402


def test_cosine_identical_shifted_and_disjoint():
    a = library.spectrum_vector([100.0, 150.0, 200.0], [1.0, 0.5, 0.2], precursor_mz=300.0)
    b = library.spectrum_vector([100.004, 150.0, 200.0], [1.0, 0.5, 0.2], precursor_mz=300.0)  # within 1 bin
    c = library.spectrum_vector([110.0, 160.0], [1.0, 1.0], precursor_mz=300.0)
    assert abs(library.cosine(a, a) - 1.0) < 1e-9
    assert library.cosine(a, b) > 0.99
    assert library.cosine(a, c) == 0.0
    # precursor region is removed
    assert library.spectrum_vector([299.5], [1.0], precursor_mz=300.0) == {}


def test_entropy_similarity():
    from casmi_tf.library import entropy_spectrum, entropy_similarity
    a = entropy_spectrum([50.0, 80.0, 120.0], [1.0, 0.5, 0.2], 300.0)
    assert abs(entropy_similarity(a, a) - 1.0) < 1e-9  # identical -> 1
    b = entropy_spectrum([60.0, 90.0], [1.0, 0.5], 300.0)
    assert entropy_similarity(a, b) == 0.0  # no shared peaks -> 0
    c = entropy_spectrum([50.0, 80.005, 200.0], [1.0, 0.5, 0.3], 300.0)
    s = entropy_similarity(a, c)
    assert 0.3 < s < 1.0 and abs(s - entropy_similarity(c, a)) < 1e-9  # partial overlap, symmetric
    assert len(entropy_spectrum([250.0, 299.0], [1.0, 1.0], 300.0)[0]) == 1  # precursor region dropped
