import numpy as np

from scripts.ingest import CAMERA_WEIGHTS, CAMERAS, calibrate_noise_sigma


def test_camera_weights_match_spec_proportions():
    weights = dict(zip(CAMERAS, CAMERA_WEIGHTS))
    assert abs(weights["drone"] - 0.10) < 1e-6
    assert CAMERA_WEIGHTS.sum() == 1.0
    # one value near each of 0.1%, 1%, 10%, 39%, 50%
    assert sorted(CAMERA_WEIGHTS) == sorted([0.001, 0.01, 0.10, 0.39, 0.499])


def test_calibrate_noise_sigma_hits_target_cosine():
    rng = np.random.default_rng(1)
    dim = 512
    vectors = rng.normal(size=(200, dim)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    sigma, measured = calibrate_noise_sigma(vectors, target=0.85, tol=0.005, trials=500)
    assert 0.8 <= measured <= 0.9
    assert sigma > 0
