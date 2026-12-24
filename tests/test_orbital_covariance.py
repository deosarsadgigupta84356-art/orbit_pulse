
import numpy as np
import pytest

from src.orbital_covariance import (
    combine_independent_covariances,
    reconstruct_object_covariance,
)


def make_row():
    row = {}

    for prefix in ("t", "c"):
        for component in ("r", "t", "n", "rdot", "tdot", "ndot"):
            row[f"{prefix}_sigma_{component}"] = 1.0

        for field in (
            "ct_r", "cn_r", "cn_t",
            "crdot_r", "crdot_t", "crdot_n",
            "ctdot_r", "ctdot_t", "ctdot_n", "ctdot_rdot",
            "cndot_r", "cndot_t", "cndot_n",
            "cndot_rdot", "cndot_tdot",
        ):
            row[f"{prefix}_{field}"] = 0.0

    return row


def test_valid_identity_covariance_is_reconstructed():
    result = reconstruct_object_covariance(make_row(), "t")

    assert result.status == "valid"
    assert np.allclose(result.covariance, np.eye(6))
    assert np.allclose(result.correlation, np.eye(6))
    assert result.correction_applied is False


def test_missing_standard_deviation_is_rejected():
    row = make_row()
    row["t_sigma_r"] = np.nan

    result = reconstruct_object_covariance(row, "t")

    assert result.status == "missing_or_invalid_sigma"
    assert result.covariance is None


def test_missing_correlation_is_rejected():
    row = make_row()
    row["c_ct_r"] = np.nan

    result = reconstruct_object_covariance(row, "c")

    assert result.status == "missing_or_invalid_correlation"
    assert result.covariance is None


def test_correlation_outside_bounds_is_rejected():
    row = make_row()
    row["t_ct_r"] = 1.1

    result = reconstruct_object_covariance(row, "t")

    assert result.status == "invalid_correlation_bounds"
    assert result.covariance is None


def test_tiny_psd_violation_is_corrected():
    row = make_row()

    row["t_ct_r"] = -0.500000002
    row["t_cn_r"] = -0.500000002
    row["t_cn_t"] = -0.500000002

    result = reconstruct_object_covariance(row, "t")

    assert result.status == "corrected_near_psd"
    assert result.covariance is not None
    assert result.correction_applied is True
    assert result.correction_norm > 0
    assert result.original_minimum_correlation_eigenvalue < 0
    assert np.linalg.eigvalsh(result.correlation).min() >= -1e-10


def test_psd_correction_preserves_variances():
    row = make_row()

    sigmas = [2.0, 3.0, 4.0, 0.2, 0.3, 0.4]

    for component, sigma in zip(
        ("r", "t", "n", "rdot", "tdot", "ndot"),
        sigmas,
    ):
        row[f"t_sigma_{component}"] = sigma

    row["t_ct_r"] = -0.500000002
    row["t_cn_r"] = -0.500000002
    row["t_cn_t"] = -0.500000002

    result = reconstruct_object_covariance(row, "t")

    assert result.status == "corrected_near_psd"
    assert np.allclose(
        np.diag(result.covariance),
        np.square(sigmas),
        rtol=1e-10,
        atol=1e-12,
    )


def test_material_psd_violation_is_rejected():
    row = make_row()

    row["t_ct_r"] = -0.500001
    row["t_cn_r"] = -0.500001
    row["t_cn_t"] = -0.500001

    result = reconstruct_object_covariance(row, "t")

    assert result.status == "rejected_non_psd"
    assert result.covariance is None
    assert result.correction_applied is False


def test_invalid_prefix_is_rejected():
    with pytest.raises(ValueError):
        reconstruct_object_covariance(make_row(), "x")


def test_independent_covariances_are_added():
    row = make_row()

    target = reconstruct_object_covariance(row, "t")
    chaser = reconstruct_object_covariance(row, "c")

    result = combine_independent_covariances(target, chaser)

    assert result.status == "valid"
    assert np.allclose(result.covariance, 2.0 * np.eye(6))
    assert "independence assumption" in result.message


def test_invalid_input_prevents_covariance_combination():
    row = make_row()
    row["c_ct_r"] = 1.2

    target = reconstruct_object_covariance(row, "t")
    chaser = reconstruct_object_covariance(row, "c")

    result = combine_independent_covariances(target, chaser)

    assert result.status == "rejected_input_quality"
    assert result.covariance is None


def test_negative_tolerance_is_rejected():
    with pytest.raises(ValueError):
        reconstruct_object_covariance(
            make_row(),
            "t",
            relative_tolerance=-1,
        )
