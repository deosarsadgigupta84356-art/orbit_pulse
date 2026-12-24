
from dataclasses import dataclass
from typing import Optional

import numpy as np


STATE_COMPONENTS = ("r", "t", "n", "rdot", "tdot", "ndot")

CORRELATION_FIELDS = {
    (1, 0): "ct_r",
    (2, 0): "cn_r",
    (2, 1): "cn_t",
    (3, 0): "crdot_r",
    (3, 1): "crdot_t",
    (3, 2): "crdot_n",
    (4, 0): "ctdot_r",
    (4, 1): "ctdot_t",
    (4, 2): "ctdot_n",
    (4, 3): "ctdot_rdot",
    (5, 0): "cndot_r",
    (5, 1): "cndot_t",
    (5, 2): "cndot_n",
    (5, 3): "cndot_rdot",
    (5, 4): "cndot_tdot",
}


@dataclass(frozen=True)
class CovarianceResult:
    """Covariance and diagnostics from ESA covariance reconstruction."""

    covariance: Optional[np.ndarray]
    correlation: Optional[np.ndarray]
    status: str
    minimum_correlation_eigenvalue: Optional[float]
    minimum_covariance_eigenvalue: Optional[float]
    relative_correlation_violation: Optional[float]
    relative_covariance_violation: Optional[float]
    message: str

    correction_applied: bool = False
    correction_norm: float = 0.0
    original_minimum_correlation_eigenvalue: Optional[float] = None


def _relative_psd_violation(matrix: np.ndarray) -> tuple[float, float]:
    """Return minimum eigenvalue and scale-relative PSD violation."""
    symmetric = 0.5 * (matrix + matrix.T)
    eigenvalues = np.linalg.eigvalsh(symmetric)

    minimum = float(eigenvalues[0])
    scale = max(
        float(np.max(np.abs(eigenvalues))),
        np.finfo(float).tiny,
    )

    violation = max(0.0, -minimum / scale)
    return minimum, violation


def _nearest_correlation_matrix(
    matrix: np.ndarray,
    *,
    max_iterations: int = 10000,
    convergence_tolerance: float = 1e-13,
) -> np.ndarray:
    """
    Higham-style alternating projections with Dykstra correction.

    Produces a positive-semidefinite correlation matrix with unit diagonal.
    The caller is responsible for limiting this operation to tiny violations.
    """
    y = 0.5 * (matrix + matrix.T)
    delta = np.zeros_like(y)

    for _ in range(max_iterations):
        previous = y.copy()

        residual = y - delta
        eigenvalues, eigenvectors = np.linalg.eigh(residual)

        clipped = np.maximum(eigenvalues, 0.0)
        x = (eigenvectors * clipped) @ eigenvectors.T
        x = 0.5 * (x + x.T)

        delta = x - residual

        y = x.copy()
        np.fill_diagonal(y, 1.0)
        y = 0.5 * (y + y.T)

        change = np.linalg.norm(y - previous, ord="fro")
        scale = max(1.0, np.linalg.norm(y, ord="fro"))

        if change <= convergence_tolerance * scale:
            break
    else:
        raise np.linalg.LinAlgError(
            "Nearest-correlation projection did not converge."
        )

    y = 0.5 * (y + y.T)
    np.fill_diagonal(y, 1.0)

    minimum, violation = _relative_psd_violation(y)

    if minimum < -1e-10 or violation > 1e-10:
        raise np.linalg.LinAlgError(
            "Projected correlation matrix failed PSD validation."
        )

    return y


def _invalid_result(
    status: str,
    message: str,
    *,
    correlation=None,
    minimum_correlation_eigenvalue=None,
    minimum_covariance_eigenvalue=None,
    relative_correlation_violation=None,
    relative_covariance_violation=None,
    original_minimum_correlation_eigenvalue=None,
) -> CovarianceResult:
    return CovarianceResult(
        covariance=None,
        correlation=correlation,
        status=status,
        minimum_correlation_eigenvalue=minimum_correlation_eigenvalue,
        minimum_covariance_eigenvalue=minimum_covariance_eigenvalue,
        relative_correlation_violation=relative_correlation_violation,
        relative_covariance_violation=relative_covariance_violation,
        message=message,
        correction_applied=False,
        correction_norm=0.0,
        original_minimum_correlation_eigenvalue=(
            original_minimum_correlation_eigenvalue
        ),
    )


def reconstruct_object_covariance(
    row,
    prefix: str,
    *,
    relative_tolerance: float = 1e-8,
) -> CovarianceResult:
    """
    Reconstruct one ESA object's 6D RTN state covariance.

    State order:
        [r, t, n, rdot, tdot, ndot]

    ESA correlation fields are converted using:
        P[i,j] = correlation[i,j] * sigma[i] * sigma[j]

    Tiny numerical PSD violations may receive a controlled correlation-
    matrix projection. Materially invalid matrices are rejected.

    The correction preserves the unit diagonal of the correlation matrix,
    and therefore preserves all six supplied variances.
    """
    if prefix not in ("t", "c"):
        raise ValueError("prefix must be 't' or 'c'")

    if (
        not np.isfinite(relative_tolerance)
        or relative_tolerance < 0
    ):
        raise ValueError(
            "relative_tolerance must be finite and non-negative"
        )

    sigma = np.asarray(
        [
            row.get(f"{prefix}_sigma_{component}", np.nan)
            for component in STATE_COMPONENTS
        ],
        dtype=float,
    )

    if not np.isfinite(sigma).all() or np.any(sigma <= 0):
        return _invalid_result(
            "missing_or_invalid_sigma",
            "All six standard deviations must be finite and positive.",
        )

    correlation = np.eye(6, dtype=float)

    for (i, j), field in CORRELATION_FIELDS.items():
        value = row.get(f"{prefix}_{field}", np.nan)

        if not np.isfinite(value):
            return _invalid_result(
                "missing_or_invalid_correlation",
                f"Missing or non-finite correlation: {prefix}_{field}.",
            )

        value = float(value)

        if abs(value) > 1.0 + relative_tolerance:
            return _invalid_result(
                "invalid_correlation_bounds",
                f"Correlation {prefix}_{field} is outside [-1, 1].",
            )

        correlation[i, j] = value
        correlation[j, i] = value

    # Remove only tiny floating-point excursions beyond the legal bounds.
    np.clip(correlation, -1.0, 1.0, out=correlation)
    np.fill_diagonal(correlation, 1.0)

    try:
        original_minimum, original_violation = (
            _relative_psd_violation(correlation)
        )
    except np.linalg.LinAlgError:
        return _invalid_result(
            "eigenvalue_failure",
            "Correlation eigendecomposition did not converge.",
            correlation=correlation,
        )

    if original_violation > relative_tolerance:
        return _invalid_result(
            "rejected_non_psd",
            "Correlation matrix has a material relative PSD violation.",
            correlation=correlation,
            minimum_correlation_eigenvalue=original_minimum,
            relative_correlation_violation=original_violation,
            original_minimum_correlation_eigenvalue=original_minimum,
        )

    correction_applied = original_minimum < 0.0
    correction_norm = 0.0

    if correction_applied:
        try:
            corrected_correlation = _nearest_correlation_matrix(
                correlation
            )
        except np.linalg.LinAlgError:
            return _invalid_result(
                "correction_failure",
                "Tiny PSD violation was detected, but correction failed.",
                correlation=correlation,
                minimum_correlation_eigenvalue=original_minimum,
                relative_correlation_violation=original_violation,
                original_minimum_correlation_eigenvalue=original_minimum,
            )

        correction_norm = float(
            np.linalg.norm(
                corrected_correlation - correlation,
                ord="fro",
            )
        )
        correlation = corrected_correlation

    try:
        min_corr, corr_violation = _relative_psd_violation(correlation)

        # Congruence transformation from correlation to covariance.
        covariance = (
            sigma[:, np.newaxis]
            * correlation
            * sigma[np.newaxis, :]
        )

        covariance = 0.5 * (covariance + covariance.T)

        min_cov, cov_violation = _relative_psd_violation(covariance)

    except np.linalg.LinAlgError:
        return _invalid_result(
            "eigenvalue_failure",
            "Covariance eigendecomposition did not converge.",
            correlation=correlation,
            original_minimum_correlation_eigenvalue=original_minimum,
        )

    # The dimensionless correlation matrix is the primary PSD test.
    # The dimensional covariance check is retained as a diagnostic only.
    if corr_violation > 1e-10:
        return _invalid_result(
            "rejected_non_psd",
            "Final correlation matrix failed PSD validation.",
            correlation=correlation,
            minimum_correlation_eigenvalue=min_corr,
            minimum_covariance_eigenvalue=min_cov,
            relative_correlation_violation=corr_violation,
            relative_covariance_violation=cov_violation,
            original_minimum_correlation_eigenvalue=original_minimum,
        )

    status = "corrected_near_psd" if correction_applied else "valid"

    message = (
        "Tiny numerical PSD violation corrected using nearest-correlation "
        "projection; original variances preserved."
        if correction_applied
        else "Matrix passed PSD validation without correction."
    )

    return CovarianceResult(
        covariance=covariance.copy(),
        correlation=correlation.copy(),
        status=status,
        minimum_correlation_eigenvalue=min_corr,
        minimum_covariance_eigenvalue=min_cov,
        relative_correlation_violation=corr_violation,
        relative_covariance_violation=cov_violation,
        message=message,
        correction_applied=correction_applied,
        correction_norm=correction_norm,
        original_minimum_correlation_eigenvalue=original_minimum,
    )


def combine_independent_covariances(
    target: CovarianceResult,
    chaser: CovarianceResult,
    *,
    relative_tolerance: float = 1e-8,
) -> CovarianceResult:
    """
    Combine target and chaser covariance under an independence assumption.

    For relative state x_chaser - x_target:
        P_relative = P_chaser + P_target

    ESA fields do not provide cross-object covariance. Independence is
    therefore an explicit modeling assumption, not a measured fact.
    """
    if (
        not np.isfinite(relative_tolerance)
        or relative_tolerance < 0
    ):
        raise ValueError(
            "relative_tolerance must be finite and non-negative"
        )

    accepted = {"valid", "corrected_near_psd"}

    if target.status not in accepted or chaser.status not in accepted:
        return _invalid_result(
            "rejected_input_quality",
            "Both object covariance matrices must pass validation.",
        )

    if target.covariance is None or chaser.covariance is None:
        return _invalid_result(
            "rejected_input_quality",
            "A validated covariance matrix is unavailable.",
        )

    if (
        target.covariance.shape != (6, 6)
        or chaser.covariance.shape != (6, 6)
    ):
        return _invalid_result(
            "rejected_input_quality",
            "Both covariance matrices must have shape (6, 6).",
        )

    relative = target.covariance + chaser.covariance
    relative = 0.5 * (relative + relative.T)

    diagonal = np.diag(relative)

    if not np.isfinite(relative).all() or np.any(diagonal <= 0):
        return _invalid_result(
            "rejected_input_quality",
            "Combined covariance has invalid entries or diagonal values.",
        )

    # Normalize before PSD testing to avoid mixing position and velocity
    # units and scales in the numerical eigenvalue calculation.
    scale = np.sqrt(diagonal)
    normalized = relative / np.outer(scale, scale)
    normalized = 0.5 * (normalized + normalized.T)

    try:
        minimum_normalized, violation = _relative_psd_violation(
            normalized
        )
        minimum_covariance = float(
            np.linalg.eigvalsh(relative)[0]
        )
    except np.linalg.LinAlgError:
        return _invalid_result(
            "eigenvalue_failure",
            "Relative covariance eigendecomposition did not converge.",
        )

    if violation > relative_tolerance:
        return _invalid_result(
            "rejected_non_psd",
            "Combined relative covariance failed normalized PSD validation.",
            minimum_correlation_eigenvalue=minimum_normalized,
            minimum_covariance_eigenvalue=minimum_covariance,
            relative_correlation_violation=violation,
            relative_covariance_violation=violation,
        )

    if violation > 1e-10:
        return _invalid_result(
            "rejected_non_psd",
            "Combined covariance has a residual PSD violation.",
            minimum_correlation_eigenvalue=minimum_normalized,
            minimum_covariance_eigenvalue=minimum_covariance,
            relative_correlation_violation=violation,
            relative_covariance_violation=violation,
        )

    return CovarianceResult(
        covariance=relative.copy(),
        correlation=None,
        status="valid",
        minimum_correlation_eigenvalue=minimum_normalized,
        minimum_covariance_eigenvalue=minimum_covariance,
        relative_correlation_violation=violation,
        relative_covariance_violation=violation,
        message=(
            "Combined under the explicit target/chaser independence "
            "assumption. Cross-object covariance is unavailable."
        ),
    )
