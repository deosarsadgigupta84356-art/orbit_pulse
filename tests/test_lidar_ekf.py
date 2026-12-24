
import numpy as np
import pytest

from src.lidar_ekf import (
    LidarEKF,
    acceleration_process_noise,
    measurement_jacobian,
    measurement_model,
    simulate_lidar_measurement,
    transition_matrix,
)


TRUE_STATE = np.array(
    [1000.0, 200.0, 100.0, 10.0, 2.0, 1.0]
)

INITIAL_COVARIANCE = np.diag(
    [100.0, 100.0, 100.0, 1.0, 1.0, 1.0]
)


def make_filter():
    return LidarEKF(
        TRUE_STATE,
        INITIAL_COVARIANCE,
        acceleration_noise_std=0.01,
    )


def test_transition_matrix():
    dt = 2.0
    matrix = transition_matrix(dt)

    assert matrix.shape == (6, 6)
    assert matrix[0, 3] == dt
    assert matrix[1, 4] == dt
    assert matrix[2, 5] == dt

    expected = TRUE_STATE.copy()
    expected[:3] += TRUE_STATE[3:] * dt

    result = matrix @ TRUE_STATE

    np.testing.assert_allclose(result, expected)


def test_transition_matrix_rejects_invalid_dt():
    for dt in [0, -1, np.inf, np.nan]:
        with pytest.raises(ValueError):
            transition_matrix(dt)


def test_process_noise_is_symmetric_positive_semidefinite():
    noise = acceleration_process_noise(
        2.0,
        0.01,
    )

    assert noise.shape == (6, 6)
    np.testing.assert_allclose(noise, noise.T)

    eigenvalues = np.linalg.eigvalsh(noise)
    assert eigenvalues.min() >= -1e-12


def test_measurement_model_returns_correct_range_and_rate():
    result = measurement_model(TRUE_STATE)

    expected_range = np.linalg.norm(TRUE_STATE[:3])
    expected_rate = (
        np.dot(TRUE_STATE[:3], TRUE_STATE[3:])
        / expected_range
    )

    np.testing.assert_allclose(
        result,
        [expected_range, expected_rate],
    )


def test_measurement_jacobian_matches_finite_difference():
    analytic = measurement_jacobian(TRUE_STATE)

    numerical = np.zeros((2, 6))
    epsilon = 1e-5

    for index in range(6):
        plus = TRUE_STATE.copy()
        minus = TRUE_STATE.copy()

        plus[index] += epsilon
        minus[index] -= epsilon

        numerical[:, index] = (
            measurement_model(plus)
            - measurement_model(minus)
        ) / (2.0 * epsilon)

    np.testing.assert_allclose(
        analytic,
        numerical,
        rtol=1e-5,
        atol=1e-7,
    )


def test_measurement_model_rejects_zero_range():
    state = np.zeros(6)

    with pytest.raises(ValueError):
        measurement_model(state)


def test_simulated_measurement_is_reproducible():
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)

    first = simulate_lidar_measurement(
        TRUE_STATE,
        timestamp_s=10.0,
        rng=rng1,
    )

    second = simulate_lidar_measurement(
        TRUE_STATE,
        timestamp_s=10.0,
        rng=rng2,
    )

    assert first == second
    assert first.source == "SIMULATED_LIDAR"


def test_prediction_propagates_state_and_covariance():
    ekf = make_filter()

    result = ekf.predict(2.0)

    expected_state = TRUE_STATE.copy()
    expected_state[:3] += TRUE_STATE[3:] * 2.0

    np.testing.assert_allclose(
        result.state,
        expected_state,
    )

    assert result.operation == "predict"
    assert result.accepted
    assert result.uncertainty_after > result.uncertainty_before

    np.testing.assert_allclose(
        result.covariance,
        result.covariance.T,
        atol=1e-10,
    )


def test_measurement_update_reduces_uncertainty():
    ekf = make_filter()

    ideal_measurement = measurement_model(TRUE_STATE)

    result = ekf.update(
        ideal_measurement,
        range_noise_std_m=5.0,
        range_rate_noise_std_mps=0.05,
    )

    assert result.operation == "update"
    assert result.accepted
    assert result.uncertainty_after < result.uncertainty_before

    assert result.innovation.shape == (2,)
    assert result.innovation_covariance.shape == (2, 2)
    assert result.kalman_gain.shape == (6, 2)

    np.testing.assert_allclose(
        result.covariance,
        result.covariance.T,
        atol=1e-10,
    )

    assert np.linalg.eigvalsh(result.covariance).min() >= -1e-9


def test_innovation_gate_rejects_outlier_without_state_change():
    ekf = make_filter()

    original_state = ekf.state.copy()
    original_covariance = ekf.covariance.copy()

    result = ekf.update(
        [1_000_000.0, 50_000.0],
        range_noise_std_m=5.0,
        range_rate_noise_std_mps=0.05,
        innovation_gate=9.21,
    )

    assert not result.accepted

    np.testing.assert_array_equal(
        ekf.state,
        original_state,
    )

    np.testing.assert_array_equal(
        ekf.covariance,
        original_covariance,
    )


def test_timestamp_cannot_move_backwards():
    ekf = make_filter()

    ekf.update(
        measurement_model(TRUE_STATE),
        range_noise_std_m=5.0,
        range_rate_noise_std_mps=0.05,
        timestamp_s=10.0,
    )

    with pytest.raises(ValueError):
        ekf.update(
            measurement_model(TRUE_STATE),
            range_noise_std_m=5.0,
            range_rate_noise_std_mps=0.05,
            timestamp_s=9.0,
        )


def test_invalid_initial_covariance_is_rejected():
    invalid_covariance = INITIAL_COVARIANCE.copy()
    invalid_covariance[0, 0] = -100.0

    with pytest.raises(ValueError):
        LidarEKF(
            TRUE_STATE,
            invalid_covariance,
        )
