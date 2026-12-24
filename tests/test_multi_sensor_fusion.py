import numpy as np
import pytest

from src.lidar_ekf import LidarEKF
from src.multi_sensor_fusion import (
    SensorGeometry,
    SensorMeasurement,
    joint_lidar_update,
    iterated_joint_lidar_update,
    multi_sensor_observability,
    sensor_measurement_jacobian,
    sensor_measurement_model,
    simulate_multi_sensor_measurements,
    validate_sensor_geometry,
)


SENSORS = (
    SensorGeometry("sensor_a", (0.0, 0.0, 0.0), 2.0, 0.02),
    SensorGeometry("sensor_b", (100.0, 0.0, 0.0), 2.0, 0.02),
    SensorGeometry("sensor_c", (0.0, 100.0, 0.0), 2.0, 0.02),
    SensorGeometry("sensor_d", (0.0, 0.0, 100.0), 2.0, 0.02),
)

STATE = np.array([
    1200.0, 1800.0, 900.0,
    2.0, -1.0, 0.5,
])


def make_filter():
    return LidarEKF(
        STATE + np.array([5.0, -4.0, 3.0, 0.02, -0.01, 0.01]),
        np.diag([100.0, 100.0, 100.0, 1.0, 1.0, 1.0]),
        acceleration_noise_std=0.001,
    )


def test_sensor_geometry_accepts_distinct_valid_sensors():
    result = validate_sensor_geometry(SENSORS)
    assert len(result) == 4


def test_sensor_geometry_requires_at_least_two_sensors():
    with pytest.raises(ValueError, match="At least two"):
        validate_sensor_geometry(SENSORS[:1])


def test_sensor_geometry_rejects_duplicate_ids():
    sensors = (
        SENSORS[0],
        SensorGeometry("sensor_a", (10.0, 0.0, 0.0)),
    )
    with pytest.raises(ValueError, match="unique"):
        validate_sensor_geometry(sensors)


def test_sensor_geometry_rejects_duplicate_positions():
    sensors = (
        SensorGeometry("a", (0.0, 0.0, 0.0)),
        SensorGeometry("b", (0.0, 0.0, 0.0)),
    )
    with pytest.raises(ValueError, match="distinct"):
        validate_sensor_geometry(sensors)


def test_measurement_model_returns_finite_range_and_range_rate():
    measurement = sensor_measurement_model(STATE, (0.0, 0.0, 0.0))
    assert measurement.shape == (2,)
    assert np.all(np.isfinite(measurement))
    assert measurement[0] > 0


def test_measurement_model_rejects_coincident_sensor_and_object():
    state = np.zeros(6)
    with pytest.raises(ValueError, match="coincide"):
        sensor_measurement_model(state, (0.0, 0.0, 0.0))


def test_analytical_jacobian_matches_finite_differences():
    sensor_position = np.array([100.0, -50.0, 25.0])
    analytical = sensor_measurement_jacobian(STATE, sensor_position)

    epsilon = 1e-5
    numerical = np.zeros((2, 6))

    for index in range(6):
        plus = STATE.copy()
        minus = STATE.copy()
        plus[index] += epsilon
        minus[index] -= epsilon

        numerical[:, index] = (
            sensor_measurement_model(plus, sensor_position)
            - sensor_measurement_model(minus, sensor_position)
        ) / (2.0 * epsilon)

    assert np.allclose(analytical, numerical, rtol=1e-5, atol=1e-7)


def test_simulated_measurements_are_reproducible_with_seed():
    first = simulate_multi_sensor_measurements(
        STATE, SENSORS, 10.0, rng=np.random.default_rng(42)
    )
    second = simulate_multi_sensor_measurements(
        STATE, SENSORS, 10.0, rng=np.random.default_rng(42)
    )

    assert first == second
    assert len(first) == len(SENSORS)
    assert all(item.source == "SIMULATED_LIDAR" for item in first)


def test_simulated_measurements_have_expected_sensor_ids():
    measurements = simulate_multi_sensor_measurements(
        STATE, SENSORS, 10.0, rng=np.random.default_rng(7)
    )
    assert {item.sensor_id for item in measurements} == {
        sensor.sensor_id for sensor in SENSORS
    }


def test_observability_returns_rank_and_singular_values():
    result = multi_sensor_observability(STATE, SENSORS)

    assert 0 <= result["rank"] <= 6
    assert result["state_dimension"] == 6
    assert result["singular_values"].shape == (6,)
    assert np.all(np.isfinite(result["singular_values"]))
    assert result["observability_matrix"].shape[1] == 6
    assert result["fully_observable_locally"] == (result["rank"] == 6)


def test_joint_update_reduces_position_and_velocity_uncertainty():
    ekf = make_filter()
    measurements = simulate_multi_sensor_measurements(
        STATE, SENSORS, 10.0, rng=np.random.default_rng(11)
    )

    result = joint_lidar_update(ekf, measurements, SENSORS)

    assert result.accepted
    assert result.sensor_count == len(SENSORS)
    assert result.position_uncertainty_after_m2 < (
        result.position_uncertainty_before_m2
    )
    assert result.velocity_uncertainty_after_m2ps2 < (
        result.velocity_uncertainty_before_m2ps2
    )
    assert np.all(np.isfinite(result.state))
    assert np.all(np.isfinite(result.covariance))
    assert np.allclose(result.covariance, result.covariance.T, atol=1e-10)
    assert np.linalg.eigvalsh(result.covariance)[0] >= -1e-9
    assert ekf.timestamp_s == 10.0


def test_joint_update_rejects_outlier_set_without_changing_filter():
    ekf = make_filter()
    original_state = ekf.state.copy()
    original_covariance = ekf.covariance.copy()

    measurements = tuple(
        SensorMeasurement(
            sensor_id=sensor.sensor_id,
            range_m=1_000_000.0,
            range_rate_mps=100_000.0,
            timestamp_s=10.0,
        )
        for sensor in SENSORS
    )

    result = joint_lidar_update(
        ekf,
        measurements,
        SENSORS,
        innovation_gate=1.0,
    )

    assert not result.accepted
    assert np.array_equal(ekf.state, original_state)
    assert np.array_equal(ekf.covariance, original_covariance)
    assert ekf.timestamp_s is None


def test_joint_update_requires_one_measurement_per_sensor():
    ekf = make_filter()
    measurements = simulate_multi_sensor_measurements(
        STATE, SENSORS, 10.0, rng=np.random.default_rng(12)
    )

    with pytest.raises(ValueError, match="one measurement"):
        joint_lidar_update(ekf, measurements[:-1], SENSORS)


def test_joint_update_rejects_mismatched_sensor_ids():
    ekf = make_filter()
    measurements = simulate_multi_sensor_measurements(
        STATE, SENSORS, 10.0, rng=np.random.default_rng(13)
    )
    wrong = list(measurements)
    wrong[0] = SensorMeasurement(
        "unknown_sensor",
        wrong[0].range_m,
        wrong[0].range_rate_mps,
        wrong[0].timestamp_s,
    )

    with pytest.raises(ValueError, match="match the configured"):
        joint_lidar_update(ekf, wrong, SENSORS)


def test_joint_update_requires_same_measurement_epoch():
    ekf = make_filter()
    measurements = list(
        simulate_multi_sensor_measurements(
            STATE, SENSORS, 10.0, rng=np.random.default_rng(14)
        )
    )
    first = measurements[0]
    measurements[0] = SensorMeasurement(
        first.sensor_id,
        first.range_m,
        first.range_rate_mps,
        11.0,
    )

    with pytest.raises(ValueError, match="share one finite timestamp"):
        joint_lidar_update(ekf, measurements, SENSORS)


def test_joint_update_rejects_backwards_timestamp():
    ekf = make_filter()
    ekf.timestamp_s = 20.0
    measurements = simulate_multi_sensor_measurements(
        STATE, SENSORS, 10.0, rng=np.random.default_rng(15)
    )

    with pytest.raises(ValueError, match="move backwards"):
        joint_lidar_update(ekf, measurements, SENSORS)


def test_observability_rejects_unordered_sample_times():
    with pytest.raises(ValueError, match="ordered"):
        multi_sensor_observability(
            STATE,
            SENSORS,
            sample_intervals_s=(0.0, 2.0, 1.0),
        )



def test_iterated_update_converges_and_reduces_uncertainty():
    ekf = make_filter()
    measurements = simulate_multi_sensor_measurements(
        STATE, SENSORS, 10.0, rng=np.random.default_rng(42)
    )

    result = iterated_joint_lidar_update(ekf, measurements, SENSORS)

    assert result.accepted
    assert result.converged
    assert result.iterations > 0
    assert result.normalized_step <= 1e-6
    assert result.sensor_count == len(SENSORS)
    assert result.position_uncertainty_after_m2 < result.position_uncertainty_before_m2
    assert result.velocity_uncertainty_after_m2ps2 < result.velocity_uncertainty_before_m2ps2
    assert np.linalg.norm(result.state[:3] - STATE[:3]) < 10.0
    assert np.all(np.isfinite(result.state))
    assert np.all(np.isfinite(result.covariance))
    assert np.allclose(result.covariance, result.covariance.T, atol=1e-10)
    assert np.linalg.eigvalsh(result.covariance)[0] > 0
    assert ekf.timestamp_s == 10.0


def test_iterated_update_rejects_gate_without_mutating_filter():
    ekf = make_filter()
    original_state = ekf.state.copy()
    original_covariance = ekf.covariance.copy()
    measurements = simulate_multi_sensor_measurements(
        STATE, SENSORS, 10.0, rng=np.random.default_rng(42)
    )

    result = iterated_joint_lidar_update(
        ekf, measurements, SENSORS, innovation_gate=1e-12
    )

    assert result.converged
    assert not result.accepted
    assert result.mahalanobis_squared > 1e-12
    assert np.array_equal(ekf.state, original_state)
    assert np.array_equal(ekf.covariance, original_covariance)
    assert ekf.timestamp_s is None


def test_iterated_update_nonconvergence_does_not_mutate_filter():
    ekf = make_filter()
    original_state = ekf.state.copy()
    original_covariance = ekf.covariance.copy()
    measurements = tuple(
        SensorMeasurement(
            sensor.sensor_id,
            1_000_000.0,
            100_000.0,
            10.0,
        )
        for sensor in SENSORS
    )

    with pytest.raises(RuntimeError, match="did not converge"):
        iterated_joint_lidar_update(ekf, measurements, SENSORS)

    assert np.array_equal(ekf.state, original_state)
    assert np.array_equal(ekf.covariance, original_covariance)
    assert ekf.timestamp_s is None


def test_iterated_update_rejects_invalid_innovation_gate():
    ekf = make_filter()
    measurements = simulate_multi_sensor_measurements(
        STATE, SENSORS, 10.0, rng=np.random.default_rng(43)
    )

    with pytest.raises(ValueError, match="innovation_gate"):
        iterated_joint_lidar_update(
            ekf, measurements, SENSORS, innovation_gate=0.0
        )

    assert ekf.timestamp_s is None


def test_iterated_update_rejects_non_positive_definite_prior():
    ekf = make_filter()
    ekf.covariance[0, 0] = -1.0
    original_state = ekf.state.copy()
    original_covariance = ekf.covariance.copy()
    measurements = simulate_multi_sensor_measurements(
        STATE, SENSORS, 10.0, rng=np.random.default_rng(44)
    )

    with pytest.raises(ValueError, match="positive-definite"):
        iterated_joint_lidar_update(ekf, measurements, SENSORS)

    assert np.array_equal(ekf.state, original_state)
    assert np.array_equal(ekf.covariance, original_covariance)
    assert ekf.timestamp_s is None
