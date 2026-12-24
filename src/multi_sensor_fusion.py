"""
ORBIT PULSE - Multi-Sensor Simulated LiDAR Fusion

Joint range/range-rate fusion from multiple simulated sensors.
All sensor positions are expressed in the same local relative RTN frame
as the estimated state. This is a short-horizon constant-velocity model,
not a full orbital propagator.

Measurements are synthetic and must never be presented as historical LiDAR.
"""

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from src.lidar_ekf import (
    STATE_SIZE,
    transition_matrix,
)


@dataclass(frozen=True)
class SensorGeometry:
    sensor_id: str
    position_rtn_m: tuple
    range_noise_std_m: float = 5.0
    range_rate_noise_std_mps: float = 0.05


@dataclass(frozen=True)
class SensorMeasurement:
    sensor_id: str
    range_m: float
    range_rate_mps: float
    timestamp_s: float
    source: str = "SIMULATED_LIDAR"


@dataclass(frozen=True)
class MultiSensorResult:
    state: np.ndarray
    covariance: np.ndarray
    innovation: np.ndarray
    innovation_covariance: np.ndarray
    kalman_gain: np.ndarray
    accepted: bool
    mahalanobis_squared: float
    sensor_count: int
    position_uncertainty_before_m2: float
    position_uncertainty_after_m2: float
    velocity_uncertainty_before_m2ps2: float
    velocity_uncertainty_after_m2ps2: float
    message: str


def _state_vector(value, name="state"):
    array = np.asarray(value, dtype=float)
    if array.shape != (STATE_SIZE,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite six-element vector.")
    return array.copy()


def _sensor_position(sensor):
    position = np.asarray(sensor.position_rtn_m, dtype=float)
    if position.shape != (3,) or not np.all(np.isfinite(position)):
        raise ValueError("Sensor position must be a finite 3D vector.")
    return position


def validate_sensor_geometry(sensors: Sequence[SensorGeometry]):
    sensors = tuple(sensors)

    if len(sensors) < 2:
        raise ValueError("At least two sensors are required.")

    ids = [sensor.sensor_id for sensor in sensors]
    if any(not isinstance(value, str) or not value.strip() for value in ids):
        raise ValueError("Every sensor must have a non-empty sensor_id.")
    if len(set(ids)) != len(ids):
        raise ValueError("Sensor IDs must be unique.")

    positions = []
    for sensor in sensors:
        position = _sensor_position(sensor)
        if (
            not np.isfinite(sensor.range_noise_std_m)
            or sensor.range_noise_std_m <= 0
            or not np.isfinite(sensor.range_rate_noise_std_mps)
            or sensor.range_rate_noise_std_mps <= 0
        ):
            raise ValueError("Sensor noise standard deviations must be positive.")
        positions.append(position)

    if len({tuple(position) for position in positions}) != len(positions):
        raise ValueError("Sensor positions must be distinct.")

    return sensors


def sensor_measurement_model(state, sensor_position_rtn_m):
    """Return [range, range-rate] for one sensor in the local RTN frame."""
    state = _state_vector(state)
    sensor_position = np.asarray(sensor_position_rtn_m, dtype=float)

    if sensor_position.shape != (3,) or not np.all(np.isfinite(sensor_position)):
        raise ValueError("sensor_position_rtn_m must be a finite 3D vector.")

    relative_position = state[:3] - sensor_position
    distance = float(np.linalg.norm(relative_position))

    if distance <= 1e-9:
        raise ValueError("Sensor and estimated object positions coincide.")

    range_rate = float(relative_position @ state[3:] / distance)
    return np.array([distance, range_rate], dtype=float)


def sensor_measurement_jacobian(state, sensor_position_rtn_m):
    """Analytical 2x6 Jacobian for range and range-rate."""
    state = _state_vector(state)
    sensor_position = np.asarray(sensor_position_rtn_m, dtype=float)

    if sensor_position.shape != (3,) or not np.all(np.isfinite(sensor_position)):
        raise ValueError("sensor_position_rtn_m must be a finite 3D vector.")

    relative_position = state[:3] - sensor_position
    velocity = state[3:]
    distance = float(np.linalg.norm(relative_position))

    if distance <= 1e-9:
        raise ValueError("Sensor and estimated object positions coincide.")

    dot_product = float(relative_position @ velocity)

    jacobian = np.zeros((2, STATE_SIZE), dtype=float)
    jacobian[0, :3] = relative_position / distance
    jacobian[1, :3] = (
        velocity / distance
        - dot_product * relative_position / distance**3
    )
    jacobian[1, 3:] = relative_position / distance

    return jacobian


def simulate_multi_sensor_measurements(
    true_state,
    sensors: Sequence[SensorGeometry],
    timestamp_s: float,
    *,
    rng=None,
):
    """Generate reproducible independent-noise measurements for each sensor."""
    true_state = _state_vector(true_state, "true_state")
    sensors = validate_sensor_geometry(sensors)

    if not np.isfinite(timestamp_s):
        raise ValueError("timestamp_s must be finite.")

    rng = np.random.default_rng() if rng is None else rng
    measurements = []

    for sensor in sensors:
        ideal = sensor_measurement_model(
            true_state,
            sensor.position_rtn_m,
        )
        noisy = ideal + np.array([
            rng.normal(0.0, sensor.range_noise_std_m),
            rng.normal(0.0, sensor.range_rate_noise_std_mps),
        ])

        measurements.append(
            SensorMeasurement(
                sensor_id=sensor.sensor_id,
                range_m=float(noisy[0]),
                range_rate_mps=float(noisy[1]),
                timestamp_s=float(timestamp_s),
            )
        )

    return tuple(measurements)


def multi_sensor_observability(
    state,
    sensors: Sequence[SensorGeometry],
    *,
    sample_intervals_s=(0.0, 1.0, 2.0, 3.0),
    rank_tolerance=None,
):
    """
    Evaluate local linearized observability over a sequence of time samples.

    Uses stacked H_k Phi_k matrices under the constant-velocity model.
    Rank is a local numerical diagnostic, not proof of global observability.
    """
    state = _state_vector(state)
    sensors = validate_sensor_geometry(sensors)
    intervals = np.asarray(sample_intervals_s, dtype=float)

    if (
        intervals.ndim != 1
        or intervals.size < 1
        or not np.all(np.isfinite(intervals))
        or np.any(intervals < 0)
        or np.any(np.diff(intervals) < 0)
    ):
        raise ValueError(
            "sample_intervals_s must be finite, non-negative and ordered."
        )

    blocks = []
    for elapsed in intervals:
        transition = (
            np.eye(STATE_SIZE)
            if elapsed == 0.0
            else transition_matrix(float(elapsed))
        )
        propagated_state = transition @ state

        measurement_jacobians = [
            sensor_measurement_jacobian(
                propagated_state,
                sensor.position_rtn_m,
            )
            for sensor in sensors
        ]
        h = np.vstack(measurement_jacobians)
        blocks.append(h @ transition)

    observability_matrix = np.vstack(blocks)
    singular_values = np.linalg.svd(
        observability_matrix,
        compute_uv=False,
    )

    if rank_tolerance is None:
        tolerance = (
            max(observability_matrix.shape)
            * np.finfo(float).eps
            * singular_values[0]
        )
    else:
        if not np.isfinite(rank_tolerance) or rank_tolerance <= 0:
            raise ValueError("rank_tolerance must be positive and finite.")
        tolerance = float(rank_tolerance)

    rank = int(np.sum(singular_values > tolerance))
    smallest = float(singular_values[-1])
    condition_number = (
        float(singular_values[0] / smallest)
        if smallest > tolerance
        else float("inf")
    )

    return {
        "rank": rank,
        "state_dimension": STATE_SIZE,
        "fully_observable_locally": rank == STATE_SIZE,
        "singular_values": singular_values,
        "condition_number": condition_number,
        "rank_tolerance": tolerance,
        "observability_matrix": observability_matrix,
    }


def joint_lidar_update(
    ekf,
    measurements: Sequence[SensorMeasurement],
    sensors: Sequence[SensorGeometry],
    *,
    innovation_gate: Optional[float] = None,
):
    """
    Assimilate one same-epoch set of sensor measurements into an existing LidarEKF.

    Uses one stacked innovation and a Joseph-form covariance update.
    A rejected measurement set leaves the filter state and covariance unchanged.
    """
    sensors = validate_sensor_geometry(sensors)
    measurements = tuple(measurements)

    if len(measurements) != len(sensors):
        raise ValueError("Exactly one measurement per configured sensor is required.")

    if innovation_gate is not None and (
        not np.isfinite(innovation_gate) or innovation_gate <= 0
    ):
        raise ValueError("innovation_gate must be positive and finite.")

    sensor_by_id = {sensor.sensor_id: sensor for sensor in sensors}
    measurement_ids = [measurement.sensor_id for measurement in measurements]

    if len(set(measurement_ids)) != len(measurement_ids):
        raise ValueError("Duplicate sensor measurements are not allowed.")
    if set(measurement_ids) != set(sensor_by_id):
        raise ValueError("Measurements must match the configured sensor IDs.")

    timestamps = np.array(
        [measurement.timestamp_s for measurement in measurements],
        dtype=float,
    )
    if not np.all(np.isfinite(timestamps)) or not np.allclose(
        timestamps, timestamps[0], rtol=0.0, atol=1e-9
    ):
        raise ValueError("All sensor measurements must share one finite timestamp.")

    timestamp_s = float(timestamps[0])
    if ekf.timestamp_s is not None and timestamp_s < ekf.timestamp_s:
        raise ValueError("Measurement timestamp cannot move backwards.")

    state = _state_vector(ekf.state)
    covariance = np.asarray(ekf.covariance, dtype=float).copy()

    if (
        covariance.shape != (STATE_SIZE, STATE_SIZE)
        or not np.all(np.isfinite(covariance))
        or not np.allclose(covariance, covariance.T, atol=1e-8)
    ):
        raise ValueError("EKF covariance must be finite and symmetric.")

    ordered = sorted(measurements, key=lambda item: item.sensor_id)
    h_blocks = []
    predicted_blocks = []
    observed_blocks = []
    noise_variances = []

    for measurement in ordered:
        sensor = sensor_by_id[measurement.sensor_id]

        if (
            not np.isfinite(measurement.range_m)
            or measurement.range_m <= 0
            or not np.isfinite(measurement.range_rate_mps)
        ):
            raise ValueError("Sensor measurement values must be finite and range positive.")

        h_blocks.append(
            sensor_measurement_jacobian(state, sensor.position_rtn_m)
        )
        predicted_blocks.append(
            sensor_measurement_model(state, sensor.position_rtn_m)
        )
        observed_blocks.append([
            measurement.range_m,
            measurement.range_rate_mps,
        ])
        noise_variances.extend([
            sensor.range_noise_std_m**2,
            sensor.range_rate_noise_std_mps**2,
        ])

    h = np.vstack(h_blocks)
    predicted = np.concatenate(predicted_blocks)
    observed = np.asarray(observed_blocks, dtype=float).reshape(-1)
    noise = np.diag(noise_variances)

    innovation = observed - predicted
    innovation_covariance = h @ covariance @ h.T + noise
    innovation_covariance = 0.5 * (
        innovation_covariance + innovation_covariance.T
    )

    gain = np.linalg.solve(
        innovation_covariance,
        h @ covariance,
    ).T

    mahalanobis_squared = float(
        innovation @ np.linalg.solve(innovation_covariance, innovation)
    )

    position_before = float(np.trace(covariance[:3, :3]))
    velocity_before = float(np.trace(covariance[3:, 3:]))

    if innovation_gate is not None and mahalanobis_squared > innovation_gate:
        return MultiSensorResult(
            state=state.copy(),
            covariance=covariance.copy(),
            innovation=innovation,
            innovation_covariance=innovation_covariance,
            kalman_gain=gain,
            accepted=False,
            mahalanobis_squared=mahalanobis_squared,
            sensor_count=len(sensors),
            position_uncertainty_before_m2=position_before,
            position_uncertainty_after_m2=position_before,
            velocity_uncertainty_before_m2ps2=velocity_before,
            velocity_uncertainty_after_m2ps2=velocity_before,
            message="Joint measurement set rejected by the innovation gate.",
        )

    identity = np.eye(STATE_SIZE)
    residual_map = identity - gain @ h
    updated_state = state + gain @ innovation
    updated_covariance = (
        residual_map @ covariance @ residual_map.T
        + gain @ noise @ gain.T
    )
    updated_covariance = 0.5 * (
        updated_covariance + updated_covariance.T
    )

    eigenvalues = np.linalg.eigvalsh(updated_covariance)
    scale = max(1.0, float(np.max(np.abs(eigenvalues))))
    if eigenvalues[0] < -1e-10 * scale:
        raise np.linalg.LinAlgError(
            "Joint update produced a materially non-PSD covariance."
        )

    ekf.state = updated_state
    ekf.covariance = updated_covariance
    ekf.timestamp_s = timestamp_s

    return MultiSensorResult(
        state=updated_state.copy(),
        covariance=updated_covariance.copy(),
        innovation=innovation,
        innovation_covariance=innovation_covariance,
        kalman_gain=gain,
        accepted=True,
        mahalanobis_squared=mahalanobis_squared,
        sensor_count=len(sensors),
        position_uncertainty_before_m2=position_before,
        position_uncertainty_after_m2=float(
            np.trace(updated_covariance[:3, :3])
        ),
        velocity_uncertainty_before_m2ps2=velocity_before,
        velocity_uncertainty_after_m2ps2=float(
            np.trace(updated_covariance[3:, 3:])
        ),
        message="Joint simulated multi-sensor measurement set assimilated.",
    )

@dataclass(frozen=True)
class IteratedMultiSensorResult:
    """Diagnostics from a prior-preserving iterated multi-sensor update."""

    state: np.ndarray
    covariance: np.ndarray
    innovation: np.ndarray
    innovation_covariance: np.ndarray
    accepted: bool
    converged: bool
    iterations: int
    objective: float
    normalized_step: float
    mahalanobis_squared: float
    sensor_count: int
    position_uncertainty_before_m2: float
    position_uncertainty_after_m2: float
    velocity_uncertainty_before_m2ps2: float
    velocity_uncertainty_after_m2ps2: float
    message: str

def _joint_measurement_system(state, ordered_measurements, sensor_by_id):
    """Build stacked prediction, Jacobian, observation and noise matrix."""
    h_blocks = []
    predicted_blocks = []
    observed_blocks = []
    noise_variances = []

    for measurement in ordered_measurements:
        sensor = sensor_by_id[measurement.sensor_id]
        h_blocks.append(
            sensor_measurement_jacobian(state, sensor.position_rtn_m)
        )
        predicted_blocks.append(
            sensor_measurement_model(state, sensor.position_rtn_m)
        )
        observed_blocks.append([
            measurement.range_m,
            measurement.range_rate_mps,
        ])
        noise_variances.extend([
            sensor.range_noise_std_m ** 2,
            sensor.range_rate_noise_std_mps ** 2,
        ])

    return (
        np.vstack(h_blocks),
        np.concatenate(predicted_blocks),
        np.asarray(observed_blocks, dtype=float).reshape(-1),
        np.diag(noise_variances),
    )


def iterated_joint_lidar_update(
    ekf,
    measurements: Sequence[SensorMeasurement],
    sensors: Sequence[SensorGeometry],
    *,
    innovation_gate: Optional[float] = None,
    max_iterations: int = 100,
    step_tolerance: float = 1e-6,
    objective_tolerance: float = 1e-10,
    minimum_damping: float = 1.0 / 1024.0,
):
    """
    Prior-preserving iterated EKF update for a same-epoch sensor set.

    The original prior is held fixed throughout iteration. The final
    covariance is calculated once from the final linearization.
    The filter is modified only after successful convergence and
    covariance validation.
    """
    sensors = validate_sensor_geometry(sensors)
    measurements = tuple(measurements)

    if len(measurements) != len(sensors):
        raise ValueError("Exactly one measurement per configured sensor is required.")

    if not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer.")

    for value, name in (
        (step_tolerance, "step_tolerance"),
        (objective_tolerance, "objective_tolerance"),
        (minimum_damping, "minimum_damping"),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite.")

    if minimum_damping > 1:
        raise ValueError("minimum_damping cannot exceed 1.")

    if innovation_gate is not None and (
        not np.isfinite(innovation_gate) or innovation_gate <= 0
    ):
        raise ValueError("innovation_gate must be positive and finite.")

    sensor_by_id = {sensor.sensor_id: sensor for sensor in sensors}
    measurement_ids = [item.sensor_id for item in measurements]

    if len(set(measurement_ids)) != len(measurement_ids):
        raise ValueError("Duplicate sensor measurements are not allowed.")
    if set(measurement_ids) != set(sensor_by_id):
        raise ValueError("Measurements must match the configured sensor IDs.")

    timestamps = np.asarray(
        [item.timestamp_s for item in measurements],
        dtype=float,
    )
    if not np.all(np.isfinite(timestamps)) or not np.allclose(
        timestamps, timestamps[0], rtol=0.0, atol=1e-9
    ):
        raise ValueError("All sensor measurements must share one finite timestamp.")

    timestamp_s = float(timestamps[0])
    if ekf.timestamp_s is not None and timestamp_s < ekf.timestamp_s:
        raise ValueError("Measurement timestamp cannot move backwards.")

    prior_state = _state_vector(ekf.state)
    prior_covariance = np.asarray(ekf.covariance, dtype=float).copy()

    if (
        prior_covariance.shape != (STATE_SIZE, STATE_SIZE)
        or not np.all(np.isfinite(prior_covariance))
        or not np.allclose(prior_covariance, prior_covariance.T, atol=1e-8)
    ):
        raise ValueError("EKF covariance must be finite and symmetric.")

    prior_covariance = 0.5 * (
        prior_covariance + prior_covariance.T
    )
    prior_eigenvalues = np.linalg.eigvalsh(prior_covariance)
    prior_scale = max(
        float(np.max(np.abs(prior_eigenvalues))),
        np.finfo(float).tiny,
    )
    if prior_eigenvalues[0] <= 0:
        raise ValueError(
            "IEKF requires a positive-definite prior covariance."
        )

    try:
        prior_cholesky = np.linalg.cholesky(prior_covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "IEKF prior covariance must admit Cholesky factorization."
        ) from exc

    ordered = sorted(measurements, key=lambda item: item.sensor_id)
    for item in ordered:
        if (
            not np.isfinite(item.range_m)
            or item.range_m <= 0
            or not np.isfinite(item.range_rate_mps)
        ):
            raise ValueError(
                "Sensor measurement values must be finite and range positive."
            )

    h0, predicted0, observed, noise = _joint_measurement_system(
        prior_state, ordered, sensor_by_id
    )

    try:
        noise_cholesky = np.linalg.cholesky(noise)
    except np.linalg.LinAlgError as exc:
        raise np.linalg.LinAlgError(
            "Measurement noise covariance is not positive definite."
        ) from exc

    def whiten_prior(state):
        return np.linalg.solve(prior_cholesky, state - prior_state)

    def whiten_measurement(state):
        _, predicted, _, _ = _joint_measurement_system(
            state, ordered, sensor_by_id
        )
        return np.linalg.solve(noise_cholesky, observed - predicted)

    def objective(state):
        prior_residual = whiten_prior(state)
        measurement_residual = whiten_measurement(state)
        return float(
            prior_residual @ prior_residual
            + measurement_residual @ measurement_residual
        )

    # Build the augmented least-squares system directly. Avoid forming
    # A.T @ A: doing so squares the condition number.
    prior_whitener = np.linalg.solve(
        prior_cholesky, np.eye(STATE_SIZE)
    )
    measurement_whitener = np.linalg.solve(
        noise_cholesky, np.eye(noise.shape[0])
    )

    def least_squares_system(state):
        h, predicted, _, _ = _joint_measurement_system(
            state, ordered, sensor_by_id
        )
        prior_residual = prior_whitener @ (state - prior_state)
        measurement_residual = measurement_whitener @ (
            predicted - observed
        )

        design = np.vstack((
            prior_whitener,
            measurement_whitener @ h,
        ))
        residual = np.concatenate((
            prior_residual,
            measurement_residual,
        ))
        return design, residual, h, predicted

    estimate = prior_state.copy()
    current_objective = objective(estimate)
    converged = False
    normalized_step = float("inf")
    iterations = 0

    for iteration in range(1, max_iterations + 1):
        design, residual, _, _ = least_squares_system(estimate)

        try:
            direction, _, rank, singular_values = np.linalg.lstsq(
                design, -residual, rcond=None
            )
        except np.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError(
                "IEKF augmented least-squares system could not be solved."
            ) from exc

        if (
            rank < STATE_SIZE
            or not np.all(np.isfinite(direction))
            or not np.all(np.isfinite(singular_values))
        ):
            break

        scale_vector = np.sqrt(np.diag(prior_covariance))
        normalized_direction = float(
            np.linalg.norm(direction / scale_vector)
        )

        damping = 1.0
        accepted_trial = False

        while damping >= minimum_damping:
            candidate = estimate + damping * direction

            try:
                candidate_objective = objective(candidate)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                candidate_objective = float("inf")

            if (
                np.isfinite(candidate_objective)
                and candidate_objective < current_objective
            ):
                accepted_trial = True
                break

            damping *= 0.5

        iterations = iteration

        if not accepted_trial:
            # A failed line search can indicate numerical stationarity.
            # Require both a tiny prior-scaled Newton direction and a
            # tiny Newton decrement before accepting that stationary point.
            newton_decrement_squared = float(
                np.linalg.norm(design @ direction) ** 2
            )
            stationarity_tolerance = 1e-5

            normalized_step = normalized_direction
            if (
                normalized_direction <= stationarity_tolerance
                and np.sqrt(newton_decrement_squared)
                <= stationarity_tolerance
            ):
                converged = True
            break

        normalized_step = float(
            np.linalg.norm(
                (candidate - estimate) / scale_vector
            )
        )
        objective_improvement = current_objective - candidate_objective

        estimate = candidate
        current_objective = candidate_objective

        if (
            normalized_step <= step_tolerance
            and objective_improvement <= objective_tolerance
        ):
            converged = True
            break

    if not converged:
        raise RuntimeError(
            "IEKF did not converge; filter state and covariance were not changed. "
            f"Iterations={iterations}, normalized_step={normalized_step:.6g}, "
            f"objective={current_objective:.12g}, "
            f"newton_decrement_squared={newton_decrement_squared if 'newton_decrement_squared' in locals() else float('nan'):.6g}."
        )

    final_design, final_residual, h_final, predicted_final = (
        least_squares_system(estimate)
    )

    try:
        _, final_singular_values, final_right_vectors = np.linalg.svd(
            final_design, full_matrices=False
        )
    except np.linalg.LinAlgError as exc:
        raise np.linalg.LinAlgError(
            "Final IEKF least-squares factorization failed."
        ) from exc

    if (
        len(final_singular_values) != STATE_SIZE
        or not np.all(np.isfinite(final_singular_values))
        or np.any(final_singular_values <= 0)
    ):
        raise np.linalg.LinAlgError(
            "Final IEKF system is rank deficient; posterior covariance "
            "cannot be validated."
        )

    inverse_squared_singular_values = (
        1.0 / np.square(final_singular_values)
    )
    posterior_covariance = (
        final_right_vectors.T * inverse_squared_singular_values
    ) @ final_right_vectors
    posterior_covariance = 0.5 * (
        posterior_covariance + posterior_covariance.T
    )

    posterior_eigenvalues = np.linalg.eigvalsh(posterior_covariance)
    posterior_scale = max(
        float(np.max(np.abs(posterior_eigenvalues))),
        np.finfo(float).tiny,
    )
    if (
        not np.all(np.isfinite(posterior_covariance))
        or posterior_eigenvalues[0] <= 0
    ):
        raise np.linalg.LinAlgError(
            "Final IEKF covariance is not positive definite."
        )

    innovation = observed - predicted_final
    innovation_covariance = (
        h0 @ prior_covariance @ h0.T + noise
    )
    innovation_covariance = 0.5 * (
        innovation_covariance + innovation_covariance.T
    )

    try:
        mahalanobis_squared = float(
            innovation @ np.linalg.solve(
                innovation_covariance, innovation
            )
        )
    except np.linalg.LinAlgError as exc:
        raise np.linalg.LinAlgError(
            "IEKF innovation covariance could not be solved."
        ) from exc

    position_before = float(np.trace(prior_covariance[:3, :3]))
    velocity_before = float(np.trace(prior_covariance[3:, 3:]))

    if (
        innovation_gate is not None
        and mahalanobis_squared > innovation_gate
    ):
        return IteratedMultiSensorResult(
            state=prior_state.copy(),
            covariance=prior_covariance.copy(),
            innovation=innovation,
            innovation_covariance=innovation_covariance,
            accepted=False,
            converged=True,
            iterations=iterations,
            objective=current_objective,
            normalized_step=normalized_step,
            mahalanobis_squared=mahalanobis_squared,
            sensor_count=len(sensors),
            position_uncertainty_before_m2=position_before,
            position_uncertainty_after_m2=position_before,
            velocity_uncertainty_before_m2ps2=velocity_before,
            velocity_uncertainty_after_m2ps2=velocity_before,
            message="Converged estimate rejected by the innovation gate.",
        )

    ekf.state = estimate.copy()
    ekf.covariance = posterior_covariance.copy()
    ekf.timestamp_s = timestamp_s

    return IteratedMultiSensorResult(
        state=estimate.copy(),
        covariance=posterior_covariance.copy(),
        innovation=innovation,
        innovation_covariance=innovation_covariance,
        accepted=True,
        converged=True,
        iterations=iterations,
        objective=current_objective,
        normalized_step=normalized_step,
        mahalanobis_squared=mahalanobis_squared,
        sensor_count=len(sensors),
        position_uncertainty_before_m2=position_before,
        position_uncertainty_after_m2=float(
            np.trace(posterior_covariance[:3, :3])
        ),
        velocity_uncertainty_before_m2ps2=velocity_before,
        velocity_uncertainty_after_m2ps2=float(
            np.trace(posterior_covariance[3:, 3:])
        ),
        message=(
            "Iterated joint simulated sensor update converged. "
            "Posterior covariance is a local linearized approximation."
        ),
    )

