
"""
ORBIT PULSE - Simulated LiDAR Extended Kalman Filter
====================================================

Estimates a six-dimensional relative RTN state from simulated
range and range-rate measurements.

State order:
    [r, t, n, rdot, tdot, ndot]

Units:
    Position: m
    Velocity: m/s
    Time: s
    Range: m
    Range rate: m/s

IMPORTANT SCIENTIFIC LIMITATIONS
--------------------------------
1. ESA relative RTN states are not Earth-centred inertial states.
2. The initial transition model is constant velocity over short intervals.
3. Range and range-rate observations are simulated, not historical LiDAR.
4. The observer is assumed to be at the origin of the relative RTN frame.
5. This model does not include RTN frame rotation or orbital perturbations.
6. Observability depends on measurement geometry and repeated observations.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np


STATE_SIZE = 6
MEASUREMENT_SIZE = 2

POSITION_INDICES = (0, 1, 2)
VELOCITY_INDICES = (3, 4, 5)


@dataclass(frozen=True)
class LidarMeasurement:
    """Simulated range and range-rate observation."""

    range_m: float
    range_rate_mps: float
    timestamp_s: float
    range_noise_std_m: float
    range_rate_noise_std_mps: float
    source: str = "SIMULATED_LIDAR"


@dataclass(frozen=True)
class EKFResult:
    """State estimate and diagnostics after a filter operation."""

    state: np.ndarray
    covariance: np.ndarray
    operation: str
    innovation: Optional[np.ndarray]
    innovation_covariance: Optional[np.ndarray]
    kalman_gain: Optional[np.ndarray]
    uncertainty_before: float
    uncertainty_after: float
    accepted: bool
    message: str


def _as_vector(value, size: int, name: str) -> np.ndarray:
    """Validate and return a finite one-dimensional vector."""

    result = np.asarray(value, dtype=float)

    if result.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},).")

    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values.")

    return result.copy()


def _validate_covariance(
    covariance,
    size: int,
    name: str,
) -> np.ndarray:
    """Validate a symmetric positive-semidefinite covariance matrix."""

    matrix = np.asarray(covariance, dtype=float)

    if matrix.shape != (size, size):
        raise ValueError(
            f"{name} must have shape ({size}, {size})."
        )

    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains non-finite values.")

    if not np.allclose(
        matrix,
        matrix.T,
        rtol=1e-10,
        atol=1e-10,
    ):
        raise ValueError(f"{name} must be symmetric.")

    matrix = 0.5 * (matrix + matrix.T)

    eigenvalues = np.linalg.eigvalsh(matrix)

    scale = max(
        float(np.max(np.abs(eigenvalues))),
        np.finfo(float).tiny,
    )

    if eigenvalues[0] < -1e-10 * scale:
        raise ValueError(
            f"{name} must be positive semidefinite."
        )

    return matrix.copy()


def _uncertainty(covariance: np.ndarray) -> float:
    """Return trace as a simple aggregate uncertainty diagnostic."""

    return float(np.trace(covariance))


def transition_matrix(dt: float) -> np.ndarray:
    """
    Construct the constant-velocity state transition matrix.

    Position evolves according to:
        r(t + dt) = r(t) + velocity * dt

    Velocity remains constant over this short interval.
    """

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive.")

    matrix = np.eye(STATE_SIZE, dtype=float)

    matrix[0, 3] = dt
    matrix[1, 4] = dt
    matrix[2, 5] = dt

    return matrix


def acceleration_process_noise(
    dt: float,
    acceleration_noise_std: float,
) -> np.ndarray:
    """
    Construct discrete white-acceleration process covariance.

    The same independent acceleration-noise intensity is assumed
    along the three RTN axes.

    This is a tunable simulation assumption, not an ESA measurement.
    """

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive.")

    if (
        not np.isfinite(acceleration_noise_std)
        or acceleration_noise_std < 0
    ):
        raise ValueError(
            "acceleration_noise_std must be finite and non-negative."
        )

    q = acceleration_noise_std ** 2

    block = np.array(
        [
            [dt ** 4 / 4.0, dt ** 3 / 2.0],
            [dt ** 3 / 2.0, dt ** 2],
        ],
        dtype=float,
    ) * q

    noise = np.zeros(
        (STATE_SIZE, STATE_SIZE),
        dtype=float,
    )

    for position_index, velocity_index in zip(
        POSITION_INDICES,
        VELOCITY_INDICES,
    ):
        indices = [position_index, velocity_index]
        noise[np.ix_(indices, indices)] = block

    return noise


def measurement_model(state: np.ndarray) -> np.ndarray:
    """
    Predict range and range rate from relative position/velocity.

    Observer location is assumed to be the origin of the relative
    RTN frame.

    h(x) = [||r||, (r dot v) / ||r||]
    """

    state = _as_vector(state, STATE_SIZE, "state")

    position = state[:3]
    velocity = state[3:]

    distance = float(np.linalg.norm(position))

    if distance <= 1e-9:
        raise ValueError(
            "Range measurement is undefined at zero relative distance."
        )

    range_rate = float(np.dot(position, velocity) / distance)

    return np.array(
        [distance, range_rate],
        dtype=float,
    )


def measurement_jacobian(state: np.ndarray) -> np.ndarray:
    """
    Analytic Jacobian of the range/range-rate measurement model.

    The range derivative is r / ||r||.

    The range-rate derivatives are:
        d(range_rate)/dr = v/range - (r dot v)r/range^3
        d(range_rate)/dv = r/range
    """

    state = _as_vector(state, STATE_SIZE, "state")

    position = state[:3]
    velocity = state[3:]

    distance = float(np.linalg.norm(position))

    if distance <= 1e-9:
        raise ValueError(
            "Measurement Jacobian is undefined at zero range."
        )

    radial_velocity = float(np.dot(position, velocity))

    jacobian = np.zeros(
        (MEASUREMENT_SIZE, STATE_SIZE),
        dtype=float,
    )

    jacobian[0, :3] = position / distance

    jacobian[1, :3] = (
        velocity / distance
        - radial_velocity * position / distance ** 3
    )

    jacobian[1, 3:] = position / distance

    return jacobian


def simulate_lidar_measurement(
    true_state,
    timestamp_s: float,
    *,
    range_noise_std_m: float = 5.0,
    range_rate_noise_std_mps: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> LidarMeasurement:
    """
    Generate a noisy simulated range/range-rate measurement.

    The random generator can be seeded externally for reproducibility.
    """

    state = _as_vector(true_state, STATE_SIZE, "true_state")

    if not np.isfinite(timestamp_s):
        raise ValueError("timestamp_s must be finite.")

    if (
        not np.isfinite(range_noise_std_m)
        or range_noise_std_m <= 0
    ):
        raise ValueError(
            "range_noise_std_m must be finite and positive."
        )

    if (
        not np.isfinite(range_rate_noise_std_mps)
        or range_rate_noise_std_mps <= 0
    ):
        raise ValueError(
            "range_rate_noise_std_mps must be finite and positive."
        )

    if rng is None:
        rng = np.random.default_rng()

    ideal = measurement_model(state)

    noisy = ideal + rng.normal(
        loc=0.0,
        scale=[
            range_noise_std_m,
            range_rate_noise_std_mps,
        ],
    )

    return LidarMeasurement(
        range_m=float(noisy[0]),
        range_rate_mps=float(noisy[1]),
        timestamp_s=float(timestamp_s),
        range_noise_std_m=float(range_noise_std_m),
        range_rate_noise_std_mps=float(
            range_rate_noise_std_mps
        ),
    )


class LidarEKF:
    """
    Extended Kalman Filter for simulated relative-state LiDAR fusion.

    The filter does not claim to estimate a full orbital trajectory.
    It estimates a short-horizon relative state under the documented
    constant-velocity approximation.
    """

    def __init__(
        self,
        initial_state,
        initial_covariance,
        *,
        acceleration_noise_std: float = 0.01,
    ):
        self.state = _as_vector(
            initial_state,
            STATE_SIZE,
            "initial_state",
        )

        self.covariance = _validate_covariance(
            initial_covariance,
            STATE_SIZE,
            "initial_covariance",
        )

        if (
            not np.isfinite(acceleration_noise_std)
            or acceleration_noise_std < 0
        ):
            raise ValueError(
                "acceleration_noise_std must be finite and non-negative."
            )

        self.acceleration_noise_std = float(
            acceleration_noise_std
        )

        self.timestamp_s = None

    def predict(self, dt: float) -> EKFResult:
        """Propagate state and covariance through the motion model."""

        transition = transition_matrix(dt)

        process_noise = acceleration_process_noise(
            dt,
            self.acceleration_noise_std,
        )

        uncertainty_before = _uncertainty(self.covariance)

        predicted_state = transition @ self.state

        predicted_covariance = (
            transition
            @ self.covariance
            @ transition.T
            + process_noise
        )

        predicted_covariance = 0.5 * (
            predicted_covariance + predicted_covariance.T
        )

        predicted_covariance = _validate_covariance(
            predicted_covariance,
            STATE_SIZE,
            "predicted_covariance",
        )

        self.state = predicted_state
        self.covariance = predicted_covariance

        if self.timestamp_s is not None:
            self.timestamp_s += dt

        return EKFResult(
            state=self.state.copy(),
            covariance=self.covariance.copy(),
            operation="predict",
            innovation=None,
            innovation_covariance=None,
            kalman_gain=None,
            uncertainty_before=uncertainty_before,
            uncertainty_after=_uncertainty(self.covariance),
            accepted=True,
            message=(
                "State predicted using short-interval constant-velocity "
                "model and acceleration process noise."
            ),
        )

    def update(
        self,
        measurement,
        *,
        range_noise_std_m: float,
        range_rate_noise_std_mps: float,
        timestamp_s: Optional[float] = None,
        innovation_gate: Optional[float] = None,
    ) -> EKFResult:
        """
        Update state using a range/range-rate measurement.

        Covariance is updated using the Joseph stabilized form:
            P = (I-KH)P(I-KH)^T + KRK^T

        Optional innovation_gate is a squared Mahalanobis-distance
        threshold. A rejected measurement does not change filter state.
        """

        z = _as_vector(
            measurement,
            MEASUREMENT_SIZE,
            "measurement",
        )

        if (
            not np.isfinite(range_noise_std_m)
            or range_noise_std_m <= 0
            or not np.isfinite(range_rate_noise_std_mps)
            or range_rate_noise_std_mps <= 0
        ):
            raise ValueError(
                "Measurement noise standard deviations must be positive."
            )

        if timestamp_s is not None:
            if not np.isfinite(timestamp_s):
                raise ValueError("timestamp_s must be finite.")

            if (
                self.timestamp_s is not None
                and timestamp_s < self.timestamp_s
            ):
                raise ValueError(
                    "Measurement timestamp cannot move backwards."
                )

        if (
            innovation_gate is not None
            and (
                not np.isfinite(innovation_gate)
                or innovation_gate <= 0
            )
        ):
            raise ValueError(
                "innovation_gate must be finite and positive."
            )

        h = measurement_jacobian(self.state)
        predicted_measurement = measurement_model(self.state)

        measurement_noise = np.diag(
            [
                range_noise_std_m ** 2,
                range_rate_noise_std_mps ** 2,
            ]
        )

        innovation = z - predicted_measurement

        innovation_covariance = (
            h @ self.covariance @ h.T
            + measurement_noise
        )

        innovation_covariance = 0.5 * (
            innovation_covariance + innovation_covariance.T
        )

        try:
            # Solve rather than explicitly invert S.
            gain = np.linalg.solve(
                innovation_covariance,
                h @ self.covariance,
            ).T
        except np.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError(
                "Innovation covariance could not be solved."
            ) from exc

        mahalanobis_squared = float(
            innovation
            @ np.linalg.solve(
                innovation_covariance,
                innovation,
            )
        )

        uncertainty_before = _uncertainty(self.covariance)

        if (
            innovation_gate is not None
            and mahalanobis_squared > innovation_gate
        ):
            return EKFResult(
                state=self.state.copy(),
                covariance=self.covariance.copy(),
                operation="update",
                innovation=innovation.copy(),
                innovation_covariance=innovation_covariance.copy(),
                kalman_gain=gain.copy(),
                uncertainty_before=uncertainty_before,
                uncertainty_after=uncertainty_before,
                accepted=False,
                message=(
                    "Measurement rejected by innovation gate. "
                    f"Squared Mahalanobis distance: {mahalanobis_squared:.6g}."
                ),
            )

        updated_state = self.state + gain @ innovation

        identity = np.eye(STATE_SIZE)
        residual_operator = identity - gain @ h

        # Joseph form improves numerical stability.
        updated_covariance = (
            residual_operator
            @ self.covariance
            @ residual_operator.T
            + gain
            @ measurement_noise
            @ gain.T
        )

        updated_covariance = 0.5 * (
            updated_covariance + updated_covariance.T
        )

        updated_covariance = _validate_covariance(
            updated_covariance,
            STATE_SIZE,
            "updated_covariance",
        )

        self.state = updated_state
        self.covariance = updated_covariance

        if timestamp_s is not None:
            self.timestamp_s = float(timestamp_s)

        return EKFResult(
            state=self.state.copy(),
            covariance=self.covariance.copy(),
            operation="update",
            innovation=innovation.copy(),
            innovation_covariance=innovation_covariance.copy(),
            kalman_gain=gain.copy(),
            uncertainty_before=uncertainty_before,
            uncertainty_after=_uncertainty(self.covariance),
            accepted=True,
            message=(
                "Range/range-rate measurement assimilated using "
                "the EKF Joseph covariance update."
            ),
        )
