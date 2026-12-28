"""
ORBIT PULSE - Secondary Conjunction Assessment (SCA).

Prototype geometric screening using user-supplied, epoch-aligned Cartesian
states in an Earth-centred equatorial inertial frame.

Propagation model:
    Two-body Earth gravity + first-order J2 perturbation.
    Fixed maximum integration step with classical RK4.

Limitations:
    - No covariance propagation or collision probability (Pc).
    - No atmospheric drag, third-body gravity, SRP, or manoeuvre execution model.
    - Input catalogue completeness and state accuracy are not verified.
    - Results are screening estimates, not operational collision-avoidance advice.
"""

from dataclasses import dataclass
from typing import Tuple

import numpy as np


MU_EARTH_M3_S2 = 3.986004418e14
EARTH_EQUATORIAL_RADIUS_M = 6_378_137.0
EARTH_J2 = 1.08262668e-3
SUPPORTED_FRAME = "ECI_EARTH_EQUATORIAL"


@dataclass(frozen=True)
class CartesianObjectState:
    """One object's Cartesian state at the shared catalogue epoch."""

    object_id: str
    epoch_s: float
    position_m: Tuple[float, float, float]
    velocity_m_s: Tuple[float, float, float]
    frame: str = SUPPORTED_FRAME


@dataclass(frozen=True)
class SCAConfig:
    """Numerical and geometric screening configuration."""

    screening_radius_m: float = 1_000.0
    sample_interval_s: float = 30.0
    max_integration_step_s: float = 5.0
    improvement_tolerance_m: float = 1.0


def _validate_config(config):
    if not isinstance(config, SCAConfig):
        raise TypeError("config must be an SCAConfig instance.")

    rules = (
        ("screening_radius_m", True),
        ("sample_interval_s", True),
        ("max_integration_step_s", True),
        ("improvement_tolerance_m", False),
    )

    for name, strictly_positive in rules:
        try:
            value = float(getattr(config, name))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a finite number.") from exc

        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite.")

        if strictly_positive and value <= 0.0:
            raise ValueError(f"{name} must be positive.")

        if not strictly_positive and value < 0.0:
            raise ValueError(f"{name} must be non-negative.")


@dataclass(frozen=True)
class EncounterComparison:
    """Baseline and post-manoeuvre closest-approach comparison."""

    object_id: str
    baseline_minimum_separation_m: float
    baseline_closest_approach_s: float
    maneuvered_minimum_separation_m: float
    maneuvered_closest_approach_s: float
    classification: str
    baseline_screened: bool
    maneuvered_screened: bool
    surrounding_positions_m: Tuple[Tuple[float, float, float], ...]
    baseline_relative_positions_m: Tuple[Tuple[float, float, float], ...]
    maneuvered_relative_positions_m: Tuple[Tuple[float, float, float], ...]


@dataclass(frozen=True)
class SCAResult:
    """Result and explicit qualification of one SCA run."""

    status: str
    primary_object_id: str
    catalogue_object_count: int
    screening_start_s: float
    screening_end_s: float
    burn_epoch_s: float
    delta_v_m_s: float
    frame: str
    propagation_model: str
    covariance_available: bool
    collision_probability_available: bool
    encounters: Tuple[EncounterComparison, ...]
    limitations: Tuple[str, ...]
    sample_times_s: Tuple[float, ...]
    baseline_primary_positions_m: Tuple[Tuple[float, float, float], ...]
    maneuvered_primary_positions_m: Tuple[Tuple[float, float, float], ...]


def _immutable_vectors(values):
    """Convert numerical samples into immutable, JSON-friendly tuples."""
    return tuple(
        tuple(float(component) for component in row)
        for row in values
    )


def _finite_vector(values, length, name):
    vector = np.asarray(values, dtype=float)
    if vector.shape != (length,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain exactly {length} finite values.")
    return vector


def _validate_state(state):
    if not isinstance(state, CartesianObjectState):
        raise TypeError("All catalogue entries must be CartesianObjectState values.")

    if not isinstance(state.object_id, str) or not state.object_id.strip():
        raise ValueError("Every object must have a non-empty object_id.")

    if state.frame != SUPPORTED_FRAME:
        raise ValueError(
            f"Unsupported frame {state.frame!r}; expected {SUPPORTED_FRAME!r}."
        )

    if not np.isfinite(state.epoch_s):
        raise ValueError(f"Object {state.object_id}: epoch must be finite.")

    position = _finite_vector(state.position_m, 3, "position_m")
    velocity = _finite_vector(state.velocity_m_s, 3, "velocity_m_s")

    if np.linalg.norm(position) <= EARTH_EQUATORIAL_RADIUS_M:
        raise ValueError(
            f"Object {state.object_id}: position is at or below Earth's "
            "equatorial reference radius."
        )

    return position, velocity


def j2_acceleration(position_m):
    """Earth two-body plus J2 acceleration in the declared equatorial frame."""

    r_vec = _finite_vector(position_m, 3, "position_m")
    x, y, z = r_vec
    radius = float(np.linalg.norm(r_vec))

    if radius <= EARTH_EQUATORIAL_RADIUS_M:
        raise ValueError("Position is at or below Earth's reference radius.")

    central = -MU_EARTH_M3_S2 * r_vec / radius**3
    z_ratio_sq = (z / radius) ** 2
    factor = (
        1.5
        * EARTH_J2
        * MU_EARTH_M3_S2
        * EARTH_EQUATORIAL_RADIUS_M**2
        / radius**5
    )

    perturbation = factor * np.array(
        [
            x * (5.0 * z_ratio_sq - 1.0),
            y * (5.0 * z_ratio_sq - 1.0),
            z * (5.0 * z_ratio_sq - 3.0),
        ],
        dtype=float,
    )

    return central + perturbation


def _derivative(state_vector):
    position = state_vector[:3]
    velocity = state_vector[3:]
    return np.concatenate((velocity, j2_acceleration(position)))


def _rk4_step(state_vector, step_s):
    k1 = _derivative(state_vector)
    k2 = _derivative(state_vector + 0.5 * step_s * k1)
    k3 = _derivative(state_vector + 0.5 * step_s * k2)
    k4 = _derivative(state_vector + step_s * k3)

    return state_vector + (step_s / 6.0) * (
        k1 + 2.0 * k2 + 2.0 * k3 + k4
    )


def propagate_cartesian_state(
    position_m,
    velocity_m_s,
    elapsed_s,
    max_step_s=5.0,
):
    """Propagate a Cartesian state forward using RK4 and the J2 model."""

    position = _finite_vector(position_m, 3, "position_m")
    velocity = _finite_vector(velocity_m_s, 3, "velocity_m_s")

    if not np.isfinite(elapsed_s) or elapsed_s < 0.0:
        raise ValueError("elapsed_s must be finite and non-negative.")

    if not np.isfinite(max_step_s) or max_step_s <= 0.0:
        raise ValueError("max_step_s must be finite and positive.")

    if np.linalg.norm(position) <= EARTH_EQUATORIAL_RADIUS_M:
        raise ValueError("Initial position is at or below Earth's reference radius.")

    state = np.concatenate((position, velocity))
    remaining = float(elapsed_s)

    while remaining > 1e-12:
        step = min(float(max_step_s), remaining)
        state = _rk4_step(state, step)
        remaining -= step

        if not np.all(np.isfinite(state)):
            raise ValueError("Numerical propagation produced a non-finite state.")

        if np.linalg.norm(state[:3]) <= EARTH_EQUATORIAL_RADIUS_M:
            raise ValueError("Propagated trajectory intersects Earth's reference radius.")

    return state[:3].copy(), state[3:].copy()


def _make_sample_times(start_s, end_s, interval_s):
    count = int(np.floor((end_s - start_s) / interval_s))
    times = start_s + np.arange(count + 1, dtype=float) * interval_s

    if times.size == 0 or end_s - times[-1] > 1e-9:
        times = np.append(times, end_s)
    else:
        times[-1] = end_s

    return times


def _trajectory(state, sample_times, config, burn_epoch_s=None, delta_v_rtn=None):
    """Generate sampled states, optionally applying one RTN impulse."""

    position, velocity = _validate_state(state)
    current_epoch = float(state.epoch_s)
    samples = []

    burn_applied = False
    burn_state = None

    for sample_epoch in sample_times:
        if sample_epoch < current_epoch - 1e-9:
            raise ValueError("Screening times cannot precede the catalogue epoch.")

        if (
            burn_epoch_s is not None
            and not burn_applied
            and burn_epoch_s <= sample_epoch + 1e-9
        ):
            if burn_epoch_s < current_epoch - 1e-9:
                raise ValueError("Burn epoch precedes the current propagation epoch.")

            position, velocity = propagate_cartesian_state(
                position,
                velocity,
                burn_epoch_s - current_epoch,
                config.max_integration_step_s,
            )
            current_epoch = float(burn_epoch_s)

            radial = position / np.linalg.norm(position)
            angular_momentum = np.cross(position, velocity)
            angular_momentum_norm = np.linalg.norm(angular_momentum)

            if angular_momentum_norm <= 1e-12:
                raise ValueError("Cannot define RTN frame for a degenerate orbit.")

            normal = angular_momentum / angular_momentum_norm
            transverse = np.cross(normal, radial)

            delta_v = _finite_vector(delta_v_rtn, 3, "delta_v_rtn_m_s")
            inertial_delta_v = (
                delta_v[0] * radial
                + delta_v[1] * transverse
                + delta_v[2] * normal
            )
            velocity = velocity + inertial_delta_v
            burn_state = (position.copy(), velocity.copy())
            burn_applied = True

        position, velocity = propagate_cartesian_state(
            position,
            velocity,
            sample_epoch - current_epoch,
            config.max_integration_step_s,
        )
        current_epoch = float(sample_epoch)
        samples.append(np.concatenate((position, velocity)))

    if burn_epoch_s is not None and not burn_applied:
        raise ValueError("Burn epoch was not reached during trajectory propagation.")

    return np.asarray(samples, dtype=float), burn_state


def _minimum_segment_separation(relative_start, relative_end):
    """Closest point on a linearly interpolated relative-position segment."""

    displacement = relative_end - relative_start
    denominator = float(np.dot(displacement, displacement))

    if denominator <= 1e-24:
        fraction = 0.0
    else:
        fraction = float(
            np.clip(
                -np.dot(relative_start, displacement) / denominator,
                0.0,
                1.0,
            )
        )

    closest = relative_start + fraction * displacement
    return float(np.linalg.norm(closest)), fraction


def _minimum_separation(relative_positions, sample_times):
    best_distance = float("inf")
    best_epoch = float(sample_times[0])

    if len(sample_times) == 1:
        return float(np.linalg.norm(relative_positions[0])), best_epoch

    for index in range(len(sample_times) - 1):
        distance, fraction = _minimum_segment_separation(
            relative_positions[index],
            relative_positions[index + 1],
        )

        if distance < best_distance:
            best_distance = distance
            best_epoch = float(
                sample_times[index]
                + fraction * (sample_times[index + 1] - sample_times[index])
            )

    return best_distance, best_epoch


def _classify_encounter(baseline_m, maneuvered_m, radius_m, tolerance_m):
    baseline_inside = baseline_m <= radius_m
    maneuvered_inside = maneuvered_m <= radius_m

    if not baseline_inside and maneuvered_inside:
        return "NEW"
    if baseline_inside and not maneuvered_inside:
        return "RESOLVED"
    if baseline_inside and maneuvered_inside:
        if maneuvered_m < baseline_m - tolerance_m:
            return "WORSENED"
        if maneuvered_m > baseline_m + tolerance_m:
            return "IMPROVED"
        return "UNCHANGED"

    if maneuvered_m < baseline_m - tolerance_m:
        return "WORSENED"
    if maneuvered_m > baseline_m + tolerance_m:
        return "IMPROVED"

    return "UNCHANGED"


def assess_secondary_conjunctions(
    primary_state,
    surrounding_states,
    screening_start_s,
    screening_end_s,
    burn_epoch_s,
    delta_v_rtn_m_s,
    config=None,
):
    """
    Compare surrounding-object encounters for baseline and manoeuvred primary.

    All states must share one epoch and the declared ECI_EARTH_EQUATORIAL frame.
    Times are seconds relative to that shared epoch. The burn is an RTN impulse.
    """

    config = SCAConfig() if config is None else config
    _validate_config(config)

    primary_position, primary_velocity = _validate_state(primary_state)
    surrounding_states = tuple(surrounding_states)

    if not surrounding_states:
        delta_v = _finite_vector(delta_v_rtn_m_s, 3, "delta_v_rtn_m_s")
        start = float(screening_start_s)
        end = float(screening_end_s)
        burn = float(burn_epoch_s)

        if not np.all(np.isfinite([start, end, burn])):
            raise ValueError("Screening and burn epochs must be finite.")
        if start < primary_state.epoch_s or end <= start:
            raise ValueError("Require epoch <= screening_start < screening_end.")
        if burn < start or burn > end:
            raise ValueError("Burn epoch must fall inside the screening interval.")

        return SCAResult(
            status="INSUFFICIENT_DATA",
            primary_object_id=primary_state.object_id,
            catalogue_object_count=0,
            screening_start_s=start,
            screening_end_s=end,
            burn_epoch_s=burn,
            delta_v_m_s=float(np.linalg.norm(delta_v)),
            frame=SUPPORTED_FRAME,
            propagation_model="Not assessed: no surrounding catalogue supplied",
            covariance_available=False,
            collision_probability_available=False,
            encounters=(),
            limitations=(
                "No surrounding catalogue objects were supplied.",
                "The surrounding orbital environment cannot be assessed.",
                "No detected encounters must not be inferred from missing data.",
            ),
            sample_times_s=(),
            baseline_primary_positions_m=(),
            maneuvered_primary_positions_m=(),
        )

    object_ids = [primary_state.object_id]
    for state in surrounding_states:
        _validate_state(state)
        object_ids.append(state.object_id)

    if len(set(object_ids)) != len(object_ids):
        raise ValueError("Object IDs must be unique, including the primary object.")

    shared_epoch = float(primary_state.epoch_s)
    for state in surrounding_states:
        if not np.isclose(state.epoch_s, shared_epoch, rtol=0.0, atol=1e-6):
            raise ValueError("All object states must use the same catalogue epoch.")

    start = float(screening_start_s)
    end = float(screening_end_s)
    burn = float(burn_epoch_s)

    if not np.all(np.isfinite([start, end, burn])):
        raise ValueError("Screening and burn epochs must be finite.")

    if start < shared_epoch or end <= start:
        raise ValueError("Require epoch <= screening_start < screening_end.")

    if burn < start or burn > end:
        raise ValueError("Burn epoch must fall inside the screening interval.")

    delta_v = _finite_vector(delta_v_rtn_m_s, 3, "delta_v_rtn_m_s")

    sample_times = _make_sample_times(
        start,
        end,
        config.sample_interval_s,
    )

    if not np.any(np.isclose(sample_times, burn, rtol=0.0, atol=1e-9)):
        sample_times = np.sort(np.append(sample_times, burn))

    baseline_primary, _ = _trajectory(
        primary_state,
        sample_times,
        config,
    )
    maneuvered_primary, _ = _trajectory(
        primary_state,
        sample_times,
        config,
        burn_epoch_s=burn,
        delta_v_rtn=delta_v,
    )

    comparisons = []

    for surrounding_state in surrounding_states:
        surrounding_trajectory, _ = _trajectory(
            surrounding_state,
            sample_times,
            config,
        )

        baseline_relative = (
            baseline_primary[:, :3] - surrounding_trajectory[:, :3]
        )
        maneuvered_relative = (
            maneuvered_primary[:, :3] - surrounding_trajectory[:, :3]
        )

        baseline_minimum, baseline_tca = _minimum_separation(
            baseline_relative,
            sample_times,
        )
        maneuvered_minimum, maneuvered_tca = _minimum_separation(
            maneuvered_relative,
            sample_times,
        )

        comparisons.append(
            EncounterComparison(
                object_id=surrounding_state.object_id,
                baseline_minimum_separation_m=baseline_minimum,
                baseline_closest_approach_s=baseline_tca,
                maneuvered_minimum_separation_m=maneuvered_minimum,
                maneuvered_closest_approach_s=maneuvered_tca,
                classification=_classify_encounter(
                    baseline_minimum,
                    maneuvered_minimum,
                    config.screening_radius_m,
                    config.improvement_tolerance_m,
                ),
                baseline_screened=baseline_minimum <= config.screening_radius_m,
                maneuvered_screened=maneuvered_minimum <= config.screening_radius_m,
                surrounding_positions_m=_immutable_vectors(
                    surrounding_trajectory[:, :3]
                ),
                baseline_relative_positions_m=_immutable_vectors(
                    baseline_relative
                ),
                maneuvered_relative_positions_m=_immutable_vectors(
                    maneuvered_relative
                ),
            )
        )

    limitations = (
        "Catalogue contents and completeness are supplied by the user and are not independently verified.",
        "Input states must be epoch-aligned and expressed in the declared Earth-centred equatorial inertial frame.",
        "Propagation uses two-body gravity plus J2 with fixed-step RK4; other perturbations are omitted.",
        "Closest approach is estimated from sampled states with linear interpolation between samples.",
        "No covariance propagation, uncertainty bounds, or collision probability (Pc) is calculated.",
        "A lack of screened encounters does not prove that the surrounding orbital environment is safe.",
        "This prototype is not validated for operational collision-avoidance decisions.",
    )

    return SCAResult(
        status="ASSESSED",
        primary_object_id=primary_state.object_id,
        catalogue_object_count=len(surrounding_states),
        screening_start_s=start,
        screening_end_s=end,
        burn_epoch_s=burn,
        delta_v_m_s=float(np.linalg.norm(delta_v)),
        frame=SUPPORTED_FRAME,
        propagation_model="Two-body + J2; classical RK4",
        covariance_available=False,
        collision_probability_available=False,
        encounters=tuple(comparisons),
        limitations=limitations,
        sample_times_s=tuple(float(value) for value in sample_times),
        baseline_primary_positions_m=_immutable_vectors(
            baseline_primary[:, :3]
        ),
        maneuvered_primary_positions_m=_immutable_vectors(
            maneuvered_primary[:, :3]
        ),
    )

