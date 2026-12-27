"""
ORBIT PULSE - Restricted HCW Maneuver Physics

Implements linear Hill-Clohessy-Wiltshire relative motion for a
near-circular reference orbit.

Units:
    Position: metres
    Velocity: metres / second
    Time: seconds
    Mean motion: radians / second
    Delta-v: metres / second
    Mass: kilograms
    Specific impulse: seconds

Important modelling boundaries:
- HCW assumes a circular reference orbit and linear relative motion.
- It is not a general-purpose propagator for arbitrary eccentric or
  widely separated objects.
- CDM relative velocity components are expressed in the
  Object1-centred quasi-inertial RTN frame. They must be converted
  to rotating-frame velocity before use with HCW.
- An impulsive delta-v is applied to Object2 relative to Object1.
- The reported post-maneuver separation is evaluated at the original
  reference TCA epoch. It is NOT a re-optimized time of closest approach.
- This module does not calculate collision probability or propagate
  covariance.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np


EARTH_MU_M3_S2 = 3.986004418e14
STANDARD_GRAVITY_M_S2 = 9.80665


@dataclass(frozen=True)
class ManeuverSimulation:
    """Result of a single impulsive HCW maneuver simulation."""

    baseline_tca_state: np.ndarray
    maneuvered_tca_state: np.ndarray
    burn_epoch_state_before: np.ndarray
    burn_epoch_state_after: np.ndarray
    delta_v_m_s: float
    burn_time_before_tca_s: float
    baseline_separation_at_reference_tca_m: float
    maneuvered_separation_at_reference_tca_m: float


def _finite_vector(values, size, name):
    """Return a finite float64 vector of the required size."""
    try:
        result = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric vector.") from exc

    if result.shape != (size,):
        raise ValueError(
            f"{name} must contain exactly {size} components."
        )

    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains non-finite values.")

    return result.copy()


def _validate_mean_motion(mean_motion_rad_s):
    """Validate a positive finite reference mean motion."""
    try:
        value = float(mean_motion_rad_s)
    except (TypeError, ValueError) as exc:
        raise ValueError("Mean motion must be numeric.") from exc

    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("Mean motion must be finite and positive.")

    return value


def mean_motion_from_semi_major_axis(
    semi_major_axis_m,
    gravitational_parameter_m3_s2=EARTH_MU_M3_S2,
):
    """
    Calculate circular-orbit mean motion from semi-major axis.

    n = sqrt(mu / a^3)

    This calculation does not establish that an actual orbit is
    circular or that HCW is suitable for a particular conjunction.
    """
    try:
        semi_major_axis = float(semi_major_axis_m)
        mu = float(gravitational_parameter_m3_s2)
    except (TypeError, ValueError) as exc:
        raise ValueError("Orbital parameters must be numeric.") from exc

    if not np.isfinite(semi_major_axis) or semi_major_axis <= 0.0:
        raise ValueError("Semi-major axis must be finite and positive.")

    if not np.isfinite(mu) or mu <= 0.0:
        raise ValueError(
            "Gravitational parameter must be finite and positive."
        )

    return float(np.sqrt(mu / semi_major_axis**3))


def cdm_rtn_quasi_inertial_to_hcw_state(
    cdm_relative_state,
    mean_motion_rad_s,
):
    """
    Convert a CDM relative state into the rotating HCW state convention.

    Input order:
        [R, T, N, V_R, V_T, V_N]

    CDM velocity components are the relative inertial velocity
    expressed in the quasi-inertial RTN axes at TCA.

    HCW requires the derivative of position in the rotating RTN frame.

    For circular reference angular velocity [0, 0, n]:

        v_rotating = v_quasi_inertial - omega x r

    Therefore:

        x_dot = V_R + n * T
        y_dot = V_T - n * R
        z_dot = V_N

    This conversion assumes the circular-reference angular rate n.
    """
    state = _finite_vector(
        cdm_relative_state,
        6,
        "CDM relative state",
    )
    n = _validate_mean_motion(mean_motion_rad_s)

    radial_position, transverse_position, _ = state[:3]
    radial_velocity, transverse_velocity, normal_velocity = state[3:]

    rotating_velocity = np.array(
        [
            radial_velocity + n * transverse_position,
            transverse_velocity - n * radial_position,
            normal_velocity,
        ],
        dtype=np.float64,
    )

    return np.concatenate((state[:3], rotating_velocity))


def hcw_state_transition_matrix(
    mean_motion_rad_s,
    elapsed_time_s,
):
    """
    Return the 6x6 HCW state transition matrix.

    State order:
        [x, y, z, x_dot, y_dot, z_dot]

    Positive elapsed time propagates forward.
    Negative elapsed time propagates backward.
    """
    n = _validate_mean_motion(mean_motion_rad_s)

    try:
        elapsed = float(elapsed_time_s)
    except (TypeError, ValueError) as exc:
        raise ValueError("Elapsed time must be numeric.") from exc

    if not np.isfinite(elapsed):
        raise ValueError("Elapsed time must be finite.")

    nt = n * elapsed
    cosine = np.cos(nt)
    sine = np.sin(nt)

    return np.array(
        [
            [
                4.0 - 3.0 * cosine,
                0.0,
                0.0,
                sine / n,
                2.0 * (1.0 - cosine) / n,
                0.0,
            ],
            [
                6.0 * (sine - nt),
                1.0,
                0.0,
                -2.0 * (1.0 - cosine) / n,
                (4.0 * sine - 3.0 * nt) / n,
                0.0,
            ],
            [
                0.0,
                0.0,
                cosine,
                0.0,
                0.0,
                sine / n,
            ],
            [
                3.0 * n * sine,
                0.0,
                0.0,
                cosine,
                2.0 * sine,
                0.0,
            ],
            [
                -6.0 * n * (1.0 - cosine),
                0.0,
                0.0,
                -2.0 * sine,
                4.0 * cosine - 3.0,
                0.0,
            ],
            [
                0.0,
                0.0,
                -n * sine,
                0.0,
                0.0,
                cosine,
            ],
        ],
        dtype=np.float64,
    )


def propagate_hcw_state(
    state,
    mean_motion_rad_s,
    elapsed_time_s,
):
    """Propagate a six-component rotating-frame HCW state."""
    initial_state = _finite_vector(state, 6, "HCW state")

    transition = hcw_state_transition_matrix(
        mean_motion_rad_s,
        elapsed_time_s,
    )

    propagated = transition @ initial_state

    if not np.isfinite(propagated).all():
        raise ValueError("HCW propagation produced a non-finite state.")

    return propagated


def simulate_impulsive_maneuver(
    tca_hcw_state,
    mean_motion_rad_s,
    burn_time_before_tca_s,
    delta_v_rtn_m_s,
):
    """
    Simulate one impulsive maneuver before the reference TCA.

    Procedure:
    1. Start from the relative HCW state at the reference TCA.
    2. Propagate backward to the hypothetical burn epoch.
    3. Apply the chaser's RTN delta-v to relative velocity.
    4. Propagate forward to the original reference TCA.
    5. Compare separation at that same reference epoch.

    The burn is instantaneous. No finite-duration thrust, attitude
    dynamics, execution error, or target maneuver is represented.
    """
    tca_state = _finite_vector(tca_hcw_state, 6, "TCA HCW state")
    delta_v = _finite_vector(delta_v_rtn_m_s, 3, "RTN delta-v")
    n = _validate_mean_motion(mean_motion_rad_s)

    try:
        burn_time = float(burn_time_before_tca_s)
    except (TypeError, ValueError) as exc:
        raise ValueError("Burn time must be numeric.") from exc

    if not np.isfinite(burn_time) or burn_time <= 0.0:
        raise ValueError(
            "Burn time before TCA must be finite and greater than zero."
        )

    # Reconstruct the nominal state at the burn epoch.
    burn_before = propagate_hcw_state(
        tca_state,
        n,
        -burn_time,
    )

    # Apply the impulse to the relative velocity of Object2.
    burn_after = burn_before.copy()
    burn_after[3:] += delta_v

    # Propagate the maneuvered state to the original reference TCA.
    maneuvered_tca = propagate_hcw_state(
        burn_after,
        n,
        burn_time,
    )

    baseline_separation = float(np.linalg.norm(tca_state[:3]))
    maneuvered_separation = float(
        np.linalg.norm(maneuvered_tca[:3])
    )

    return ManeuverSimulation(
        baseline_tca_state=tca_state.copy(),
        maneuvered_tca_state=maneuvered_tca,
        burn_epoch_state_before=burn_before,
        burn_epoch_state_after=burn_after,
        delta_v_m_s=float(np.linalg.norm(delta_v)),
        burn_time_before_tca_s=burn_time,
        baseline_separation_at_reference_tca_m=baseline_separation,
        maneuvered_separation_at_reference_tca_m=maneuvered_separation,
    )


def calculate_propellant_mass(
    delta_v_m_s,
    initial_mass_kg,
    specific_impulse_s,
    standard_gravity_m_s2=STANDARD_GRAVITY_M_S2,
):
    """
    Calculate ideal single-impulse propellant mass using Tsiolkovsky.

    m_propellant = m0 * (1 - exp(-delta_v / (Isp * g0)))

    This is an ideal rocket-equation estimate. It excludes tankage,
    residuals, thrust losses, finite-burn effects, and system margins.
    """
    try:
        delta_v = float(delta_v_m_s)
        initial_mass = float(initial_mass_kg)
        specific_impulse = float(specific_impulse_s)
        gravity = float(standard_gravity_m_s2)
    except (TypeError, ValueError) as exc:
        raise ValueError("Propellant inputs must be numeric.") from exc

    values = (
        delta_v,
        initial_mass,
        specific_impulse,
        gravity,
    )

    if not np.isfinite(values).all():
        raise ValueError("Propellant inputs must all be finite.")

    if delta_v < 0.0:
        raise ValueError("Delta-v magnitude cannot be negative.")

    if initial_mass <= 0.0:
        raise ValueError("Initial mass must be positive.")

    if specific_impulse <= 0.0:
        raise ValueError("Specific impulse must be positive.")

    if gravity <= 0.0:
        raise ValueError("Standard gravity must be positive.")

    exponent = -delta_v / (specific_impulse * gravity)
    propellant_mass = initial_mass * (-np.expm1(exponent))

    if not np.isfinite(propellant_mass):
        raise ValueError("Propellant calculation was non-finite.")

    return float(propellant_mass)


@dataclass(frozen=True)
class HCWEventScreening:
    """Audit result for preliminary HCW suitability screening.

    Kinematic screening and covariance assessment are independent gates.
    Passing either or both does not validate a historical maneuver case.
    """

    status: str
    passed_preliminary_screen: bool
    maneuver_eligible: bool
    rejection_reasons: tuple
    limitations: tuple
    diagnostics: dict
    covariance_assessment_passed: bool
    covariance_reasons: tuple
    covariance_diagnostics: dict


def screen_esa_event_for_hcw(
    row,
    max_eccentricity=0.01,
    max_semi_major_axis_difference_km=10.0,
    max_relative_position_km=10.0,
    max_relative_speed_m_s=500.0,
    minimum_time_to_tca_days=2.0,
):
    """Apply conservative, configurable preliminary screening to an ESA CDM.

    Expected ESA field units:
        Semi-major axis: km
        Eccentricity: dimensionless
        Inclination: degrees (diagnostic only)
        Relative position: metres
        Relative velocity: metres / second
        Time to TCA: days

    The thresholds are screening heuristics, not validated HCW error bounds.
    A passing event is never marked maneuver-eligible. Historical maneuver
    use additionally requires adequate relative-plane geometry, orbit
    history, model validation, and uncertainty treatment.

    The input may be a mapping or a pandas Series.
    """

    thresholds = {
        "max_eccentricity": max_eccentricity,
        "max_semi_major_axis_difference_km":
            max_semi_major_axis_difference_km,
        "max_relative_position_km": max_relative_position_km,
        "max_relative_speed_m_s": max_relative_speed_m_s,
        "minimum_time_to_tca_days": minimum_time_to_tca_days,
    }

    normalized_thresholds = {}
    for name, value in thresholds.items():
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be numeric.") from exc

        if not np.isfinite(numeric) or numeric <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")

        normalized_thresholds[name] = numeric

    def read_number(field):
        try:
            value = row.get(field)
        except AttributeError as exc:
            raise ValueError(
                "row must provide mapping-style field access."
            ) from exc

        if value is None:
            return None

        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None

        if not np.isfinite(numeric):
            return None

        return numeric

    reasons = []
    diagnostics = {}

    required_fields = (
        "time_to_tca",
        "t_j2k_sma",
        "c_j2k_sma",
        "t_j2k_ecc",
        "c_j2k_ecc",
        "relative_position_r",
        "relative_position_t",
        "relative_position_n",
        "relative_velocity_r",
        "relative_velocity_t",
        "relative_velocity_n",
    )

    values = {}
    for field in required_fields:
        value = read_number(field)
        values[field] = value
        if value is None:
            reasons.append(f"missing_or_invalid_{field}")

    # Optional inclination values are diagnostic only. Inclination
    # difference alone cannot establish relative-plane alignment.
    target_inclination = read_number("t_j2k_inc")
    chaser_inclination = read_number("c_j2k_inc")

    if (
        target_inclination is not None
        and chaser_inclination is not None
    ):
        diagnostics["inclination_difference_deg"] = abs(
            target_inclination - chaser_inclination
        )
    else:
        diagnostics["inclination_difference_deg"] = None

    time_to_tca = values["time_to_tca"]
    if time_to_tca is not None:
        diagnostics["time_to_tca_days"] = time_to_tca
        if time_to_tca < normalized_thresholds[
            "minimum_time_to_tca_days"
        ]:
            reasons.append("time_to_tca_below_screening_minimum")

    for field in ("t_j2k_sma", "c_j2k_sma"):
        value = values[field]
        if value is not None and value <= 0.0:
            reasons.append(f"non_positive_{field}")

    for field in ("t_j2k_ecc", "c_j2k_ecc"):
        value = values[field]
        if value is not None and not 0.0 <= value < 1.0:
            reasons.append(f"physically_invalid_{field}")

    target_ecc = values["t_j2k_ecc"]
    chaser_ecc = values["c_j2k_ecc"]

    if (
        target_ecc is not None
        and chaser_ecc is not None
        and 0.0 <= target_ecc < 1.0
        and 0.0 <= chaser_ecc < 1.0
    ):
        diagnostics["target_eccentricity"] = target_ecc
        diagnostics["chaser_eccentricity"] = chaser_ecc
        diagnostics["maximum_eccentricity"] = max(
            target_ecc, chaser_ecc
        )

        if max(target_ecc, chaser_ecc) > normalized_thresholds[
            "max_eccentricity"
        ]:
            reasons.append("eccentricity_above_screening_limit")

    target_sma = values["t_j2k_sma"]
    chaser_sma = values["c_j2k_sma"]

    if (
        target_sma is not None
        and chaser_sma is not None
        and target_sma > 0.0
        and chaser_sma > 0.0
    ):
        sma_difference = abs(target_sma - chaser_sma)
        diagnostics["semi_major_axis_difference_km"] = sma_difference

        if sma_difference > normalized_thresholds[
            "max_semi_major_axis_difference_km"
        ]:
            reasons.append(
                "semi_major_axis_difference_above_screening_limit"
            )

    position_fields = (
        "relative_position_r",
        "relative_position_t",
        "relative_position_n",
    )
    velocity_fields = (
        "relative_velocity_r",
        "relative_velocity_t",
        "relative_velocity_n",
    )

    position = [values[field] for field in position_fields]
    velocity = [values[field] for field in velocity_fields]

    if all(value is not None for value in position):
        position_norm_m = float(np.linalg.norm(position))
        position_norm_km = position_norm_m / 1000.0
        diagnostics["relative_position_norm_m"] = position_norm_m
        diagnostics["relative_position_norm_km"] = position_norm_km

        if position_norm_km > normalized_thresholds[
            "max_relative_position_km"
        ]:
            reasons.append(
                "relative_position_above_screening_limit"
            )

    if all(value is not None for value in velocity):
        speed = float(np.linalg.norm(velocity))
        diagnostics["relative_speed_m_s"] = speed

        if speed > normalized_thresholds[
            "max_relative_speed_m_s"
        ]:
            reasons.append("relative_speed_above_screening_limit")

    # Covariance is assessed independently of the kinematic screening.
    # The combination assumes target/chaser independence because the CDM
    # fields do not provide cross-object covariance.
    from src.orbital_covariance import (
        reconstruct_object_covariance,
        combine_independent_covariances,
    )

    target_covariance = reconstruct_object_covariance(row, "t")
    chaser_covariance = reconstruct_object_covariance(row, "c")
    relative_covariance = combine_independent_covariances(
        target_covariance,
        chaser_covariance,
    )

    accepted_covariance_statuses = {"valid", "corrected_near_psd"}
    covariance_reasons = []

    if target_covariance.status not in accepted_covariance_statuses:
        covariance_reasons.append(
            f"target_covariance_{target_covariance.status}"
        )

    if chaser_covariance.status not in accepted_covariance_statuses:
        covariance_reasons.append(
            f"chaser_covariance_{chaser_covariance.status}"
        )

    if relative_covariance.status not in accepted_covariance_statuses:
        covariance_reasons.append(
            f"relative_covariance_{relative_covariance.status}"
        )

    covariance_assessment_passed = (
        target_covariance.status in accepted_covariance_statuses
        and chaser_covariance.status in accepted_covariance_statuses
        and relative_covariance.status in accepted_covariance_statuses
    )

    def covariance_summary(result):
        return {
            "status": result.status,
            "message": result.message,
            "minimum_correlation_eigenvalue":
                result.minimum_correlation_eigenvalue,
            "minimum_covariance_eigenvalue":
                result.minimum_covariance_eigenvalue,
            "relative_correlation_violation":
                result.relative_correlation_violation,
            "relative_covariance_violation":
                result.relative_covariance_violation,
            "correction_applied": result.correction_applied,
            "correction_norm": result.correction_norm,
            "covariance_diagonal": (
                np.diag(result.covariance).tolist()
                if result.covariance is not None
                else None
            ),
        }

    covariance_diagnostics = {
        "target": covariance_summary(target_covariance),
        "chaser": covariance_summary(chaser_covariance),
        "relative": covariance_summary(relative_covariance),
        "combination_assumption": (
            "Target and chaser errors are treated as independent; "
            "cross-object covariance is unavailable."
        ),
        "covariance_propagated_to_burn_or_tca": False,
        "collision_probability_calculated": False,
    }

    limitations = (
        "preliminary_thresholds_are_heuristics_not_validated_error_bounds",
        "relative_plane_geometry_and_raan_alignment_not_established",
        "no_historical_orbit_time_history_for_independent_propagation_validation",
        "no_covariance_propagation_or_collision_probability_change",
        "no_reoptimized_time_of_closest_approach",
        "no_finite_burn_or_execution_error_model",
        "relative_covariance_uses_target_chaser_independence_assumption",
        "covariance_assessment_does_not_authorize_historical_maneuver_simulation",
    )

    passed = len(reasons) == 0

    return HCWEventScreening(
        status=(
            "preliminary_screen_passed_not_validated"
            if passed
            else "rejected_preliminary_screen"
        ),
        passed_preliminary_screen=passed,
        maneuver_eligible=False,
        rejection_reasons=tuple(reasons),
        limitations=limitations,
        diagnostics=diagnostics,
        covariance_assessment_passed=covariance_assessment_passed,
        covariance_reasons=tuple(covariance_reasons),
        covariance_diagnostics=covariance_diagnostics,
    )
