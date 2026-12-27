import numpy as np
import pytest

from src.maneuver_advisor import (
    calculate_propellant_mass,
    cdm_rtn_quasi_inertial_to_hcw_state,
    hcw_state_transition_matrix,
    mean_motion_from_semi_major_axis,
    propagate_hcw_state,
    simulate_impulsive_maneuver,
)


N = 0.001027  # Representative circular LEO mean motion, rad/s.


def test_zero_time_transition_is_identity():
    transition = hcw_state_transition_matrix(N, 0.0)

    assert transition.shape == (6, 6)
    assert np.allclose(transition, np.eye(6), atol=1e-14)


def test_forward_then_backward_propagation_is_reversible():
    state = np.array([120.0, -450.0, 80.0, 0.3, -0.2, 0.1])

    forward = propagate_hcw_state(state, N, 900.0)
    recovered = propagate_hcw_state(forward, N, -900.0)

    assert np.allclose(recovered, state, rtol=1e-10, atol=1e-8)


def test_transition_matrix_forward_backward_product_is_identity():
    forward = hcw_state_transition_matrix(N, 1200.0)
    backward = hcw_state_transition_matrix(N, -1200.0)

    assert np.allclose(backward @ forward, np.eye(6), atol=1e-9)


def test_cdm_quasi_inertial_velocity_is_converted_to_rotating_velocity():
    cdm_state = np.array(
        [
            100.0,
            200.0,
            300.0,
            1.0,
            2.0,
            3.0,
        ]
    )

    converted = cdm_rtn_quasi_inertial_to_hcw_state(
        cdm_state,
        0.001,
    )

    expected = np.array(
        [
            100.0,
            200.0,
            300.0,
            1.2,
            1.9,
            3.0,
        ]
    )

    assert np.allclose(converted, expected)
    assert np.allclose(cdm_state[3:], [1.0, 2.0, 3.0])


def test_zero_state_and_zero_impulse_remain_zero():
    result = simulate_impulsive_maneuver(
        np.zeros(6),
        N,
        600.0,
        np.zeros(3),
    )

    assert np.allclose(result.burn_epoch_state_before, np.zeros(6))
    assert np.allclose(result.burn_epoch_state_after, np.zeros(6))
    assert np.allclose(result.maneuvered_tca_state, np.zeros(6))
    assert result.delta_v_m_s == pytest.approx(0.0)
    assert result.baseline_separation_at_reference_tca_m == pytest.approx(0.0)
    assert result.maneuvered_separation_at_reference_tca_m == pytest.approx(0.0)


def test_zero_impulse_preserves_nonzero_reference_tca_state():
    state = np.array([100.0, 250.0, -30.0, 0.1, -0.2, 0.05])

    result = simulate_impulsive_maneuver(
        state,
        N,
        800.0,
        np.zeros(3),
    )

    assert np.allclose(result.maneuvered_tca_state, state, atol=1e-8)
    assert result.maneuvered_separation_at_reference_tca_m == pytest.approx(
        result.baseline_separation_at_reference_tca_m
    )


def test_transverse_impulse_changes_reference_tca_separation():
    result = simulate_impulsive_maneuver(
        np.zeros(6),
        N,
        600.0,
        np.array([0.0, 0.01, 0.0]),
    )

    assert result.delta_v_m_s == pytest.approx(0.01)
    assert result.maneuvered_separation_at_reference_tca_m > 0.0
    assert result.maneuvered_tca_state[1] > 0.0


def test_radial_and_normal_impulses_are_applied_to_correct_components():
    result = simulate_impulsive_maneuver(
        np.zeros(6),
        N,
        300.0,
        np.array([0.02, 0.0, -0.03]),
    )

    assert np.allclose(
        result.burn_epoch_state_after[3:],
        [0.02, 0.0, -0.03],
    )
    assert result.delta_v_m_s == pytest.approx(np.sqrt(0.02**2 + 0.03**2))


def test_mean_motion_from_semi_major_axis():
    result = mean_motion_from_semi_major_axis(7_000_000.0)

    expected = np.sqrt(3.986004418e14 / 7_000_000.0**3)

    assert result == pytest.approx(expected)


def test_ideal_propellant_mass_uses_rocket_equation():
    delta_v = 10.0
    initial_mass = 500.0
    specific_impulse = 220.0
    gravity = 9.80665

    expected = initial_mass * (
        1.0 - np.exp(-delta_v / (specific_impulse * gravity))
    )

    result = calculate_propellant_mass(
        delta_v,
        initial_mass,
        specific_impulse,
        gravity,
    )

    assert result == pytest.approx(expected)


def test_zero_delta_v_requires_zero_propellant():
    assert calculate_propellant_mass(0.0, 500.0, 220.0) == pytest.approx(0.0)


@pytest.mark.parametrize(
    "state",
    [
        [1.0, 2.0, 3.0],
        [1.0, 2.0, 3.0, 4.0, 5.0, np.nan],
        [1.0, 2.0, 3.0, 4.0, 5.0, np.inf],
    ],
)
def test_invalid_state_vectors_are_rejected(state):
    with pytest.raises(ValueError):
        propagate_hcw_state(state, N, 10.0)


@pytest.mark.parametrize("mean_motion", [0.0, -1.0, np.nan, np.inf])
def test_invalid_mean_motion_is_rejected(mean_motion):
    with pytest.raises(ValueError):
        hcw_state_transition_matrix(mean_motion, 10.0)


@pytest.mark.parametrize("elapsed", [np.nan, np.inf, -np.inf])
def test_non_finite_elapsed_time_is_rejected(elapsed):
    with pytest.raises(ValueError):
        hcw_state_transition_matrix(N, elapsed)


@pytest.mark.parametrize("burn_time", [0.0, -1.0, np.nan, np.inf])
def test_invalid_burn_time_is_rejected(burn_time):
    with pytest.raises(ValueError):
        simulate_impulsive_maneuver(
            np.zeros(6),
            N,
            burn_time,
            np.zeros(3),
        )


@pytest.mark.parametrize(
    "delta_v",
    [
        [0.0, 1.0],
        [0.0, 1.0, np.nan],
        [0.0, 1.0, np.inf],
    ],
)
def test_invalid_delta_v_vectors_are_rejected(delta_v):
    with pytest.raises(ValueError):
        simulate_impulsive_maneuver(
            np.zeros(6),
            N,
            600.0,
            delta_v,
        )


@pytest.mark.parametrize(
    "inputs",
    [
        (-1.0, 500.0, 220.0),
        (10.0, 0.0, 220.0),
        (10.0, 500.0, 0.0),
        (10.0, 500.0, -220.0),
        (np.nan, 500.0, 220.0),
    ],
)
def test_invalid_propellant_inputs_are_rejected(inputs):
    with pytest.raises(ValueError):
        calculate_propellant_mass(*inputs)


def test_maneuver_simulation_does_not_mutate_input_state():
    state = np.array([100.0, 200.0, 300.0, 0.1, 0.2, 0.3])
    original = state.copy()

    simulate_impulsive_maneuver(
        state,
        N,
        600.0,
        np.array([0.01, 0.02, 0.03]),
    )

    assert np.array_equal(state, original)


def _screening_test_event():
    return {
        "time_to_tca": 3.0,
        "t_j2k_sma": 7080.0,
        "c_j2k_sma": 7081.0,
        "t_j2k_ecc": 0.001,
        "c_j2k_ecc": 0.002,
        "t_j2k_inc": 97.5,
        "c_j2k_inc": 97.6,
        "relative_position_r": 100.0,
        "relative_position_t": 200.0,
        "relative_position_n": 300.0,
        "relative_velocity_r": 1.0,
        "relative_velocity_t": 2.0,
        "relative_velocity_n": 3.0,
    }


def test_hcw_event_screening_pass_is_not_maneuver_eligibility():
    from src.maneuver_advisor import screen_esa_event_for_hcw

    result = screen_esa_event_for_hcw(_screening_test_event())

    assert result.passed_preliminary_screen is True
    assert result.status == "preliminary_screen_passed_not_validated"
    assert result.maneuver_eligible is False
    assert result.rejection_reasons == ()
    assert result.diagnostics["relative_position_norm_km"] == pytest.approx(
        np.sqrt(0.1**2 + 0.2**2 + 0.3**2)
    )
    assert result.diagnostics["relative_speed_m_s"] == pytest.approx(
        np.sqrt(14.0)
    )
    assert "relative_plane_geometry_and_raan_alignment_not_established" in (
        result.limitations
    )


def test_hcw_event_screening_records_each_failed_heuristic():
    from src.maneuver_advisor import screen_esa_event_for_hcw

    event = _screening_test_event()
    event.update(
        {
            "time_to_tca": 1.0,
            "c_j2k_sma": 7100.0,
            "c_j2k_ecc": 0.03,
            "relative_position_t": 20_000.0,
            "relative_velocity_t": 800.0,
        }
    )

    result = screen_esa_event_for_hcw(event)

    assert result.passed_preliminary_screen is False
    assert result.maneuver_eligible is False
    assert "time_to_tca_below_screening_minimum" in result.rejection_reasons
    assert "eccentricity_above_screening_limit" in result.rejection_reasons
    assert (
        "semi_major_axis_difference_above_screening_limit"
        in result.rejection_reasons
    )
    assert "relative_position_above_screening_limit" in result.rejection_reasons
    assert "relative_speed_above_screening_limit" in result.rejection_reasons


def test_hcw_event_screening_rejects_missing_and_non_finite_inputs():
    from src.maneuver_advisor import screen_esa_event_for_hcw

    event = _screening_test_event()
    del event["relative_velocity_n"]
    event["t_j2k_ecc"] = np.nan

    result = screen_esa_event_for_hcw(event)

    assert result.passed_preliminary_screen is False
    assert "missing_or_invalid_relative_velocity_n" in (
        result.rejection_reasons
    )
    assert "missing_or_invalid_t_j2k_ecc" in result.rejection_reasons


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_eccentricity": 0.0},
        {"max_relative_speed_m_s": -1.0},
        {"max_relative_position_km": np.nan},
        {"minimum_time_to_tca_days": np.inf},
    ],
)
def test_hcw_event_screening_rejects_invalid_thresholds(kwargs):
    from src.maneuver_advisor import screen_esa_event_for_hcw

    with pytest.raises(ValueError):
        screen_esa_event_for_hcw(_screening_test_event(), **kwargs)


def test_hcw_event_screening_does_not_mutate_input():
    from src.maneuver_advisor import screen_esa_event_for_hcw

    event = _screening_test_event()
    original = event.copy()

    screen_esa_event_for_hcw(event)

    assert event == original


def test_hcw_covariance_assessment_is_independent_of_kinematic_screen():
    from src.maneuver_advisor import screen_esa_event_for_hcw

    # The helper has valid kinematic inputs but intentionally omits
    # the six sigma values and correlations needed for covariance.
    result = screen_esa_event_for_hcw(_screening_test_event())

    assert result.passed_preliminary_screen is True
    assert result.covariance_assessment_passed is False
    assert "target_covariance_missing_or_invalid_sigma" in (
        result.covariance_reasons
    )
    assert "chaser_covariance_missing_or_invalid_sigma" in (
        result.covariance_reasons
    )
    assert result.maneuver_eligible is False
    assert result.covariance_diagnostics["relative"]["status"] == (
        "rejected_input_quality"
    )


def test_esa_candidate_covariance_assessment_matches_audited_events():
    from pathlib import Path
    import pandas as pd

    from src.maneuver_advisor import screen_esa_event_for_hcw

    dataset = Path("data/public/esa/test_data.csv.gz")
    if not dataset.exists():
        pytest.skip("ESA public test dataset is not available.")

    df = pd.read_csv(dataset, compression="gzip")
    df["time_to_tca"] = pd.to_numeric(
        df["time_to_tca"], errors="coerce"
    )

    eligible = df.loc[df["time_to_tca"] >= 2.0]
    snapshots = (
        eligible.sort_values(
            ["event_id", "time_to_tca"],
            ascending=[True, True],
            kind="mergesort",
        )
        .drop_duplicates("event_id", keep="first")
    )

    event_192 = snapshots.loc[snapshots["event_id"] == 192].iloc[0]
    event_1690 = snapshots.loc[snapshots["event_id"] == 1690].iloc[0]

    result_192 = screen_esa_event_for_hcw(event_192)
    result_1690 = screen_esa_event_for_hcw(event_1690)

    assert result_192.passed_preliminary_screen is True
    assert result_192.covariance_assessment_passed is True
    assert result_192.covariance_diagnostics["target"]["status"] == "valid"
    assert result_192.covariance_diagnostics["chaser"]["status"] == "valid"
    assert result_192.covariance_diagnostics["relative"]["status"] == "valid"

    assert result_1690.passed_preliminary_screen is True
    assert result_1690.covariance_assessment_passed is False
    assert result_1690.covariance_diagnostics["target"]["status"] == (
        "missing_or_invalid_sigma"
    )
    assert result_1690.covariance_diagnostics["chaser"]["status"] == (
        "missing_or_invalid_sigma"
    )
    assert result_1690.covariance_diagnostics["relative"]["status"] == (
        "rejected_input_quality"
    )

    assert result_192.maneuver_eligible is False
    assert result_1690.maneuver_eligible is False
