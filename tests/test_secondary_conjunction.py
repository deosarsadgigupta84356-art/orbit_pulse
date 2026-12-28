import numpy as np
import pytest

from src.secondary_conjunction import (
    CartesianObjectState,
    SCAConfig,
    SUPPORTED_FRAME,
    _classify_encounter,
    assess_secondary_conjunctions,
    j2_acceleration,
    propagate_cartesian_state,
)


R = 7_000_000.0
V = float(np.sqrt(3.986004418e14 / R))


def make_state(
    object_id="PRIMARY",
    position=(R, 0.0, 0.0),
    velocity=(0.0, V, 0.0),
    epoch=0.0,
    frame=SUPPORTED_FRAME,
):
    return CartesianObjectState(
        object_id=object_id,
        epoch_s=epoch,
        position_m=position,
        velocity_m_s=velocity,
        frame=frame,
    )


def test_j2_acceleration_is_finite_and_inward_at_equator():
    acceleration = j2_acceleration([R, 0.0, 0.0])

    assert acceleration.shape == (3,)
    assert np.all(np.isfinite(acceleration))
    assert acceleration[0] < 0.0
    assert acceleration[1] == pytest.approx(0.0)
    assert acceleration[2] == pytest.approx(0.0)


def test_zero_elapsed_propagation_preserves_state():
    position = np.array([R, 0.0, 0.0])
    velocity = np.array([0.0, V, 0.0])

    result_position, result_velocity = propagate_cartesian_state(
        position,
        velocity,
        0.0,
    )

    assert np.array_equal(result_position, position)
    assert np.array_equal(result_velocity, velocity)


def test_propagation_returns_finite_cartesian_state():
    position, velocity = propagate_cartesian_state(
        [R, 0.0, 0.0],
        [0.0, V, 0.0],
        600.0,
        max_step_s=2.0,
    )

    assert position.shape == (3,)
    assert velocity.shape == (3,)
    assert np.all(np.isfinite(position))
    assert np.all(np.isfinite(velocity))
    assert np.linalg.norm(position) > 6_378_137.0


def test_propagation_is_consistent_under_step_refinement():
    coarse_position, coarse_velocity = propagate_cartesian_state(
        [R, 0.0, 0.0],
        [0.0, V, 0.0],
        300.0,
        max_step_s=2.0,
    )
    fine_position, fine_velocity = propagate_cartesian_state(
        [R, 0.0, 0.0],
        [0.0, V, 0.0],
        300.0,
        max_step_s=1.0,
    )

    assert np.linalg.norm(coarse_position - fine_position) < 0.01
    assert np.linalg.norm(coarse_velocity - fine_velocity) < 1e-5


@pytest.mark.parametrize(
    "position, velocity, elapsed, step",
    [
        ([1.0, 2.0], [0.0, 0.0, 0.0], 10.0, 1.0),
        ([R, 0.0, 0.0], [0.0, np.nan, 0.0], 10.0, 1.0),
        ([R, 0.0, 0.0], [0.0, V, 0.0], -1.0, 1.0),
        ([R, 0.0, 0.0], [0.0, V, 0.0], 10.0, 0.0),
        ([R, 0.0, 0.0], [0.0, V, 0.0], np.inf, 1.0),
    ],
)
def test_invalid_propagation_inputs_are_rejected(
    position, velocity, elapsed, step
):
    with pytest.raises(ValueError):
        propagate_cartesian_state(position, velocity, elapsed, step)


def test_position_at_earth_reference_radius_is_rejected():
    with pytest.raises(ValueError):
        j2_acceleration([6_378_137.0, 0.0, 0.0])


@pytest.mark.parametrize(
    "baseline, maneuvered, expected",
    [
        (500.0, 1_200.0, "RESOLVED"),
        (1_200.0, 500.0, "NEW"),
        (500.0, 400.0, "WORSENED"),
        (400.0, 500.0, "IMPROVED"),
        (1_200.0, 1_100.0, "WORSENED"),
        (1_100.0, 1_200.0, "IMPROVED"),
        (500.0, 500.5, "UNCHANGED"),
    ],
)
def test_encounter_classification(baseline, maneuvered, expected):
    assert _classify_encounter(
        baseline,
        maneuvered,
        radius_m=1_000.0,
        tolerance_m=1.0,
    ) == expected


def test_empty_catalogue_returns_insufficient_data():
    result = assess_secondary_conjunctions(
        primary_state=make_state(),
        surrounding_states=[],
        screening_start_s=0.0,
        screening_end_s=60.0,
        burn_epoch_s=10.0,
        delta_v_rtn_m_s=[0.0, 0.001, 0.0],
    )

    assert result.status == "INSUFFICIENT_DATA"
    assert result.catalogue_object_count == 0
    assert result.encounters == ()
    assert result.collision_probability_available is False
    assert result.covariance_available is False
    assert any("No surrounding catalogue" in item for item in result.limitations)


def test_zero_impulse_produces_unchanged_coorbital_encounter():
    primary = make_state()
    surrounding = make_state(
        object_id="NEIGHBOUR",
        position=(R + 500.0, 0.0, 0.0),
    )

    result = assess_secondary_conjunctions(
        primary_state=primary,
        surrounding_states=[surrounding],
        screening_start_s=0.0,
        screening_end_s=30.0,
        burn_epoch_s=10.0,
        delta_v_rtn_m_s=[0.0, 0.0, 0.0],
        config=SCAConfig(
            screening_radius_m=1_000.0,
            sample_interval_s=5.0,
            max_integration_step_s=1.0,
        ),
    )

    assert result.status == "ASSESSED"
    assert result.catalogue_object_count == 1
    assert len(result.encounters) == 1
    encounter = result.encounters[0]
    assert encounter.object_id == "NEIGHBOUR"
    assert encounter.classification == "UNCHANGED"
    assert encounter.baseline_minimum_separation_m == pytest.approx(
        encounter.maneuvered_minimum_separation_m,
        abs=1e-6,
    )


def test_transverse_impulse_changes_relative_trajectory():
    primary = make_state()
    surrounding = make_state(
        object_id="NEIGHBOUR",
        position=(R + 2_000.0, 0.0, 0.0),
        velocity=(-10.0, V, 0.0),
    )

    result = assess_secondary_conjunctions(
        primary_state=primary,
        surrounding_states=[surrounding],
        screening_start_s=0.0,
        screening_end_s=60.0,
        burn_epoch_s=0.0,
        delta_v_rtn_m_s=[0.0, 0.1, 0.0],
        config=SCAConfig(
            screening_radius_m=3_000.0,
            sample_interval_s=5.0,
            max_integration_step_s=1.0,
        ),
    )

    encounter = result.encounters[0]
    assert result.delta_v_m_s == pytest.approx(0.1)
    assert (
        encounter.baseline_minimum_separation_m
        != pytest.approx(encounter.maneuvered_minimum_separation_m, abs=1e-3)
    )

    # The returned visualization samples must be time-aligned and reflect
    # the actual propagated baseline and post-impulse trajectories.
    assert len(result.sample_times_s) > 2
    assert len(result.baseline_primary_positions_m) == len(result.sample_times_s)
    assert len(result.maneuvered_primary_positions_m) == len(result.sample_times_s)
    assert len(encounter.surrounding_positions_m) == len(result.sample_times_s)
    assert len(encounter.baseline_relative_positions_m) == len(result.sample_times_s)
    assert len(encounter.maneuvered_relative_positions_m) == len(result.sample_times_s)

    assert all(len(row) == 3 for row in encounter.baseline_relative_positions_m)
    assert all(len(row) == 3 for row in encounter.maneuvered_relative_positions_m)

    assert (
        encounter.baseline_relative_positions_m
        != encounter.maneuvered_relative_positions_m
    )
    assert (
        result.baseline_primary_positions_m
        != result.maneuvered_primary_positions_m
    )

    # Returned samples are immutable, preventing accidental chart-side mutation.
    with pytest.raises(TypeError):
        encounter.baseline_relative_positions_m[0][0] = 0.0


def test_result_does_not_claim_collision_probability():
    result = assess_secondary_conjunctions(
        primary_state=make_state(),
        surrounding_states=[
            make_state(object_id="NEIGHBOUR", position=(R + 2_000.0, 0.0, 0.0))
        ],
        screening_start_s=0.0,
        screening_end_s=20.0,
        burn_epoch_s=10.0,
        delta_v_rtn_m_s=[0.0, 0.0, 0.0],
    )

    assert result.collision_probability_available is False
    assert result.covariance_available is False
    assert any("No covariance propagation" in item for item in result.limitations)


def test_mismatched_catalogue_epoch_is_rejected():
    primary = make_state()
    surrounding = make_state(object_id="NEIGHBOUR", epoch=1.0)

    with pytest.raises(ValueError, match="same catalogue epoch"):
        assess_secondary_conjunctions(
            primary,
            [surrounding],
            0.0,
            60.0,
            10.0,
            [0.0, 0.0, 0.0],
        )


def test_unsupported_reference_frame_is_rejected():
    primary = make_state(frame="TEME")

    with pytest.raises(ValueError, match="Unsupported frame"):
        assess_secondary_conjunctions(
            primary,
            [make_state(object_id="NEIGHBOUR", position=(R + 500.0, 0.0, 0.0))],
            0.0,
            60.0,
            10.0,
            [0.0, 0.0, 0.0],
        )


def test_duplicate_object_ids_are_rejected():
    primary = make_state()
    surrounding = make_state(object_id="PRIMARY")

    with pytest.raises(ValueError, match="unique"):
        assess_secondary_conjunctions(
            primary,
            [surrounding],
            0.0,
            60.0,
            10.0,
            [0.0, 0.0, 0.0],
        )


@pytest.mark.parametrize(
    "start, end, burn",
    [
        (-1.0, 60.0, 10.0),
        (0.0, 0.0, 0.0),
        (0.0, 60.0, -1.0),
        (0.0, 60.0, 61.0),
        (np.nan, 60.0, 10.0),
    ],
)
def test_invalid_screening_intervals_are_rejected(start, end, burn):
    primary = make_state()
    surrounding = make_state(
        object_id="NEIGHBOUR",
        position=(R + 500.0, 0.0, 0.0),
    )

    with pytest.raises(ValueError):
        assess_secondary_conjunctions(
            primary,
            [surrounding],
            start,
            end,
            burn,
            [0.0, 0.0, 0.0],
        )


def test_result_reports_screening_model_and_limits():
    result = assess_secondary_conjunctions(
        primary_state=make_state(),
        surrounding_states=[
            make_state(object_id="NEIGHBOUR", position=(R + 500.0, 0.0, 0.0))
        ],
        screening_start_s=0.0,
        screening_end_s=20.0,
        burn_epoch_s=10.0,
        delta_v_rtn_m_s=[0.0, 0.0, 0.0],
    )

    assert result.frame == SUPPORTED_FRAME
    assert result.propagation_model == "Two-body + J2; classical RK4"
    assert result.status == "ASSESSED"
    assert len(result.limitations) >= 5



