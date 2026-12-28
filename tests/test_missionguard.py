import numpy as np
import pandas as pd
import pytest

from src.missionguard import (
    CandidatePath,
    calculate_assessment_cost,
    calculate_ideal_propellant_mass,
    assess_candidate_paths,
    parse_mission_catalogue,
)
from src.secondary_conjunction import SCAConfig, SUPPORTED_FRAME


R = 7_000_000.0
V = float(np.sqrt(3.986004418e14 / R))


def catalogue_frame(include_surrounding=True):
    rows = [
        {
            "object_id": "PRIMARY",
            "role": "PRIMARY",
            "epoch_s": 0.0,
            "x_m": R,
            "y_m": 0.0,
            "z_m": 0.0,
            "vx_m_s": 0.0,
            "vy_m_s": V,
            "vz_m_s": 0.0,
            "frame": SUPPORTED_FRAME,
        },
        {
            "object_id": "TARGET",
            "role": "TARGET",
            "epoch_s": 0.0,
            "x_m": R,
            "y_m": 10_000.0,
            "z_m": 0.0,
            "vx_m_s": 0.0,
            "vy_m_s": V,
            "vz_m_s": 0.0,
            "frame": SUPPORTED_FRAME,
        },
    ]

    if include_surrounding:
        rows.append(
            {
                "object_id": "DEBRIS-1",
                "role": "SURROUNDING",
                "epoch_s": 0.0,
                "x_m": R + 100_000.0,
                "y_m": 0.0,
                "z_m": 0.0,
                "vx_m_s": 0.0,
                "vy_m_s": V,
                "vz_m_s": 0.0,
                "frame": SUPPORTED_FRAME,
            }
        )

    return pd.DataFrame(rows)


def test_parse_catalogue_with_primary_target_and_surrounding():
    result = parse_mission_catalogue(catalogue_frame())

    assert result.primary.object_id == "PRIMARY"
    assert result.target.object_id == "TARGET"
    assert len(result.surrounding) == 1
    assert result.source_epoch_s == 0.0


def test_parse_catalogue_allows_no_surrounding_objects():
    result = parse_mission_catalogue(
        catalogue_frame(include_surrounding=False)
    )

    assert result.surrounding == ()


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda df: df.drop(columns=["vx_m_s"]), "Missing required columns"),
        (lambda df: df.iloc[:1].copy(), "exactly one TARGET"),
        (
            lambda df: pd.concat([df, df.iloc[[0]]], ignore_index=True),
            "unique",
        ),
        (
            lambda df: df.assign(frame="TEME"),
            "Frame conversion is not performed",
        ),
        (
            lambda df: df.assign(epoch_s=[0.0, 1.0, 0.0]),
            "same epoch_s",
        ),
        (
            lambda df: df.assign(x_m=[6_000_000.0, R, R + 100_000.0]),
            "at or below Earth's",
        ),
    ],
)
def test_invalid_catalogues_are_rejected(mutation, message):
    frame = mutation(catalogue_frame())

    with pytest.raises(ValueError, match=message):
        parse_mission_catalogue(frame)


def test_candidate_paths_separate_primary_and_secondary_results():
    catalogue = parse_mission_catalogue(catalogue_frame())

    candidates = (
        CandidatePath("Path A", 0.0, (0.0, 0.0, 0.0)),
        CandidatePath("Path B", 20.0, (0.0, 0.01, 0.0)),
    )

    results = assess_candidate_paths(
        catalogue,
        candidates,
        screening_start_s=0.0,
        screening_end_s=60.0,
        config=SCAConfig(
            screening_radius_m=1_000.0,
            sample_interval_s=10.0,
            max_integration_step_s=5.0,
        ),
    )

    assert [item.name for item in results] == ["Path A", "Path B"]

    for result in results:
        assert result.primary_assessment.status == "ASSESSED"
        assert len(result.primary_assessment.encounters) == 1
        assert result.primary_assessment.encounters[0].object_id == "TARGET"
        assert result.secondary_assessment.status == "ASSESSED"
        assert len(result.secondary_assessment.encounters) == 1
        assert result.secondary_assessment.encounters[0].object_id == "DEBRIS-1"
        assert result.primary_assessment.collision_probability_available is False
        assert result.secondary_assessment.covariance_available is False

    assert results[0].delta_v_m_s == pytest.approx(0.0)
    assert results[1].delta_v_m_s == pytest.approx(0.01)


def test_empty_surrounding_catalogue_reports_insufficient_data():
    catalogue = parse_mission_catalogue(
        catalogue_frame(include_surrounding=False)
    )

    result = assess_candidate_paths(
        catalogue,
        [CandidatePath("Path A", 0.0, (0.0, 0.0, 0.0))],
        screening_start_s=0.0,
        screening_end_s=30.0,
        config=SCAConfig(sample_interval_s=10.0),
    )[0]

    assert result.primary_assessment.status == "ASSESSED"
    assert result.secondary_assessment.status == "INSUFFICIENT_DATA"
    assert not result.secondary_assessment.encounters


def test_candidate_burn_outside_screening_window_is_rejected():
    catalogue = parse_mission_catalogue(catalogue_frame())

    with pytest.raises(ValueError, match="inside the screening interval"):
        assess_candidate_paths(
            catalogue,
            [CandidatePath("Invalid", 90.0, (0.0, 0.0, 0.0))],
            screening_start_s=0.0,
            screening_end_s=60.0,
        )


def test_ideal_propellant_mass_is_zero_for_zero_delta_v():
    assert calculate_ideal_propellant_mass(500.0, 0.0, 220.0) == pytest.approx(0.0)


def test_ideal_propellant_mass_is_positive_for_positive_delta_v():
    mass = calculate_ideal_propellant_mass(500.0, 10.0, 220.0)

    assert 0.0 < mass < 500.0


def test_cost_breakdown_and_fleet_scaling():
    result = calculate_assessment_cost(
        propellant_mass_kg=2.0,
        fuel_price_per_kg=100.0,
        analyst_hours=3.0,
        analyst_rate_per_hour=50.0,
        operations_hours=2.0,
        operations_rate_per_hour=75.0,
        fleet_count=4,
        events_per_spacecraft=2,
    )

    assert result["fuel_cost"] == pytest.approx(200.0)
    assert result["analysis_cost"] == pytest.approx(150.0)
    assert result["operations_cost"] == pytest.approx(150.0)
    assert result["per_event_cost"] == pytest.approx(500.0)
    assert result["fleet_scenario_cost"] == pytest.approx(4_000.0)
    assert result["is_estimate"] is True


@pytest.mark.parametrize(
    "mass, delta_v, isp",
    [
        (0.0, 1.0, 200.0),
        (500.0, -1.0, 200.0),
        (500.0, 1.0, 0.0),
        (np.nan, 1.0, 200.0),
    ],
)
def test_invalid_propellant_inputs_are_rejected(mass, delta_v, isp):
    with pytest.raises(ValueError):
        calculate_ideal_propellant_mass(mass, delta_v, isp)


def test_negative_cost_assumptions_are_rejected():
    with pytest.raises(ValueError, match="cannot be negative"):
        calculate_assessment_cost(1.0, -1.0, 1.0, 1.0, 1.0, 1.0)
