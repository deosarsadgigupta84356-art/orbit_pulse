"""MissionGuard 360: validated Cartesian scenario assessment and economics."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd

from src.secondary_conjunction import (
    CartesianObjectState,
    SCAConfig,
    SUPPORTED_FRAME,
    assess_secondary_conjunctions,
)


REQUIRED_COLUMNS = (
    "object_id", "role", "epoch_s",
    "x_m", "y_m", "z_m",
    "vx_m_s", "vy_m_s", "vz_m_s",
    "frame",
)

NUMERIC_COLUMNS = (
    "epoch_s", "x_m", "y_m", "z_m",
    "vx_m_s", "vy_m_s", "vz_m_s",
)


@dataclass(frozen=True)
class MissionCatalogue:
    primary: CartesianObjectState
    target: CartesianObjectState
    surrounding: Tuple[CartesianObjectState, ...]
    source_frame: str
    source_epoch_s: float


@dataclass(frozen=True)
class CandidatePath:
    name: str
    burn_epoch_s: float
    delta_v_rtn_m_s: Tuple[float, float, float]


@dataclass(frozen=True)
class CandidateAssessment:
    name: str
    burn_epoch_s: float
    delta_v_rtn_m_s: Tuple[float, float, float]
    delta_v_m_s: float
    primary_assessment: object
    secondary_assessment: object


def parse_mission_catalogue(source):
    """Parse a CSV-like source with one PRIMARY, one TARGET, and 0+ SURROUNDING rows."""
    try:
        frame = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    except Exception as exc:
        raise ValueError(f"Unable to read the Cartesian catalogue: {exc}") from exc

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    if frame.empty:
        raise ValueError("The catalogue contains no object rows.")

    frame = frame.loc[:, REQUIRED_COLUMNS].copy()

    for column in ("object_id", "role", "frame"):
        if frame[column].isna().any():
            raise ValueError(f"{column} must not contain missing values.")
        frame[column] = frame[column].astype(str).str.strip()

    frame["role"] = frame["role"].str.upper()

    if frame["object_id"].eq("").any():
        raise ValueError("Object IDs must not be blank.")

    if frame["object_id"].duplicated().any():
        duplicates = frame.loc[
            frame["object_id"].duplicated(keep=False), "object_id"
        ].tolist()
        raise ValueError(f"Object IDs must be unique. Duplicates: {duplicates}")

    allowed_roles = {"PRIMARY", "TARGET", "SURROUNDING"}
    invalid_roles = sorted(set(frame["role"]) - allowed_roles)
    if invalid_roles:
        raise ValueError(f"Unsupported role values: {invalid_roles}")

    if int((frame["role"] == "PRIMARY").sum()) != 1:
        raise ValueError("The catalogue must contain exactly one PRIMARY row.")

    if int((frame["role"] == "TARGET").sum()) != 1:
        raise ValueError("The catalogue must contain exactly one TARGET row.")

    if not frame["frame"].eq(SUPPORTED_FRAME).all():
        raise ValueError(
            f"All objects must use {SUPPORTED_FRAME}. "
            "Frame conversion is not performed."
        )

    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    values = frame.loc[:, NUMERIC_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Epoch, position, and velocity values must be finite.")

    epochs = frame["epoch_s"].to_numpy(dtype=float)
    if not np.allclose(epochs, epochs[0], rtol=0.0, atol=1e-6):
        raise ValueError("All catalogue objects must use the same epoch_s.")

    def make_state(row):
        return CartesianObjectState(
            object_id=str(row["object_id"]),
            epoch_s=float(row["epoch_s"]),
            position_m=(
                float(row["x_m"]),
                float(row["y_m"]),
                float(row["z_m"]),
            ),
            velocity_m_s=(
                float(row["vx_m_s"]),
                float(row["vy_m_s"]),
                float(row["vz_m_s"]),
            ),
            frame=str(row["frame"]),
        )

    primary = make_state(frame.loc[frame["role"] == "PRIMARY"].iloc[0])
    target = make_state(frame.loc[frame["role"] == "TARGET"].iloc[0])
    surrounding = tuple(
        make_state(row)
        for _, row in frame.loc[frame["role"] == "SURROUNDING"].iterrows()
    )

    # Reuse the physics engine's state validation for every parsed object.
    for state in (primary, target, *surrounding):
        if state.frame != SUPPORTED_FRAME:
            raise ValueError(f"Unsupported frame for {state.object_id}.")
        if not np.isfinite(state.epoch_s):
            raise ValueError(f"Invalid epoch for {state.object_id}.")
        if np.linalg.norm(state.position_m) <= 6_378_137.0:
            raise ValueError(
                f"{state.object_id} is at or below Earth's equatorial reference radius."
            )

    return MissionCatalogue(
        primary=primary,
        target=target,
        surrounding=surrounding,
        source_frame=SUPPORTED_FRAME,
        source_epoch_s=float(epochs[0]),
    )


def assess_candidate_paths(
    catalogue,
    candidates,
    screening_start_s,
    screening_end_s,
    config=None,
):
    """Assess primary-target and secondary-object geometry for each candidate.

    All times are seconds relative to the shared catalogue epoch.
    Each candidate applies one impulsive RTN manoeuvre to the PRIMARY only.
    """
    if not isinstance(catalogue, MissionCatalogue):
        raise TypeError("catalogue must be a MissionCatalogue.")

    config = SCAConfig() if config is None else config
    candidates = tuple(candidates)

    if not candidates:
        raise ValueError("At least one candidate path is required.")

    start = float(screening_start_s)
    end = float(screening_end_s)

    if not np.isfinite([start, end]).all():
        raise ValueError("Screening interval must be finite.")

    if start < catalogue.source_epoch_s or end <= start:
        raise ValueError("Require catalogue epoch <= start < end.")

    names = [candidate.name for candidate in candidates]
    if len(set(names)) != len(names):
        raise ValueError("Candidate path names must be unique.")

    results = []

    for candidate in candidates:
        if not isinstance(candidate, CandidatePath):
            raise TypeError("Each candidate must be a CandidatePath.")

        burn = float(candidate.burn_epoch_s)
        delta_v = np.asarray(candidate.delta_v_rtn_m_s, dtype=float)

        if not np.isfinite(burn) or not start <= burn <= end:
            raise ValueError(
                f"{candidate.name}: burn epoch must be inside the screening interval."
            )

        if delta_v.shape != (3,) or not np.isfinite(delta_v).all():
            raise ValueError(
                f"{candidate.name}: RTN delta-v must contain three finite values."
            )

        # Primary-target assessment: the target is not manoeuvred.
        primary_result = assess_secondary_conjunctions(
            primary_state=catalogue.primary,
            surrounding_states=(catalogue.target,),
            screening_start_s=start,
            screening_end_s=end,
            burn_epoch_s=burn,
            delta_v_rtn_m_s=delta_v,
            config=config,
        )

        # Secondary assessment: exclude the target to avoid double-counting it.
        secondary_result = assess_secondary_conjunctions(
            primary_state=catalogue.primary,
            surrounding_states=catalogue.surrounding,
            screening_start_s=start,
            screening_end_s=end,
            burn_epoch_s=burn,
            delta_v_rtn_m_s=delta_v,
            config=config,
        )

        results.append(
            CandidateAssessment(
                name=candidate.name,
                burn_epoch_s=burn,
                delta_v_rtn_m_s=tuple(float(value) for value in delta_v),
                delta_v_m_s=float(np.linalg.norm(delta_v)),
                primary_assessment=primary_result,
                secondary_assessment=secondary_result,
            )
        )

    return tuple(results)


def calculate_ideal_propellant_mass(initial_mass_kg, delta_v_m_s, isp_s):
    """Ideal Tsiolkovsky propellant estimate; excludes real-system losses."""
    mass = float(initial_mass_kg)
    delta_v = float(delta_v_m_s)
    isp = float(isp_s)

    if not np.isfinite([mass, delta_v, isp]).all():
        raise ValueError("Mass, delta-v, and specific impulse must be finite.")

    if mass <= 0.0 or delta_v < 0.0 or isp <= 0.0:
        raise ValueError("Mass and Isp must be positive; delta-v cannot be negative.")

    g0 = 9.80665
    return float(mass * (1.0 - np.exp(-delta_v / (isp * g0))))


def calculate_assessment_cost(
    propellant_mass_kg,
    fuel_price_per_kg,
    analyst_hours,
    analyst_rate_per_hour,
    operations_hours,
    operations_rate_per_hour,
    fleet_count=1,
    events_per_spacecraft=1,
):
    """Transparent direct-cost estimate from user-supplied assumptions."""
    values = np.asarray(
        [
            propellant_mass_kg,
            fuel_price_per_kg,
            analyst_hours,
            analyst_rate_per_hour,
            operations_hours,
            operations_rate_per_hour,
            fleet_count,
            events_per_spacecraft,
        ],
        dtype=float,
    )

    if not np.isfinite(values).all():
        raise ValueError("All cost assumptions must be finite.")

    if np.any(values < 0.0):
        raise ValueError("Cost assumptions cannot be negative.")

    fuel_cost = float(propellant_mass_kg * fuel_price_per_kg)
    analysis_cost = float(analyst_hours * analyst_rate_per_hour)
    operations_cost = float(operations_hours * operations_rate_per_hour)
    per_event_cost = fuel_cost + analysis_cost + operations_cost

    return {
        "fuel_cost": fuel_cost,
        "analysis_cost": analysis_cost,
        "operations_cost": operations_cost,
        "per_event_cost": per_event_cost,
        "fleet_scenario_cost": float(
            per_event_cost * fleet_count * events_per_spacecraft
        ),
        "fleet_count": int(fleet_count),
        "events_per_spacecraft": int(events_per_spacecraft),
        "is_estimate": True,
    }
