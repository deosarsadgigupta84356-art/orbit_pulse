"""Secondary Conjunction Assessment: deterministic demos and external catalogues."""

from io import BytesIO
import hashlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.orbital_view import EARTH_TEXTURE, _earth_mesh_data
from src.secondary_conjunction import (
    CartesianObjectState,
    SCAConfig,
    SUPPORTED_FRAME,
    assess_secondary_conjunctions,
)


REQUIRED_COLUMNS = [
    "object_id", "role", "epoch_s",
    "x_m", "y_m", "z_m",
    "vx_m_s", "vy_m_s", "vz_m_s",
    "frame",
]

MU_EARTH_M3_S2 = 3.986004418e14
EARTH_RADIUS_M = 6_378_137.0
DEMO_DURATION_S = 600.0
DEMO_SAMPLE_INTERVAL_S = 5.0
DEMO_INTEGRATION_STEP_S = 1.0
DEMO_SCREENING_RADIUS_M = 1_000.0


def _circular_speed(radius_m):
    return float(np.sqrt(MU_EARTH_M3_S2 / radius_m))


def _demo_scenarios():
    """Deterministic Cartesian initial states tested with the SCA engine."""
    radius = 7_000_000.0
    speed = _circular_speed(radius)

    common_primary = CartesianObjectState(
        object_id="PRIMARY_DEMO",
        epoch_s=0.0,
        position_m=(radius, 0.0, 0.0),
        velocity_m_s=(0.0, speed, 0.0),
        frame=SUPPORTED_FRAME,
    )

    return {
        "Worsened secondary encounter": {
            "description": (
                "The maneuver makes an already screened surrounding-object "
                "encounter closer. This illustrates why a primary maneuver "
                "must also be checked against the wider environment."
            ),
            "primary": common_primary,
            "surrounding": CartesianObjectState(
                object_id="SURROUNDING_DEMO",
                epoch_s=0.0,
                position_m=(
                    radius - 1966.6553639214292,
                    -2657.9924480745367,
                    -1486.2387051498117,
                ),
                velocity_m_s=(
                    6.7223121481130725,
                    speed + 4.887923613183759,
                    3.8759740067396375,
                ),
                frame=SUPPORTED_FRAME,
            ),
            "delta_v": (0.0, -0.3, 0.0),
            "expected": "WORSENED",
        },
        "Improved secondary encounter": {
            "description": (
                "The maneuver increases the separation from a surrounding "
                "object. The result is a geometric improvement for this "
                "secondary encounter only."
            ),
            "primary": common_primary,
            "surrounding": CartesianObjectState(
                object_id="SURROUNDING_DEMO",
                epoch_s=0.0,
                position_m=(radius + 2000.0, 0.0, 0.0),
                velocity_m_s=(-10.0, speed, 0.0),
                frame=SUPPORTED_FRAME,
            ),
            "delta_v": (0.0, 0.1, 0.0),
            "expected": "IMPROVED",
        },
        "Unchanged secondary encounter": {
            "description": (
                "A zero-impulse control case. Baseline and maneuvered "
                "trajectories should coincide."
            ),
            "primary": common_primary,
            "surrounding": CartesianObjectState(
                object_id="SURROUNDING_DEMO",
                epoch_s=0.0,
                position_m=(radius + 2000.0, 0.0, 0.0),
                velocity_m_s=(-10.0, speed, 0.0),
                frame=SUPPORTED_FRAME,
            ),
            "delta_v": (0.0, 0.0, 0.0),
            "expected": "UNCHANGED",
        },
    }


def _template_csv():
    speed = _circular_speed(7_000_000.0)
    example = pd.DataFrame(
        [
            {
                "object_id": "PRIMARY_EXAMPLE",
                "role": "PRIMARY",
                "epoch_s": 0.0,
                "x_m": 7_000_000.0,
                "y_m": 0.0,
                "z_m": 0.0,
                "vx_m_s": 0.0,
                "vy_m_s": speed,
                "vz_m_s": 0.0,
                "frame": SUPPORTED_FRAME,
            },
            {
                "object_id": "SURROUNDING_EXAMPLE",
                "role": "SURROUNDING",
                "epoch_s": 0.0,
                "x_m": 7_002_000.0,
                "y_m": 0.0,
                "z_m": 0.0,
                "vx_m_s": -10.0,
                "vy_m_s": speed,
                "vz_m_s": 0.0,
                "frame": SUPPORTED_FRAME,
            },
        ]
    )
    return example.to_csv(index=False).encode("utf-8")


def _parse_catalogue(uploaded_file):
    try:
        frame = pd.read_csv(uploaded_file)
    except Exception as exc:
        raise ValueError(f"Unable to read the CSV: {exc}") from exc

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(missing)}")

    if frame.empty:
        raise ValueError("The uploaded catalogue contains no object rows.")

    frame = frame[REQUIRED_COLUMNS].copy()

    if frame["object_id"].isna().any():
        raise ValueError("Object IDs must not be missing or blank.")

    frame["object_id"] = frame["object_id"].astype(str).str.strip()
    frame["role"] = frame["role"].astype(str).str.strip().str.upper()
    frame["frame"] = frame["frame"].astype(str).str.strip()

    if frame["object_id"].eq("").any():
        raise ValueError("Object IDs must not be blank.")

    if frame["object_id"].duplicated().any():
        duplicates = frame.loc[
            frame["object_id"].duplicated(keep=False), "object_id"
        ].tolist()
        raise ValueError(f"Duplicate object IDs: {duplicates}")

    if not frame["role"].isin(["PRIMARY", "SURROUNDING"]).all():
        raise ValueError("role must be PRIMARY or SURROUNDING.")

    if int((frame["role"] == "PRIMARY").sum()) != 1:
        raise ValueError("The catalogue must contain exactly one PRIMARY row.")

    if int((frame["role"] == "SURROUNDING").sum()) < 1:
        raise ValueError("At least one SURROUNDING row is required.")

    if not frame["frame"].eq(SUPPORTED_FRAME).all():
        raise ValueError(
            f"All rows must declare {SUPPORTED_FRAME}. "
            "Frame conversion is not performed."
        )

    numeric_columns = [
        "epoch_s", "x_m", "y_m", "z_m",
        "vx_m_s", "vy_m_s", "vz_m_s",
    ]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if not np.isfinite(frame[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("Epoch, position, and velocity values must all be finite.")

    epochs = frame["epoch_s"].to_numpy(dtype=float)
    if not np.allclose(epochs, epochs[0], rtol=0.0, atol=1e-6):
        raise ValueError("All catalogue objects must use the same epoch_s.")

    def to_state(row):
        return CartesianObjectState(
            object_id=row["object_id"],
            epoch_s=float(row["epoch_s"]),
            position_m=(row["x_m"], row["y_m"], row["z_m"]),
            velocity_m_s=(row["vx_m_s"], row["vy_m_s"], row["vz_m_s"]),
            frame=row["frame"],
        )

    primary_row = frame.loc[frame["role"] == "PRIMARY"].iloc[0]
    surrounding_rows = frame.loc[frame["role"] == "SURROUNDING"]

    return (
        to_state(primary_row),
        tuple(to_state(row) for _, row in surrounding_rows.iterrows()),
        frame,
    )


def _surrounding_editor_frame(states):
    """Create an editable table while keeping the primary state separate."""
    rows = []
    for state in states:
        rows.append(
            {
                "object_id": state.object_id,
                "epoch_s": float(state.epoch_s),
                "x_m": float(state.position_m[0]),
                "y_m": float(state.position_m[1]),
                "z_m": float(state.position_m[2]),
                "vx_m_s": float(state.velocity_m_s[0]),
                "vy_m_s": float(state.velocity_m_s[1]),
                "vz_m_s": float(state.velocity_m_s[2]),
                "frame": state.frame,
                "include": True,
            }
        )

    columns = [
        "object_id", "epoch_s",
        "x_m", "y_m", "z_m",
        "vx_m_s", "vy_m_s", "vz_m_s",
        "frame", "include",
    ]
    return pd.DataFrame(rows, columns=columns)


def _states_from_surrounding_editor(primary_state, edited_frame):
    """Validate edited catalogue rows and return included states and exclusions."""
    required = [
        "object_id", "epoch_s",
        "x_m", "y_m", "z_m",
        "vx_m_s", "vy_m_s", "vz_m_s",
        "frame", "include",
    ]
    missing = [column for column in required if column not in edited_frame.columns]
    if missing:
        raise ValueError(f"Editable catalogue is missing columns: {missing}")

    numeric_columns = [
        "epoch_s", "x_m", "y_m", "z_m",
        "vx_m_s", "vy_m_s", "vz_m_s",
    ]
    included_states = []
    excluded_ids = []
    seen_ids = {str(primary_state.object_id).strip()}

    for row_number, (_, row) in enumerate(edited_frame.iterrows(), start=1):
        values = [row[column] for column in required if column != "include"]
        is_blank = all(
            value is None or (
                isinstance(value, str) and not value.strip()
            ) or pd.isna(value)
            for value in values
        )
        if is_blank:
            continue

        raw_id = row["object_id"]
        if raw_id is None or pd.isna(raw_id) or not str(raw_id).strip():
            raise ValueError(f"Row {row_number}: object_id is required.")
        object_id = str(raw_id).strip()

        if object_id in seen_ids:
            raise ValueError(
                f"Row {row_number}: duplicate object ID '{object_id}'. "
                "IDs must also differ from the protected primary object."
            )
        seen_ids.add(object_id)

        frame = str(row["frame"]).strip()
        if frame != SUPPORTED_FRAME:
            raise ValueError(
                f"Row {row_number}: frame must be {SUPPORTED_FRAME}; "
                "frame conversion is not performed."
            )

        numbers = {}
        for column in numeric_columns:
            try:
                numbers[column] = float(row[column])
            except (TypeError, ValueError):
                raise ValueError(
                    f"Row {row_number}: {column} must be a finite number."
                ) from None
            if not np.isfinite(numbers[column]):
                raise ValueError(
                    f"Row {row_number}: {column} must be a finite number."
                )

        if not np.isclose(
            numbers["epoch_s"],
            float(primary_state.epoch_s),
            rtol=0.0,
            atol=1e-6,
        ):
            raise ValueError(
                f"Row {row_number}: epoch_s must match the primary epoch "
                f"({primary_state.epoch_s:g} s)."
            )

        include_value = row["include"]
        include = True if pd.isna(include_value) else bool(include_value)

        state = CartesianObjectState(
            object_id=object_id,
            epoch_s=numbers["epoch_s"],
            position_m=(
                numbers["x_m"], numbers["y_m"], numbers["z_m"]
            ),
            velocity_m_s=(
                numbers["vx_m_s"], numbers["vy_m_s"], numbers["vz_m_s"]
            ),
            frame=frame,
        )

        if include:
            included_states.append(state)
        else:
            excluded_ids.append(object_id)

    if not included_states:
        raise ValueError(
            "At least one surrounding object must be included in the assessment."
        )

    return tuple(included_states), tuple(excluded_ids)


def _interpolate_vector(times, vectors, target_time):
    times = np.asarray(times, dtype=float)
    vectors = np.asarray(vectors, dtype=float)

    if len(times) == 1:
        return vectors[0]

    return np.asarray([
        np.interp(target_time, times, vectors[:, axis])
        for axis in range(vectors.shape[1])
    ])


def _closest_relative_vector(times, positions, target_time):
    return _interpolate_vector(times, positions, target_time)


def _earth_centred_figure(
    result,
    show_baseline=True,
    show_maneuvered=True,
    show_surrounding=True,
    show_cpa=True,
):
    """Render all assessed objects around the shared textured Earth."""
    times = np.asarray(result.sample_times_s, dtype=float)
    baseline_primary = np.asarray(
        result.baseline_primary_positions_m, dtype=float
    ) / 1000.0
    maneuvered_primary = np.asarray(
        result.maneuvered_primary_positions_m, dtype=float
    ) / 1000.0

    figure = go.Figure()
    earth_radius_km = EARTH_RADIUS_M / 1000.0

    # Reuse the cached seven-array mesh from dashboard.orbital_view.
    try:
        mesh = _earth_mesh_data(str(EARTH_TEXTURE))
        figure.add_trace(
            go.Mesh3d(
                x=np.asarray(mesh[0]) * earth_radius_km,
                y=np.asarray(mesh[1]) * earth_radius_km,
                z=np.asarray(mesh[2]) * earth_radius_km,
                i=mesh[4],
                j=mesh[5],
                k=mesh[6],
                vertexcolor=mesh[3],
                name="NASA Blue Marble Earth",
                hovertemplate="Earth texture reference<extra></extra>",
                flatshading=False,
                lighting=dict(
                    ambient=0.65,
                    diffuse=0.8,
                    specular=0.35,
                    roughness=0.75,
                    fresnel=0.15,
                ),
                lightposition=dict(x=100, y=150, z=200),
                showscale=False,
            )
        )
    except (FileNotFoundError, OSError, ValueError):
        latitude = np.linspace(-np.pi / 2, np.pi / 2, 24)
        longitude = np.linspace(0, 2 * np.pi, 48)
        lon, lat = np.meshgrid(longitude, latitude)
        figure.add_trace(
            go.Surface(
                x=earth_radius_km * np.cos(lat) * np.cos(lon),
                y=earth_radius_km * np.cos(lat) * np.sin(lon),
                z=earth_radius_km * np.sin(lat),
                colorscale=[[0, "#12365A"], [1, "#245B83"]],
                opacity=0.48,
                showscale=False,
                name="Earth fallback",
                hoverinfo="skip",
            )
        )

    # Subtle atmospheric shell.
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 30)
    longitude = np.linspace(0, 2 * np.pi, 56)
    lon, lat = np.meshgrid(longitude, latitude)
    atmosphere_radius = earth_radius_km * 1.035

    figure.add_trace(
        go.Surface(
            x=atmosphere_radius * np.cos(lat) * np.cos(lon),
            y=atmosphere_radius * np.cos(lat) * np.sin(lon),
            z=atmosphere_radius * np.sin(lat),
            surfacecolor=np.ones_like(lon),
            colorscale=[[0, "#38BDF8"], [1, "#38BDF8"]],
            opacity=0.10,
            showscale=False,
            name="Atmospheric glow",
            hoverinfo="skip",
            lighting=dict(
                ambient=1,
                diffuse=0,
                specular=0.2,
                roughness=1,
            ),
        )
    )

    if show_baseline:
        figure.add_trace(
            go.Scatter3d(
                x=baseline_primary[:, 0],
                y=baseline_primary[:, 1],
                z=baseline_primary[:, 2],
                mode="lines",
                line={"width": 5, "color": "#38BDF8"},
                name="Primary baseline",
            )
        )

    if show_maneuvered:
        figure.add_trace(
            go.Scatter3d(
                x=maneuvered_primary[:, 0],
                y=maneuvered_primary[:, 1],
                z=maneuvered_primary[:, 2],
                mode="lines",
                line={"width": 5, "color": "#F59E0B", "dash": "dash"},
                name="Primary after maneuver",
            )
        )

    baseline_primary_cpas = []
    maneuvered_primary_cpas = []
    surrounding_cpas = []

    # Every assessed object is plotted, regardless of selected detail object.
    for encounter in result.encounters:
        surrounding = np.asarray(
            encounter.surrounding_positions_m, dtype=float
        ) / 1000.0

        if show_surrounding:
            figure.add_trace(
                go.Scatter3d(
                    x=surrounding[:, 0],
                    y=surrounding[:, 1],
                    z=surrounding[:, 2],
                    mode="lines",
                    line={"width": 3, "color": "#34D399"},
                    name=f"Surrounding: {encounter.object_id}",
                )
            )

        if show_cpa:
            baseline_time = encounter.baseline_closest_approach_s
            maneuvered_time = encounter.maneuvered_closest_approach_s

            baseline_primary_cpas.append(
                _interpolate_vector(times, baseline_primary, baseline_time)
            )
            maneuvered_primary_cpas.append(
                _interpolate_vector(times, maneuvered_primary, maneuvered_time)
            )
            surrounding_cpas.append(
                _interpolate_vector(times, surrounding, baseline_time)
            )
            surrounding_cpas.append(
                _interpolate_vector(times, surrounding, maneuvered_time)
            )

    if show_cpa and baseline_primary_cpas:
        baseline_points = np.asarray(baseline_primary_cpas)
        maneuvered_points = np.asarray(maneuvered_primary_cpas)
        surrounding_points = np.asarray(surrounding_cpas)

        figure.add_trace(
            go.Scatter3d(
                x=baseline_points[:, 0],
                y=baseline_points[:, 1],
                z=baseline_points[:, 2],
                mode="markers",
                marker={"size": 7, "color": "#38BDF8", "symbol": "diamond"},
                name="Baseline primary at CPA",
            )
        )
        figure.add_trace(
            go.Scatter3d(
                x=maneuvered_points[:, 0],
                y=maneuvered_points[:, 1],
                z=maneuvered_points[:, 2],
                mode="markers",
                marker={"size": 7, "color": "#F59E0B", "symbol": "diamond"},
                name="Maneuvered primary at CPA",
            )
        )
        figure.add_trace(
            go.Scatter3d(
                x=surrounding_points[:, 0],
                y=surrounding_points[:, 1],
                z=surrounding_points[:, 2],
                mode="markers",
                marker={"size": 5, "color": "#34D399"},
                name="Surrounding objects at CPA",
            )
        )

    figure.update_layout(
        height=680,
        margin={"l": 0, "r": 0, "t": 35, "b": 0},
        legend={"orientation": "h", "y": -0.12},
        scene={
            "xaxis_title": "ECI X (km)",
            "yaxis_title": "ECI Y (km)",
            "zaxis_title": "ECI Z (km)",
            "aspectmode": "data",
            "camera": {"eye": {"x": 1.6, "y": 1.6, "z": 1.1}},
        },
        uirevision="orbit-pulse-sca-earth-view",
    )
    return figure


def _relative_figure(selected, sample_times):
    times = np.asarray(sample_times, dtype=float)
    baseline = np.asarray(
        selected.baseline_relative_positions_m, dtype=float
    )
    maneuvered = np.asarray(
        selected.maneuvered_relative_positions_m, dtype=float
    )

    if len(times) != len(baseline) or len(times) != len(maneuvered):
        raise ValueError("Relative trajectories and sample times must align.")

    baseline_cpa = _closest_relative_vector(
        times, baseline, selected.baseline_closest_approach_s
    )
    maneuvered_cpa = _closest_relative_vector(
        times, maneuvered, selected.maneuvered_closest_approach_s
    )

    figure = go.Figure()
    figure.add_trace(
        go.Scatter3d(
            x=baseline[:, 0], y=baseline[:, 1], z=baseline[:, 2],
            mode="lines",
            line={"width": 6, "color": "#38BDF8"},
            name="Baseline relative path",
        )
    )
    figure.add_trace(
        go.Scatter3d(
            x=maneuvered[:, 0], y=maneuvered[:, 1], z=maneuvered[:, 2],
            mode="lines",
            line={"width": 6, "color": "#F59E0B", "dash": "dash"},
            name="Maneuvered relative path",
        )
    )
    figure.add_trace(
        go.Scatter3d(
            x=[0.0], y=[0.0], z=[0.0],
            mode="markers",
            marker={"size": 7, "color": "#34D399"},
            name="Surrounding-object origin",
        )
    )
    figure.add_trace(
        go.Scatter3d(
            x=[baseline_cpa[0]], y=[baseline_cpa[1]], z=[baseline_cpa[2]],
            mode="markers",
            marker={"size": 7, "color": "#38BDF8", "symbol": "diamond"},
            name="Baseline CPA estimate",
        )
    )
    figure.add_trace(
        go.Scatter3d(
            x=[maneuvered_cpa[0]], y=[maneuvered_cpa[1]], z=[maneuvered_cpa[2]],
            mode="markers",
            marker={"size": 7, "color": "#F59E0B", "symbol": "diamond"},
            name="Maneuvered CPA estimate",
        )
    )
    figure.update_layout(
        height=560,
        margin={"l": 0, "r": 0, "t": 25, "b": 0},
        legend={"orientation": "h", "y": -0.08},
        scene={
            "xaxis_title": "Relative X (m)",
            "yaxis_title": "Relative Y (m)",
            "zaxis_title": "Relative Z (m)",
            "aspectmode": "data",
        },
        uirevision=f"orbit-pulse-sca-relative-{selected.object_id}",
    )
    return figure


def _separation_figure(result, selected, screening_radius):
    times = np.asarray(result.sample_times_s, dtype=float)
    baseline = np.asarray(
        selected.baseline_relative_positions_m, dtype=float
    )
    maneuvered = np.asarray(
        selected.maneuvered_relative_positions_m, dtype=float
    )

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=times,
            y=np.linalg.norm(baseline, axis=1),
            mode="lines",
            name="Baseline separation",
            line={"width": 3, "color": "#38BDF8"},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=times,
            y=np.linalg.norm(maneuvered, axis=1),
            mode="lines",
            name="Maneuvered separation",
            line={"width": 3, "color": "#F59E0B"},
        )
    )
    figure.add_hline(
        y=screening_radius,
        line_dash="dot",
        line_color="#EF4444",
        annotation_text="Geometric screening radius",
    )
    figure.update_layout(
        height=360,
        xaxis_title="Seconds after catalogue epoch",
        yaxis_title="Separation (m)",
        margin={"l": 10, "r": 10, "t": 35, "b": 10},
        legend={"orientation": "h"},
    )
    return figure


def render_secondary_conjunction_assessment():
    st.title("Secondary Conjunction Assessment")
    st.caption(
        "Compare the surrounding orbital environment before and after "
        "a hypothetical maneuver of the primary object."
    )

    st.info(
        "The built-in scenarios are deterministic simulations for exploring "
        "the SCA workflow. They are not real satellite ephemerides or "
        "operational collision predictions."
    )

    source_mode = st.radio(
        "Assessment input",
        ["Built-in demonstration", "External Cartesian catalogue"],
        horizontal=True,
        key="sca_input_mode",
    )

    scenarios = _demo_scenarios()
    expected_classification = None
    catalogue = None

    if source_mode == "Built-in demonstration":
        scenario_name = st.selectbox(
            "Choose a demonstration scenario",
            options=list(scenarios.keys()),
            index=0,
            key="sca_demo_scenario",
        )
        scenario = scenarios[scenario_name]
        primary_state = scenario["primary"]
        surrounding_states = (scenario["surrounding"],)
        editor_identity = f"demo:{scenario_name}"
        default_delta_v = scenario["delta_v"]
        expected_classification = scenario["expected"]
        delta_v_widget_scope = f"demo_{scenario_name}"

        st.markdown(f"**Scenario:** {scenario_name}")
        st.write(scenario["description"])
        st.caption(
            "The default impulse reproduces a previously tested deterministic "
            "case. Changing the impulse recalculates the propagated result."
        )

    else:
        with st.expander("External catalogue input", expanded=True):
            st.write(
                "Supply one primary object and one or more surrounding objects "
                "as epoch-aligned Cartesian states. This is not a TLE/OMM upload."
            )
            st.download_button(
                "Download CSV template",
                data=_template_csv(),
                file_name="orbit_pulse_sca_catalogue_template.csv",
                mime="text/csv",
            )
            uploaded = st.file_uploader(
                "Upload Cartesian ephemeris CSV",
                type=["csv"],
                key="sca_catalogue_upload",
            )

        if uploaded is None:
            st.warning(
                "No external catalogue supplied. Select the built-in "
                "demonstration to explore SCA without external data."
            )
            return

        try:
            primary_state, surrounding_states, catalogue = _parse_catalogue(
                uploaded
            )
        except Exception as exc:
            st.error(f"Catalogue validation failed: {exc}")
            return

        st.success(
            f"Catalogue validated: 1 primary and "
            f"{len(surrounding_states)} surrounding objects."
        )
        default_delta_v = (0.0, 0.0, 0.0)
        delta_v_widget_scope = "external_catalogue"
        upload_digest = hashlib.sha256(uploaded.getvalue()).hexdigest()
        editor_identity = f"external:{uploaded.name}:{upload_digest}"

    # The primary state is intentionally not part of the editable table.
    editor_token = hashlib.sha256(
        editor_identity.encode("utf-8")
    ).hexdigest()[:16]
    editor_data_key = f"sca_surrounding_data_{editor_token}"
    editor_widget_key = f"sca_surrounding_widget_{editor_token}"
    editor_identity_key = f"sca_surrounding_identity_{editor_token}"

    if st.session_state.get(editor_identity_key) != editor_identity:
        st.session_state.pop(editor_widget_key, None)
        st.session_state[editor_identity_key] = editor_identity
        st.session_state[editor_data_key] = _surrounding_editor_frame(
            surrounding_states
        )

    st.markdown("#### Surrounding-object catalogue")
    st.caption(
        "Edit states, add rows, or delete rows. Untick Include to retain an "
        "object in this catalogue while excluding it from this assessment. "
        "The primary object is protected and cannot be edited here."
    )

    edited_catalogue = st.data_editor(
        st.session_state[editor_data_key],
        key=editor_widget_key,
        num_rows="dynamic",
        hide_index=True,
        use_container_width=True,
        column_config={
            "object_id": st.column_config.TextColumn(
                "Object ID", help="Unique identifier for this surrounding object."
            ),
            "epoch_s": st.column_config.NumberColumn(
                "Epoch (s)", format="%.6f"
            ),
            "x_m": st.column_config.NumberColumn("X (m)", format="%.3f"),
            "y_m": st.column_config.NumberColumn("Y (m)", format="%.3f"),
            "z_m": st.column_config.NumberColumn("Z (m)", format="%.3f"),
            "vx_m_s": st.column_config.NumberColumn(
                "VX (m/s)", format="%.6f"
            ),
            "vy_m_s": st.column_config.NumberColumn(
                "VY (m/s)", format="%.6f"
            ),
            "vz_m_s": st.column_config.NumberColumn(
                "VZ (m/s)", format="%.6f"
            ),
            "frame": st.column_config.TextColumn("Reference frame"),
            "include": st.column_config.CheckboxColumn(
                "Include", default=True,
                help="Included objects are propagated and assessed."
            ),
        },
    )

    try:
        surrounding_states, excluded_object_ids = (
            _states_from_surrounding_editor(primary_state, edited_catalogue)
        )
    except Exception as exc:
        st.error(f"Surrounding catalogue validation failed: {exc}")
        return

    total_object_count = len(surrounding_states) + len(excluded_object_ids)
    count_cols = st.columns(3)
    count_cols[0].metric("Catalogue objects", total_object_count)
    count_cols[1].metric("Included in assessment", len(surrounding_states))
    count_cols[2].metric("Excluded from assessment", len(excluded_object_ids))

    if excluded_object_ids:
        st.caption(
            "Excluded objects retained in catalogue: "
            + ", ".join(excluded_object_ids)
        )

    st.markdown("#### Screening configuration")
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        duration = st.number_input(
            "Screening duration (s)",
            min_value=1.0,
            value=DEMO_DURATION_S,
            step=60.0,
            key="sca_duration",
        )
        screening_radius = st.number_input(
            "Geometric screening radius (m)",
            min_value=1.0,
            value=DEMO_SCREENING_RADIUS_M,
            step=100.0,
            key="sca_radius",
        )

    with col_b:
        burn_offset = st.number_input(
            "Burn time after catalogue epoch (s)",
            min_value=0.0,
            value=0.0,
            step=10.0,
            key="sca_burn_offset",
        )
        sample_interval = st.number_input(
            "Output sample interval (s)",
            min_value=1.0,
            value=DEMO_SAMPLE_INTERVAL_S,
            step=1.0,
            key="sca_sample_interval",
        )

    with col_c:
        integration_step = st.number_input(
            "Maximum RK4 integration step (s)",
            min_value=0.1,
            value=DEMO_INTEGRATION_STEP_S,
            step=0.5,
            key="sca_integration_step",
        )
        st.caption(
            "All demonstration states use a shared epoch of 0 seconds."
            if source_mode == "Built-in demonstration"
            else f"Catalogue epoch: {primary_state.epoch_s:g} s"
        )

    st.markdown("#### Hypothetical RTN impulse on the primary object")
    dv_r_col, dv_t_col, dv_n_col = st.columns(3)

    with dv_r_col:
        delta_r = st.number_input(
            "Radial Delta-v (m/s)",
            value=float(default_delta_v[0]),
            step=0.01,
            format="%.4f",
            key=f"sca_delta_r_{delta_v_widget_scope}",
        )
    with dv_t_col:
        delta_t = st.number_input(
            "Transverse Delta-v (m/s)",
            value=float(default_delta_v[1]),
            step=0.01,
            format="%.4f",
            key=f"sca_delta_t_{delta_v_widget_scope}",
        )
    with dv_n_col:
        delta_n = st.number_input(
            "Normal Delta-v (m/s)",
            value=float(default_delta_v[2]),
            step=0.01,
            format="%.4f",
            key=f"sca_delta_n_{delta_v_widget_scope}",
        )

    epoch = float(primary_state.epoch_s)
    start_epoch = epoch
    end_epoch = start_epoch + float(duration)
    burn_epoch = epoch + float(burn_offset)

    if burn_epoch < start_epoch or burn_epoch > end_epoch:
        st.error("The burn epoch must fall inside the screening interval.")
        return

    config = SCAConfig(
        screening_radius_m=float(screening_radius),
        sample_interval_s=float(sample_interval),
        max_integration_step_s=float(integration_step),
        improvement_tolerance_m=1.0,
    )

    try:
        with st.spinner("Propagating primary and surrounding objects..."):
            result = assess_secondary_conjunctions(
                primary_state=primary_state,
                surrounding_states=surrounding_states,
                screening_start_s=start_epoch,
                screening_end_s=end_epoch,
                burn_epoch_s=burn_epoch,
                delta_v_rtn_m_s=(delta_r, delta_t, delta_n),
                config=config,
            )
    except Exception as exc:
        st.error(f"SCA calculation failed: {exc}")
        return

    st.session_state["sca_last_result"] = result

    if result.status != "ASSESSED":
        st.warning("INSUFFICIENT DATA: no complete assessment was produced.")
        for item in result.limitations:
            st.write(f"- {item}")
        return

    if expected_classification is not None and len(result.encounters) == 1:
        actual = result.encounters[0].classification
        if actual == expected_classification:
            st.caption(
                f"Built-in scenario check: calculated classification "
                f"matches the reference case ({actual})."
            )
        else:
            st.caption(
                f"Customized result: calculated classification is {actual}; "
                f"the reference case was {expected_classification}."
            )

    st.success(
        "Geometric screening completed. This is not a collision-probability assessment."
    )

    counts = pd.Series(
        [item.classification for item in result.encounters],
        dtype="object",
    ).value_counts()

    metric_cols = st.columns(5)
    metric_cols[0].metric("Surrounding objects", result.catalogue_object_count)
    metric_cols[1].metric("New encounters", int(counts.get("NEW", 0)))
    metric_cols[2].metric("Worsened", int(counts.get("WORSENED", 0)))
    metric_cols[3].metric("Improved", int(counts.get("IMPROVED", 0)))
    metric_cols[4].metric("Resolved", int(counts.get("RESOLVED", 0)))

    st.caption(
        f"Propagation: {result.propagation_model} | "
        f"Frame: {result.frame} | "
        f"Applied impulse magnitude: {result.delta_v_m_s:.6f} m/s | "
        f"Screening interval: {start_epoch:g} to {end_epoch:g} s"
    )

    if not result.encounters:
        st.warning("No surrounding objects were assessed.")
        return

    summary = pd.DataFrame(
        [
            {
                "Object ID": item.object_id,
                "Baseline CPA (m)": item.baseline_minimum_separation_m,
                "Baseline CPA epoch (s)": item.baseline_closest_approach_s,
                "Maneuvered CPA (m)": item.maneuvered_minimum_separation_m,
                "Maneuvered CPA epoch (s)": item.maneuvered_closest_approach_s,
                "Change (m)": (
                    item.maneuvered_minimum_separation_m
                    - item.baseline_minimum_separation_m
                ),
                "Classification": item.classification,
                "Baseline inside radius": item.baseline_screened,
                "Maneuvered inside radius": item.maneuvered_screened,
            }
            for item in result.encounters
        ]
    )

    st.subheader("Surrounding environment assessment")
    st.dataframe(
        summary.sort_values("Maneuvered CPA (m)"),
        use_container_width=True,
        hide_index=True,
    )

    selected_id = st.selectbox(
        "Inspect surrounding object",
        options=[item.object_id for item in result.encounters],
        key="sca_selected_object",
    )
    selected = next(
        item for item in result.encounters
        if item.object_id == selected_id
    )

    st.subheader(f"Orbital tracks: {selected_id}")
    st.caption(
        "The Earth-centred view shows propagated absolute positions. "
        "The relative view magnifies the encounter geometry because small "
        "maneuver-induced offsets can be difficult to distinguish at orbital scale."
    )

    st.markdown("#### Orbital scene visibility")
    visibility_cols = st.columns(4)
    with visibility_cols[0]:
        show_baseline = st.checkbox(
            "Primary baseline path", value=True, key="sca_show_baseline"
        )
    with visibility_cols[1]:
        show_maneuvered = st.checkbox(
            "Maneuvered primary path", value=True, key="sca_show_maneuvered"
        )
    with visibility_cols[2]:
        show_surrounding = st.checkbox(
            "Surrounding object paths", value=True, key="sca_show_surrounding"
        )
    with visibility_cols[3]:
        show_cpa = st.checkbox(
            "CPA markers", value=True, key="sca_show_cpa"
        )
    st.caption(
        "These controls change the display only. All catalogue objects "
        "remain included in the SCA assessment."
    )

    earth_tab, relative_tab = st.tabs(
        ["Earth-centred orbital tracks", "Relative encounter geometry"]
    )

    with earth_tab:
        st.plotly_chart(
            _earth_centred_figure(
                result,
                show_baseline=show_baseline,
                show_maneuvered=show_maneuvered,
                show_surrounding=show_surrounding,
                show_cpa=show_cpa,
            ),
            use_container_width=True,
        )
        st.caption(
            "The textured Earth is a visual reference. Orbital tracks are "
            "generated by the configured two-body plus J2 propagation; the "
            "texture does not represent terrain or object-state observations."
        )

    with relative_tab:
        st.plotly_chart(
            _relative_figure(selected, result.sample_times_s),
            use_container_width=True,
        )
        st.caption(
            "Relative coordinates are primary minus surrounding-object position. "
            "The origin marks the surrounding object's position in this relative frame."
        )

    st.subheader("Separation over time")
    st.plotly_chart(
        _separation_figure(result, selected, screening_radius),
        use_container_width=True,
    )

    change = (
        selected.maneuvered_minimum_separation_m
        - selected.baseline_minimum_separation_m
    )
    cpa_cols = st.columns(3)
    cpa_cols[0].metric(
        "Baseline minimum separation",
        f"{selected.baseline_minimum_separation_m:,.2f} m",
    )
    cpa_cols[1].metric(
        "Maneuvered minimum separation",
        f"{selected.maneuvered_minimum_separation_m:,.2f} m",
    )
    cpa_cols[2].metric(
        "Change in separation",
        f"{change:+,.2f} m",
        delta=f"{change:+,.2f} m",
    )

    st.caption(
        f"Baseline CPA estimate at t={selected.baseline_closest_approach_s:.2f} s; "
        f"maneuvered CPA estimate at t={selected.maneuvered_closest_approach_s:.2f} s. "
        "CPA is estimated by linear interpolation between propagated output samples."
    )

    st.subheader("Assessment qualifications")
    st.write(
        f"Covariance available: {result.covariance_available} | "
        f"Collision probability available: {result.collision_probability_available}"
    )
    for limitation in result.limitations:
        st.write(f"- {limitation}")

    st.caption(
        "A geometric screening radius is a configurable distance threshold, "
        "not a hard-body radius, probability threshold, or proof of collision. "
        "A missing or incomplete catalogue cannot establish environmental safety. "
        "Built-in scenarios are illustrative simulations, not operational data."
    )

