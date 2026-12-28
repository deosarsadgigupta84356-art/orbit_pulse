"""MissionGuard 360 — intelligent manoeuvre impact assessment."""

from __future__ import annotations

from pathlib import Path

from html import escape
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.orbital_view import EARTH_TEXTURE, _earth_mesh_data
from src.missionguard import (
    CandidatePath,
    assess_candidate_paths,
    calculate_assessment_cost,
    calculate_ideal_propellant_mass,
    parse_mission_catalogue,
)
from src.secondary_conjunction import (
    CartesianObjectState,
    SCAConfig,
    SUPPORTED_FRAME,
)


EARTH_RADIUS_M = 6_378_137.0
MU_EARTH_M3_S2 = 3.986004418e14
DEFAULT_HORIZON_S = 600.0


def _circular_speed(radius_m):
    return float(np.sqrt(MU_EARTH_M3_S2 / radius_m))


def _demo_catalogue():
    """Deterministic hypothetical states, not operational ephemerides."""
    radius = 7_000_000.0
    speed = _circular_speed(radius)

    rows = [
        {
            "object_id": "PRIMARY-DEMO",
            "role": "PRIMARY",
            "epoch_s": 0.0,
            "x_m": radius,
            "y_m": 0.0,
            "z_m": 0.0,
            "vx_m_s": 0.0,
            "vy_m_s": speed,
            "vz_m_s": 0.0,
            "frame": SUPPORTED_FRAME,
        },
        {
            "object_id": "TARGET-DEMO",
            "role": "TARGET",
            "epoch_s": 0.0,
            "x_m": radius + 1800.0,
            "y_m": -4000.0,
            "z_m": 250.0,
            "vx_m_s": 2.0,
            "vy_m_s": speed + 4.0,
            "vz_m_s": -0.15,
            "frame": SUPPORTED_FRAME,
        },
        {
            "object_id": "DEBRIS-A",
            "role": "SURROUNDING",
            "epoch_s": 0.0,
            "x_m": radius - 1966.6553639214292,
            "y_m": -2657.9924480745367,
            "z_m": -1486.2387051498117,
            "vx_m_s": 6.7223121481130725,
            "vy_m_s": speed + 4.887923613183759,
            "vz_m_s": 3.8759740067396375,
            "frame": SUPPORTED_FRAME,
        },
        {
            "object_id": "DEBRIS-B",
            "role": "SURROUNDING",
            "epoch_s": 0.0,
            "x_m": radius + 2000.0,
            "y_m": 0.0,
            "z_m": 0.0,
            "vx_m_s": -10.0,
            "vy_m_s": speed,
            "vz_m_s": 0.0,
            "frame": SUPPORTED_FRAME,
        },
    ]
    return parse_mission_catalogue(pd.DataFrame(rows))


def _template_csv():
    radius = 7_000_000.0
    speed = _circular_speed(radius)
    frame = pd.DataFrame(
        [
            {
                "object_id": "PRIMARY-01",
                "role": "PRIMARY",
                "epoch_s": 0.0,
                "x_m": radius,
                "y_m": 0.0,
                "z_m": 0.0,
                "vx_m_s": 0.0,
                "vy_m_s": speed,
                "vz_m_s": 0.0,
                "frame": SUPPORTED_FRAME,
            },
            {
                "object_id": "TARGET-01",
                "role": "TARGET",
                "epoch_s": 0.0,
                "x_m": radius + 2000.0,
                "y_m": -3000.0,
                "z_m": 0.0,
                "vx_m_s": 1.0,
                "vy_m_s": speed + 3.0,
                "vz_m_s": 0.0,
                "frame": SUPPORTED_FRAME,
            },
            {
                "object_id": "DEBRIS-01",
                "role": "SURROUNDING",
                "epoch_s": 0.0,
                "x_m": radius + 5000.0,
                "y_m": 1000.0,
                "z_m": 500.0,
                "vx_m_s": -2.0,
                "vy_m_s": speed - 1.0,
                "vz_m_s": 0.0,
                "frame": SUPPORTED_FRAME,
            },
        ]
    )
    return frame.to_csv(index=False).encode("utf-8")


def _earth_figure(
    assessment,
    catalogue,
    show_baseline=True,
    show_target=True,
    show_surrounding=True,
    visible_surrounding=None,
    show_encounters=True,
):
    """Plot propagated primary, target, and selected surrounding-object tracks."""
    figure = go.Figure()
    earth_radius_km = EARTH_RADIUS_M / 1000.0

    try:
        mesh = _earth_mesh_data(str(EARTH_TEXTURE))
        figure.add_trace(
            go.Mesh3d(
                x=np.asarray(mesh[0]) * earth_radius_km,
                y=np.asarray(mesh[1]) * earth_radius_km,
                z=np.asarray(mesh[2]) * earth_radius_km,
                i=mesh[4], j=mesh[5], k=mesh[6],
                vertexcolor=mesh[3], name="Earth", flatshading=False,
                showscale=False, hoverinfo="skip",
                lighting=dict(
                    ambient=0.42,
                    diffuse=0.78,
                    specular=0.32,
                    roughness=0.82,
                    fresnel=0.12,
                ),
                lightposition=dict(x=12000, y=8000, z=14000),
            )
        )
    except (FileNotFoundError, OSError, ValueError, TypeError):
        lat = np.linspace(-np.pi / 2, np.pi / 2, 30)
        lon = np.linspace(0, 2 * np.pi, 56)
        lon_grid, lat_grid = np.meshgrid(lon, lat)
        figure.add_trace(
            go.Surface(
                x=earth_radius_km * np.cos(lat_grid) * np.cos(lon_grid),
                y=earth_radius_km * np.cos(lat_grid) * np.sin(lon_grid),
                z=earth_radius_km * np.sin(lat_grid),
                colorscale=[[0, "#102b46"], [1, "#35617f"]],
                opacity=0.85, showscale=False, name="Earth", hoverinfo="skip",
            )
        )

    primary = assessment.primary_assessment
    baseline = np.asarray(primary.baseline_primary_positions_m, dtype=float) / 1000.0
    maneuvered = np.asarray(primary.maneuvered_primary_positions_m, dtype=float) / 1000.0

    def add_track(positions, name, color, width=4, dash="solid"):
        positions = np.asarray(positions, dtype=float)
        if positions.ndim != 2 or positions.shape[1] != 3 or not len(positions):
            return
        figure.add_trace(
            go.Scatter3d(
                x=positions[:, 0], y=positions[:, 1], z=positions[:, 2],
                mode="lines",
                line={"color": color, "width": width, "dash": dash},
                name=name,
                connectgaps=False,
                hovertemplate=(
                    f"{name}<br>"
                    "ECI X: %{x:.2f} km<br>"
                    "ECI Y: %{y:.2f} km<br>"
                    "ECI Z: %{z:.2f} km"
                    "<extra></extra>"
                ),
            )
        )

    def add_endpoint(position, name, color, symbol):
        position = np.asarray(position, dtype=float)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            return
        figure.add_trace(
            go.Scatter3d(
                x=[position[0]], y=[position[1]], z=[position[2]],
                mode="markers",
                marker=dict(
                    size=7, color=color, symbol=symbol,
                    line=dict(color="#f8fafc", width=1.5),
                ),
                name=name,
                hovertemplate=(
                    f"{name}<br>"
                    "ECI X: %{x:.2f} km<br>"
                    "ECI Y: %{y:.2f} km<br>"
                    "ECI Z: %{z:.2f} km"
                    "<extra></extra>"
                ),
            )
        )

    if show_baseline:
        add_track(baseline, "Primary ? baseline", "#9ca3af", 4, "dash")
        if len(baseline):
            add_endpoint(baseline[-1], "Baseline final position", "#9ca3af", "circle")

    add_track(maneuvered, f"Primary ? {assessment.name}", "#ef4444", 6)
    if len(maneuvered):
        add_endpoint(
            maneuvered[-1],
            f"{assessment.name} final position",
            "#ef4444",
            "diamond",
        )

    if show_target and primary.encounters:
        target_track = np.asarray(primary.encounters[0].surrounding_positions_m, dtype=float) / 1000.0
        add_track(target_track, f"Target ? {catalogue.target.object_id}", "#38bdf8", 5)
        if len(target_track):
            add_endpoint(
                target_track[-1],
                f"Target {catalogue.target.object_id} final position",
                "#38bdf8",
                "circle",
            )

    selected_ids = set(visible_surrounding or ())
    secondary_encounters = assessment.secondary_assessment.encounters

    if show_surrounding:
        for encounter in secondary_encounters:
            if selected_ids and encounter.object_id not in selected_ids:
                continue
            add_track(
                np.asarray(encounter.surrounding_positions_m, dtype=float) / 1000.0,
                f"Surrounding ? {encounter.object_id}",
                "#a78bfa",
                3,
            )

    if show_encounters and show_surrounding:
        for encounter in secondary_encounters:
            if selected_ids and encounter.object_id not in selected_ids:
                continue

            surrounding = np.asarray(encounter.surrounding_positions_m, dtype=float)
            if surrounding.ndim != 2 or surrounding.shape[1] != 3 or not len(surrounding):
                continue

            for label, relative_data, color in (
                ("Baseline sampled CPA", encounter.baseline_relative_positions_m, "#f59e0b"),
                ("Manoeuvred sampled CPA", encounter.maneuvered_relative_positions_m, "#22c55e"),
            ):
                relative = np.asarray(relative_data, dtype=float)
                if relative.ndim != 2 or relative.shape[1] != 3:
                    continue
                if len(relative) != len(surrounding) or not len(relative):
                    continue

                distances = np.linalg.norm(relative, axis=1)
                if not np.all(np.isfinite(distances)):
                    continue

                index = int(np.argmin(distances))
                object_position = surrounding[index] / 1000.0
                primary_position = (surrounding[index] + relative[index]) / 1000.0

                figure.add_trace(
                    go.Scatter3d(
                        x=[object_position[0], primary_position[0]],
                        y=[object_position[1], primary_position[1]],
                        z=[object_position[2], primary_position[2]],
                        mode="lines",
                        line={"color": color, "width": 5, "dash": "dot"},
                        name=f"{label} connector ? {encounter.object_id}",
                        hovertemplate=f"{label}<br>{encounter.object_id}<extra></extra>",
                    )
                )
                figure.add_trace(
                    go.Scatter3d(
                        x=[primary_position[0], object_position[0]],
                        y=[primary_position[1], object_position[1]],
                        z=[primary_position[2], object_position[2]],
                        mode="markers",
                        marker={
                            "size": 8,
                            "color": [color, "#a78bfa"],
                            "symbol": ["diamond", "circle"],
                            "line": {"color": "#f8fafc", "width": 1},
                        },
                        customdata=[
                            distances[index] / 1000.0,
                            distances[index] / 1000.0,
                        ],
                        name=f"{label} markers ? {encounter.object_id}",
                        showlegend=False,
                        hovertemplate=(
                            f"{label}<br>{encounter.object_id}<br>"
                            "Sampled separation: %{customdata:.3f} km"
                            "<extra></extra>"
                        ),
                    )
                )

    figure.update_layout(
        height=570,
        margin=dict(l=0, r=0, t=25, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e5e7eb"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(8,14,24,0.72)",
            bordercolor="#29384a",
            borderwidth=1,
            font=dict(size=11, color="#dbe5f0"),
        ),
        uirevision="missionguard-orbit-scene",
        scene=dict(
            bgcolor="rgba(3,8,18,0.35)",
            aspectmode="data",
            dragmode="orbit",
            camera=dict(
                eye=dict(x=1.65, y=1.65, z=1.10),
                up=dict(x=0, y=0, z=1),
                projection=dict(type="perspective"),
            ),
            xaxis_title="ECI X (km)",
            yaxis_title="ECI Y (km)",
            zaxis_title="ECI Z (km)",
            xaxis=dict(
                showbackground=False, showgrid=True,
                gridcolor="#26364a", zeroline=False,
                showspikes=False, ticks="outside",
                tickfont=dict(size=9, color="#8293a8"),
            ),
            yaxis=dict(
                showbackground=False, showgrid=True,
                gridcolor="#26364a", zeroline=False,
                showspikes=False, ticks="outside",
                tickfont=dict(size=9, color="#8293a8"),
            ),
            zaxis=dict(
                showbackground=False, showgrid=True,
                gridcolor="#26364a", zeroline=False,
                showspikes=False, ticks="outside",
                tickfont=dict(size=9, color="#8293a8"),
            ),
        ),
    )
    return figure

def _candidate_rows(assessments, mass_kg, isp_s):
    rows = []
    for item in assessments:
        primary = item.primary_assessment.encounters[0]
        secondary = item.secondary_assessment

        counts = {
            label: sum(
                encounter.classification == label
                for encounter in secondary.encounters
            )
            for label in ("NEW", "WORSENED", "IMPROVED", "RESOLVED", "UNCHANGED")
        }

        rows.append(
            {
                "Path": item.name,
                "Burn epoch (s)": item.burn_epoch_s,
                "Δv (m/s)": item.delta_v_m_s,
                "Ideal propellant (kg)": calculate_ideal_propellant_mass(
                    mass_kg, item.delta_v_m_s, isp_s
                ),
                "Baseline primary CPA (m)": primary.baseline_minimum_separation_m,
                "Candidate primary CPA (m)": primary.maneuvered_minimum_separation_m,
                "Primary CPA change (m)": (
                    primary.maneuvered_minimum_separation_m
                    - primary.baseline_minimum_separation_m
                ),
                "Secondary status": secondary.status,
                "Secondary objects assessed": len(secondary.encounters),
                "New": counts["NEW"],
                "Worsened": counts["WORSENED"],
                "Improved": counts["IMPROVED"],
                "Resolved": counts["RESOLVED"],
                "Unchanged": counts["UNCHANGED"],
            }
        )
    return pd.DataFrame(rows)


def _build_report(
    catalogue,
    assessments,
    comparison,
    costs,
    assumptions,
    source_label,
    horizon_s,
    config,
    roi_inputs,
):
    report_rows = comparison.to_html(index=False, border=0, float_format=lambda x: f"{x:,.3f}")
    cost_rows = []
    all_costs_priced = True
    for name, values in costs.items():
        candidate_propellant = float(
            comparison.loc[
                comparison["Path"] == name, "Ideal propellant (kg)"
            ].iloc[0]
        )
        unpriced = []
        if candidate_propellant > 1e-12 and assumptions["Fuel price per kg"] <= 0:
            unpriced.append("propellant")
        if assumptions["Analyst hours"] > 0 and assumptions["Analyst hourly rate"] <= 0:
            unpriced.append("analysis")
        if assumptions["Operations hours"] > 0 and assumptions["Operations hourly rate"] <= 0:
            unpriced.append("operations")

        complete = not unpriced
        all_costs_priced = all_costs_priced and complete
        cost_rows.append(
            "<tr>"
            f"<td>{escape(name)}</td>"
            f"<td>{values['fuel_cost']:,.2f}" + ("" if candidate_propellant <= 1e-12 or assumptions["Fuel price per kg"] > 0 else " (not priced)") + "</td>"
            f"<td>{values['analysis_cost']:,.2f}" + ("" if assumptions["Analyst hours"] <= 0 or assumptions["Analyst hourly rate"] > 0 else " (not priced)") + "</td>"
            f"<td>{values['operations_cost']:,.2f}" + ("" if assumptions["Operations hours"] <= 0 or assumptions["Operations hourly rate"] > 0 else " (not priced)") + "</td>"
            f"<td>{f'{values["per_event_cost"]:,.2f}' if complete else 'Incomplete'}</td>"
            f"<td>{f'{values["fleet_scenario_cost"]:,.2f}' if complete else 'Incomplete'}</td>"
            "</tr>"
        )

    limitations = [
        "Input catalogue accuracy, provenance and completeness are not independently verified.",
        "All states must be epoch-aligned in ECI_EARTH_EQUATORIAL; no frame conversion is performed.",
        "Propagation uses two-body Earth gravity plus first-order J2 and fixed-step classical RK4.",
        "Atmospheric drag, third-body gravity, solar radiation pressure, finite burns and execution errors are omitted.",
        "Closest approach is estimated from sampled states with linear interpolation.",
        "No covariance propagation, uncertainty bounds or collision probability (Pc) is calculated.",
        "A lack of screened encounters does not establish that the orbital environment is safe.",
        "Ideal propellant estimates exclude tankage, residuals, thrust losses, finite-burn effects and margins.",
        "Cost values are user-entered scenario estimates, not measured market prices or validated savings.",
        "This prototype is not validated for operational collision-avoidance decisions. Human operators retain authority.",
    ]

    if not all_costs_priced:
        roi_note = (
            "ROI and total cost are not established: one or more applicable cost "
            "components have no user-supplied rate. Components marked not priced "
            "must be configured before interpreting totals."
        )
    elif roi_inputs["loss_exposure"] > 0 and roi_inputs["avoided_probability"] > 0:
        roi_note = (
            f"Illustrative assumed avoided-loss exposure: "
            f"{roi_inputs['loss_exposure']:,.2f}; "
            f"assumed avoided-loss probability: "
            f"{roi_inputs['avoided_probability']:.2%}. "
            "This is a user-defined scenario, not an observed outcome; no observed "
            "savings or validated ROI is implied."
        )
    else:
        roi_note = "ROI is not established because no positive avoided-loss assumptions were supplied."

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>MissionGuard 360 Assessment</title>
<style>
body{{font-family:Arial,sans-serif;background:#0b1018;color:#e5e7eb;padding:32px;line-height:1.5}}
h1,h2{{color:#f87171}} table{{border-collapse:collapse;width:100%;font-size:13px}}
th,td{{border:1px solid #374151;padding:8px;text-align:left}} th{{background:#1f2937}}
small,.muted{{color:#9ca3af}} section{{margin:28px 0}}
</style></head><body>
<h1>MissionGuard 360</h1>
<p>Intelligent Manoeuvre Impact Assessment · Generated assessment</p>
<p class="muted">Scenario source: {escape(source_label)} · Frame: {escape(catalogue.source_frame)}
· Horizon: {horizon_s:,.0f} s · Primary: {escape(catalogue.primary.object_id)}
· Target: {escape(catalogue.target.object_id)}</p>
<section><h2>Candidate comparison</h2>{report_rows}</section>
<section><h2>Cost model</h2>
<p>Currency units are the units entered by the user; no currency conversion is implied.</p>
<table><thead><tr><th>Path</th><th>Fuel</th><th>Analysis</th><th>Operations</th><th>Per event</th><th>Fleet scenario</th></tr></thead>
<tbody>{''.join(cost_rows)}</tbody></table>
<p>{escape(roi_note)}</p></section>
<section><h2>Editable assumptions</h2>
<ul>{''.join(f'<li>{escape(str(k))}: {escape(str(v))}</li>' for k, v in assumptions.items())}</ul>
<p>Screening radius: {config.screening_radius_m:g} m · Sample interval: {config.sample_interval_s:g} s
· Maximum RK4 step: {config.max_integration_step_s:g} s
· Improvement tolerance: {config.improvement_tolerance_m:g} m</p></section>
<section><h2>Safety and engineering limitations</h2><ul>
{''.join(f'<li>{escape(item)}</li>' for item in limitations)}</ul></section>
<footer><small>Advisory prototype only. No autonomous manoeuvre execution. Human operator retains final authority.</small></footer>
</body></html>"""


def render_missionguard_360():
    st.markdown(
        """
        <style>
        .mg-hero{padding:22px 24px;border:1px solid #3f1d26;border-left:4px solid #ef4444;
        border-radius:12px;background:linear-gradient(110deg,#17131a,#101722);margin-bottom:18px}
        .mg-kicker{color:#f87171;font-size:11px;font-weight:700;letter-spacing:2px}
        .mg-hero h1{margin:5px 0 4px;color:#f8fafc;font-size:30px}
        .mg-hero p{margin:0;color:#aeb8c7}
        .mg-section{border-bottom:1px solid #293241;padding:10px 0 4px;margin:18px 0 10px}
        .mg-section h3{margin:0;color:#f8fafc}
        .mg-note{font-size:12px;color:#9ca3af}
        div[data-testid="stMetric"]{background:#111923;border:1px solid #293241;padding:12px;border-radius:10px}
        </style>
        <div class="mg-hero">
          <div class="mg-kicker">ORBIT PULSE / MISSIONGUARD 360</div>
          <h1>Intelligent Manoeuvre Impact Assessment</h1>
          <p>Compare candidate burns against the primary target and the surrounding orbital environment.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "Cartesian scenario analysis · Two-body + J2 propagation · "
        "Geometric screening only · Operator approval required"
    )

    operator_tab, engineering_tab = st.tabs(
        ["MissionGuard 360", "Evidence & Engineering"]
    )

    with operator_tab:

        st.subheader('Interactive Collision Simulation')

        show_sim = st.checkbox('Show interactive collision simulation', key='missionguard_show_simulation')

        if show_sim:

            sim_path = Path(__file__).resolve().parents[1] / 'stimulation.html'

            if sim_path.is_file():

                sim_html = sim_path.read_text(encoding='utf-8', errors='replace')

                st.components.v1.html(sim_html, height=760, scrolling=False)

            else:

                st.error('stimulation.html was not found in the project root.')

        st.markdown(
            '<div class="mg-section"><h3>01 · Mission scenario</h3></div>',
            unsafe_allow_html=True,
        )

        source_mode = st.radio(
            "Scenario input",
            ["Illustrative built-in scenario", "Upload Cartesian catalogue CSV"],
            horizontal=True,
            key="mg_source_mode",
        )

        catalogue = None
        source_label = ""

        if source_mode == "Illustrative built-in scenario":
            catalogue = _demo_catalogue()
            source_label = "Illustrative built-in scenario"
            st.caption(
                "Illustrative hypothetical states for demonstrating the workflow. "
                "They are not real spacecraft ephemerides or historical ESA event states."
            )
        else:
            st.download_button(
                "Download Cartesian CSV template",
                data=_template_csv(),
                file_name="missionguard_cartesian_template.csv",
                mime="text/csv",
                key="mg_template_download",
            )
            uploaded = st.file_uploader(
                "Upload epoch-aligned Cartesian states",
                type=["csv"],
                key="mg_catalogue_upload",
                help=(
                    "Exactly one PRIMARY and one TARGET are required. "
                    "SURROUNDING rows are optional. All objects must share an epoch "
                    "and use ECI_EARTH_EQUATORIAL."
                ),
            )
            if uploaded is not None:
                try:
                    catalogue = parse_mission_catalogue(uploaded)
                    source_label = f"User-supplied CSV: {uploaded.name}"
                except Exception as exc:
                    st.error(f"Catalogue validation failed: {exc}")

        if catalogue is None:
            st.info("Select the built-in scenario or upload a valid Cartesian catalogue to continue.")
        else:
            object_a, object_b, object_c = st.columns(3)
            object_a.metric("Primary spacecraft", catalogue.primary.object_id)
            object_b.metric("Primary target", catalogue.target.object_id)
            object_c.metric("Surrounding objects", len(catalogue.surrounding))

            st.markdown(
                '<div class="mg-section"><h3>02 · Assessment configuration</h3></div>',
                unsafe_allow_html=True,
            )

            config_col, horizon_col = st.columns(2)
            with config_col:
                screening_radius = st.number_input(
                    "Geometric screening radius (m)",
                    min_value=10.0,
                    max_value=100_000.0,
                    value=1_000.0,
                    step=100.0,
                    key="mg_screening_radius",
                )
                sample_interval = st.number_input(
                    "Trajectory sample interval (s)",
                    min_value=1.0,
                    max_value=120.0,
                    value=10.0,
                    step=1.0,
                    key="mg_sample_interval",
                )
            with horizon_col:
                horizon = st.number_input(
                    "Screening horizon from catalogue epoch (s)",
                    min_value=60.0,
                    max_value=7_200.0,
                    value=DEFAULT_HORIZON_S,
                    step=60.0,
                    key="mg_horizon",
                )
                integration_step = st.number_input(
                    "Maximum RK4 integration step (s)",
                    min_value=0.25,
                    max_value=10.0,
                    value=2.0,
                    step=0.25,
                    key="mg_integration_step",
                )

            start_epoch = catalogue.source_epoch_s
            end_epoch = start_epoch + float(horizon)
            st.caption(
                f"Common assessment interval: {start_epoch:,.1f} to {end_epoch:,.1f} s "
                "relative to the catalogue epoch."
            )

            st.markdown(
                '<div class="mg-section"><h3>03 · Candidate manoeuvres</h3></div>',
                unsafe_allow_html=True,
            )
            st.caption(
                "Path A is the no-burn control. Paths B and C are editable hypothetical "
                "impulses applied to the primary spacecraft in its local RTN frame."
            )

            path_b, path_c = st.columns(2)
            with path_b:
                st.markdown("**Path B**")
                burn_b = st.number_input(
                    "Burn epoch · B (s)",
                    min_value=float(start_epoch),
                    max_value=float(end_epoch),
                    value=float(start_epoch + min(60.0, horizon / 4.0)),
                    step=5.0,
                    key="mg_burn_b",
                )
                b_r = st.number_input("Δv radial · B (m/s)", value=0.0, step=0.01, format="%.3f", key="mg_b_r")
                b_t = st.number_input("Δv transverse · B (m/s)", value=0.05, step=0.01, format="%.3f", key="mg_b_t")
                b_n = st.number_input("Δv normal · B (m/s)", value=0.0, step=0.01, format="%.3f", key="mg_b_n")
            with path_c:
                st.markdown("**Path C**")
                burn_c = st.number_input(
                    "Burn epoch · C (s)",
                    min_value=float(start_epoch),
                    max_value=float(end_epoch),
                    value=float(start_epoch + min(120.0, horizon / 2.0)),
                    step=5.0,
                    key="mg_burn_c",
                )
                c_r = st.number_input("Δv radial · C (m/s)", value=0.0, step=0.01, format="%.3f", key="mg_c_r")
                c_t = st.number_input("Δv transverse · C (m/s)", value=-0.05, step=0.01, format="%.3f", key="mg_c_t")
                c_n = st.number_input("Δv normal · C (m/s)", value=0.0, step=0.01, format="%.3f", key="mg_c_n")

            with st.expander("Optional cost and business-case assumptions", expanded=False):
                st.caption(
                    "Optional inputs for propellant, labour, fleet cost and illustrative ROI. "
                    "The assessment can run with the existing default assumptions."
                )
                mass_col, isp_col, fuel_col = st.columns(3)
                with mass_col:
                    initial_mass = st.number_input(
                        "Initial spacecraft mass (kg)",
                        min_value=1.0,
                        value=500.0,
                        step=10.0,
                        key="mg_mass",
                    )
                with isp_col:
                    isp = st.number_input(
                        "Specific impulse (s)",
                        min_value=1.0,
                        value=220.0,
                        step=5.0,
                        key="mg_isp",
                    )
                with fuel_col:
                    fuel_price = st.number_input(
                        "Fuel price per kg (entered currency units)",
                        min_value=0.0,
                        value=0.0,
                        step=10.0,
                        key="mg_fuel_price",
                    )

                cost_a, cost_b = st.columns(2)
                with cost_a:
                    analyst_hours = st.number_input("Analyst hours per event", min_value=0.0, value=4.0, step=0.5, key="mg_analyst_hours")
                    analyst_rate = st.number_input("Analyst rate per hour", min_value=0.0, value=0.0, step=100.0, key="mg_analyst_rate")
                    operations_hours = st.number_input("Operations hours per event", min_value=0.0, value=2.0, step=0.5, key="mg_ops_hours")
                    operations_rate = st.number_input("Operations rate per hour", min_value=0.0, value=0.0, step=100.0, key="mg_ops_rate")
                with cost_b:
                    fleet_count = st.number_input("Fleet spacecraft count", min_value=1, max_value=100_000, value=1, step=1, key="mg_fleet")
                    events_per_spacecraft = st.number_input("Events per spacecraft in scenario", min_value=1, max_value=100_000, value=1, step=1, key="mg_events")
                    loss_exposure = st.number_input(
                        "Assumed loss exposure per event (optional)",
                        min_value=0.0,
                        value=0.0,
                        step=100_000.0,
                        key="mg_loss_exposure",
                    )
                    avoided_probability = st.number_input(
                        "Assumed avoided-loss probability (0–1)",
                        min_value=0.0,
                        max_value=1.0,
                        value=0.0,
                        step=0.01,
                        key="mg_avoided_probability",
                    )

            st.markdown(
                '<div class="mg-section"><h3>05 · Assessment results</h3></div>',
                unsafe_allow_html=True,
            )

            run_assessment = st.button(
                "Run MissionGuard assessment",
                type="primary",
                use_container_width=True,
                key="mg_run_assessment",
            )

            if run_assessment:
                st.session_state["mg_assessment_ready"] = False
                try:
                    config = SCAConfig(
                        screening_radius_m=float(screening_radius),
                        sample_interval_s=float(sample_interval),
                        max_integration_step_s=float(integration_step),
                        improvement_tolerance_m=1.0,
                    )
                    candidates = (
                        CandidatePath("Path A", float(start_epoch), (0.0, 0.0, 0.0)),
                        CandidatePath("Path B", float(burn_b), (float(b_r), float(b_t), float(b_n))),
                        CandidatePath("Path C", float(burn_c), (float(c_r), float(c_t), float(c_n))),
                    )

                    with st.spinner("Propagating baseline and candidate trajectories; screening target and surrounding objects..."):
                        assessments = assess_candidate_paths(
                            catalogue,
                            candidates,
                            screening_start_s=float(start_epoch),
                            screening_end_s=float(end_epoch),
                            config=config,
                        )

                    comparison = _candidate_rows(assessments, float(initial_mass), float(isp))
                    costs = {}
                    for item in assessments:
                        propellant = calculate_ideal_propellant_mass(
                            float(initial_mass), item.delta_v_m_s, float(isp)
                        )
                        costs[item.name] = calculate_assessment_cost(
                            propellant_mass_kg=propellant,
                            fuel_price_per_kg=float(fuel_price),
                            analyst_hours=float(analyst_hours),
                            analyst_rate_per_hour=float(analyst_rate),
                            operations_hours=float(operations_hours),
                            operations_rate_per_hour=float(operations_rate),
                            fleet_count=int(fleet_count),
                            events_per_spacecraft=int(events_per_spacecraft),
                        )

                    st.session_state["mg_result_bundle"] = {
                        "catalogue": catalogue,
                        "assessments": assessments,
                        "comparison": comparison,
                        "costs": costs,
                        "source_label": source_label,
                        "horizon": float(horizon),
                        "config": config,
                        "assumptions": {
                            "Initial mass (kg)": float(initial_mass),
                            "Specific impulse (s)": float(isp),
                            "Fuel price per kg": float(fuel_price),
                            "Analyst hours": float(analyst_hours),
                            "Analyst hourly rate": float(analyst_rate),
                            "Operations hours": float(operations_hours),
                            "Operations hourly rate": float(operations_rate),
                            "Fleet count": int(fleet_count),
                            "Events per spacecraft": int(events_per_spacecraft),
                        },
                        "roi_inputs": {
                            "loss_exposure": float(loss_exposure),
                            "avoided_probability": float(avoided_probability),
                        },
                    }
                    st.session_state["mg_assessment_ready"] = True
                except Exception as exc:
                    st.error(f"MissionGuard assessment could not be completed: {exc}")
                    st.exception(exc)

            bundle = st.session_state.get("mg_result_bundle")
            if st.session_state.get("mg_assessment_ready") and bundle:
                assessments = bundle["assessments"]
                comparison = bundle["comparison"]
                costs = bundle["costs"]

                st.success("Assessment completed for the supplied scenario.")
                st.caption(
                    "Geometric screening results only. No collision probability or "
                    "uncertainty propagation is available in this assessment."
                )

                selected_path = st.selectbox(
                    "Select path for cost breakdown",
                    [item.name for item in assessments],
                    index=1,
                    key="mg_cost_path",
                )

                selected_assessment = next(
                    item for item in assessments if item.name == selected_path
                )
                primary_encounter = selected_assessment.primary_assessment.encounters[0]
                secondary_result = selected_assessment.secondary_assessment

                metric_cols = st.columns(4)
                metric_cols[0].metric("Candidate Δv", f"{selected_assessment.delta_v_m_s:.3f} m/s")
                metric_cols[1].metric(
                    "Primary CPA",
                    f"{primary_encounter.maneuvered_minimum_separation_m:,.1f} m",
                )
                metric_cols[2].metric(
                    "Primary CPA change",
                    f"{primary_encounter.maneuvered_minimum_separation_m - primary_encounter.baseline_minimum_separation_m:+,.1f} m",
                )
                metric_cols[3].metric(
                    "Secondary catalogue",
                    secondary_result.status,
                )

                st.markdown("**Candidate comparison**")
                st.dataframe(
                    comparison.style.format(
                        {
                            "Burn epoch (s)": "{:,.1f}",
                            "Δv (m/s)": "{:.4f}",
                            "Ideal propellant (kg)": "{:.5f}",
                            "Baseline primary CPA (m)": "{:,.2f}",
                            "Candidate primary CPA (m)": "{:,.2f}",
                            "Primary CPA change (m)": "{:+,.2f}",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

                st.markdown(
                    '<div class="mg-section"><h3>06 · 3D trajectory comparison</h3></div>',
                    unsafe_allow_html=True,
                )
                catalogue = bundle["catalogue"]
                surrounding_ids = [state.object_id for state in catalogue.surrounding]
                visibility_cols = st.columns(3)
                with visibility_cols[0]:
                    show_baseline = st.checkbox("Show baseline path", value=True, key="mg_3d_baseline")
                with visibility_cols[1]:
                    show_target = st.checkbox("Show target track", value=True, key="mg_3d_target")
                with visibility_cols[2]:
                    show_surrounding = st.checkbox(
                        f"Show surrounding tracks ({len(surrounding_ids)})",
                        value=True,
                        key="mg_3d_surrounding",
                    )
                show_encounters = st.checkbox(
                    "Show sampled closest-approach connectors",
                    value=True,
                    key="mg_3d_encounter_geometry",
                    disabled=not show_surrounding,
                    help=(
                        "Connects selected surrounding objects to the primary at "
                        "their minimum-separation sampled epochs, for baseline "
                        "and manoeuvred trajectories."
                    ),
                )
                visible_surrounding = st.multiselect(
                    "Surrounding objects to display",
                    options=surrounding_ids,
                    default=surrounding_ids,
                    key="mg_3d_object_filter",
                    disabled=not show_surrounding,
                    help="Filter propagated tracks by catalogue object ID.",
                )
                st.plotly_chart(
                    _earth_figure(
                        selected_assessment,
                        catalogue,
                        show_baseline=show_baseline,
                        show_target=show_target,
                        show_surrounding=show_surrounding,
                        visible_surrounding=visible_surrounding,
                        show_encounters=show_encounters,
                    ),
                    use_container_width=True,
                    config={"displaylogo": False},
                )
                st.caption(
                    "Primary, target and selected surrounding-object tracks are propagated over "
                    "the configured interval. The selected candidate manoeuvres only the primary; "
                    "other objects remain on their unmanoeuvred propagated trajectories."
                )

                st.markdown(
                    '<div class="mg-section"><h3>07 · Safety assessment</h3></div>',
                    unsafe_allow_html=True,
                )
                safety_left, safety_right = st.columns(2)
                with safety_left:
                    st.markdown("**Primary target encounter**")
                    st.metric(
                        "Baseline closest approach",
                        f"{primary_encounter.baseline_minimum_separation_m:,.2f} m",
                    )
                    st.metric(
                        "Candidate closest approach",
                        f"{primary_encounter.maneuvered_minimum_separation_m:,.2f} m",
                    )
                    st.metric(
                        "Candidate closest-approach epoch",
                        f"{primary_encounter.maneuvered_closest_approach_s:,.1f} s",
                    )
                    st.caption(
                        "This is geometric separation, not collision probability."
                    )
                with safety_right:
                    st.markdown("**Secondary conjunction impact**")
                    if secondary_result.status == "INSUFFICIENT_DATA":
                        st.warning(
                            "Insufficient data: no surrounding-object catalogue was supplied. "
                            "No conclusion about secondary encounters can be drawn."
                        )
                    else:
                        st.metric(
                            "Surrounding objects assessed",
                            secondary_result.catalogue_object_count,
                        )
                        classification_labels = (
                            "NEW", "WORSENED", "IMPROVED", "RESOLVED", "UNCHANGED"
                        )
                        classification_counts = {
                            label: sum(
                                encounter.classification == label
                                for encounter in secondary_result.encounters
                            )
                            for label in classification_labels
                        }
                        classification_cols = st.columns(5)
                        for label, column in zip(
                            classification_labels, classification_cols
                        ):
                            column.metric(
                                label.title(), classification_counts[label]
                            )

                        baseline_screened_count = sum(
                            encounter.baseline_screened
                            for encounter in secondary_result.encounters
                        )
                        candidate_screened_count = sum(
                            encounter.maneuvered_screened
                            for encounter in secondary_result.encounters
                        )
                        screening_cols = st.columns(2)
                        screening_cols[0].metric(
                            "Inside radius ? baseline",
                            baseline_screened_count,
                        )
                        screening_cols[1].metric(
                            "Inside radius ? candidate",
                            candidate_screened_count,
                        )
                        st.caption(
                            "Screening radius is a geometric threshold, not a "
                            "collision-probability or safety guarantee."
                        )

                        secondary_rows = [
                            {
                                "Object": encounter.object_id,
                                "Baseline CPA (m)": encounter.baseline_minimum_separation_m,
                                "Candidate CPA (m)": encounter.maneuvered_minimum_separation_m,
                                "Change (m)": (
                                    encounter.maneuvered_minimum_separation_m
                                    - encounter.baseline_minimum_separation_m
                                ),
                                "Classification": encounter.classification,
                                "Inside radius": encounter.maneuvered_screened,
                            }
                            for encounter in secondary_result.encounters
                        ]
                        st.dataframe(
                            pd.DataFrame(secondary_rows).style.format(
                                {
                                    "Baseline CPA (m)": "{:,.2f}",
                                    "Candidate CPA (m)": "{:,.2f}",
                                    "Change (m)": "{:+,.2f}",
                                }
                            ),
                            use_container_width=True,
                            hide_index=True,
                        )

                st.markdown(
                    '<div class="mg-section"><h3>08 · Cost and ROI</h3></div>',
                    unsafe_allow_html=True,
                )
                selected_cost = costs[selected_path]
                selected_propellant = float(
                    comparison.loc[
                        comparison["Path"] == selected_path, "Ideal propellant (kg)"
                    ].iloc[0]
                )
                assumptions = bundle["assumptions"]
                unpriced_components = []
                if selected_propellant > 1e-12 and assumptions["Fuel price per kg"] <= 0:
                    unpriced_components.append("propellant")
                if assumptions["Analyst hours"] > 0 and assumptions["Analyst hourly rate"] <= 0:
                    unpriced_components.append("analysis")
                if assumptions["Operations hours"] > 0 and assumptions["Operations hourly rate"] <= 0:
                    unpriced_components.append("operations")
                cost_complete = not unpriced_components

                cost_metric_cols = st.columns(3)
                cost_metric_cols[0].metric(
                    "Per-event estimate",
                    f"{selected_cost['per_event_cost']:,.2f}" if cost_complete else "Not configured",
                )
                cost_metric_cols[1].metric(
                    "Fleet scenario estimate",
                    f"{selected_cost['fleet_scenario_cost']:,.2f}" if cost_complete else "Not configured",
                )
                cost_metric_cols[2].metric(
                    "Ideal propellant",
                    f"{selected_propellant:.5f} kg",
                )

                if not cost_complete:
                    st.info(
                        "Cost estimate pending. Enter positive rates for: "
                        + ", ".join(unpriced_components)
                        + ". A zero rate is treated as not priced, not as free."
                    )

                cost_chart_left, cost_chart_right = st.columns(2)
                with cost_chart_left:
                    if cost_complete:
                        cost_pie = go.Figure(
                            data=[
                                go.Pie(
                                    labels=["Propellant", "Analysis", "Operations"],
                                    values=[
                                        selected_cost["fuel_cost"],
                                        selected_cost["analysis_cost"],
                                        selected_cost["operations_cost"],
                                    ],
                                    hole=0.58,
                                    textinfo="label+percent",
                                )
                            ]
                        )
                        cost_pie.update_layout(
                            title="Estimated direct cost breakdown",
                            height=340,
                            margin=dict(l=5, r=5, t=45, b=5),
                            paper_bgcolor="rgba(0,0,0,0)",
                            font=dict(color="#e5e7eb"),
                            showlegend=False,
                        )
                        st.plotly_chart(cost_pie, use_container_width=True, config={"displaylogo": False})
                    else:
                        st.caption("Cost breakdown is withheld until all applicable components are priced.")

                with cost_chart_right:
                    cpa_chart = go.Figure()
                    cpa_chart.add_trace(
                        go.Bar(
                            name="Baseline",
                            x=comparison["Path"],
                            y=comparison["Baseline primary CPA (m)"],
                        )
                    )
                    cpa_chart.add_trace(
                        go.Bar(
                            name="Candidate",
                            x=comparison["Path"],
                            y=comparison["Candidate primary CPA (m)"],
                        )
                    )
                    cpa_chart.update_layout(
                        title="Primary geometric closest approach",
                        barmode="group",
                        height=340,
                        margin=dict(l=5, r=5, t=45, b=5),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#e5e7eb"),
                        yaxis_title="Separation (m)",
                    )
                    st.plotly_chart(cpa_chart, use_container_width=True, config={"displaylogo": False})

                roi_inputs = bundle["roi_inputs"]
                if not cost_complete:
                    st.caption(
                        "ROI and break-even are withheld until all applicable cost components "
                        "have user-supplied rates."
                    )
                elif roi_inputs["loss_exposure"] > 0 and roi_inputs["avoided_probability"] > 0:
                    assumed_benefit = (
                        roi_inputs["loss_exposure"] * roi_inputs["avoided_probability"]
                    )
                    net_scenario_value = assumed_benefit - selected_cost["per_event_cost"]
                    roi_percent = (
                        net_scenario_value / selected_cost["per_event_cost"] * 100.0
                        if selected_cost["per_event_cost"] > 0
                        else None
                    )
                    st.info(
                        "Illustrative user-assumption scenario only; not a predicted outcome: "
                        f"assumed avoided-loss value {assumed_benefit:,.2f}; "
                        f"net scenario value {net_scenario_value:,.2f}; "
                        + (
                            f"scenario ROI {roi_percent:,.1f}%."
                            if roi_percent is not None
                            else "ROI percentage is undefined because the assessment cost is zero."
                        )
                    )
                elif roi_inputs["loss_exposure"] > 0:
                    break_even = (
                        selected_cost["per_event_cost"] / roi_inputs["loss_exposure"]
                    )
                    st.caption(
                        f"Break-even avoided-loss probability for this cost assumption: "
                        f"{break_even:.2%}. This is a threshold calculation, not a predicted probability."
                    )
                else:
                    st.caption(
                        "ROI is not established. Supply explicit loss-exposure and avoided-loss "
                        "assumptions to explore a hypothetical business case."
                    )

                st.markdown(
                    '<div class="mg-section"><h3>09 · How MissionGuard works</h3></div>',
                    unsafe_allow_html=True,
                )
                workflow = st.columns(5)
                workflow_steps = [
                    ("01", "Catalogue", "Validate shared epoch, frame and object roles"),
                    ("02", "Propagate", "RK4 with two-body gravity + J2"),
                    ("03", "Compare", "Baseline and candidate primary trajectories"),
                    ("04", "Screen", "Primary target and surrounding objects separately"),
                    ("05", "Report", "Geometry, trade-offs, assumptions and cost estimates"),
                ]
                for column, (number, title, description) in zip(workflow, workflow_steps):
                    with column:
                        st.markdown(
                            f"""
                            <div style="height:150px;padding:12px;border:1px solid #374151;
                            border-top:3px solid #ef4444;border-radius:9px;background:#111923">
                            <div style="font-size:11px;color:#f87171">{number}</div>
                            <b>{title}</b><p style="font-size:12px;color:#aeb8c7">{description}</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                st.markdown(
                    '<div class="mg-section"><h3>10 · Generate assessment report</h3></div>',
                    unsafe_allow_html=True,
                )
                st.caption(
                    "One consolidated HTML report contains the candidate comparison, "
                    "safety results, cost assumptions and engineering limitations."
                )
                report_html = _build_report(
                    bundle["catalogue"],
                    assessments,
                    comparison,
                    costs,
                    bundle["assumptions"],
                    bundle["source_label"],
                    bundle["horizon"],
                    bundle["config"],
                    bundle["roi_inputs"],
                )
                if st.button("Prepare assessment report", key="mg_prepare_report"):
                    st.session_state["mg_report_ready"] = True

                if st.session_state.get("mg_report_ready"):
                    st.download_button(
                        "Download MissionGuard 360 report",
                        data=report_html.encode("utf-8"),
                        file_name="missionguard_360_assessment.html",
                        mime="text/html",
                        key="mg_report_download",
                    )

    with engineering_tab:
        st.markdown("## Evidence & Engineering")
        st.caption(
            "Engineering details for interpreting the operator assessment. "
            "This page does not convert geometric screening into a probability of collision."
        )

        st.markdown("### Live assessment parameters")
        live_bundle = st.session_state.get("mg_result_bundle")
        live_ready = bool(st.session_state.get("mg_assessment_ready")) and bool(live_bundle)

        if live_ready:
            live_catalogue = live_bundle["catalogue"]
            live_assessments = live_bundle["assessments"]
            live_selected_name = st.session_state.get("mg_cost_path")
            live_assessment = next(
                (
                    item for item in live_assessments
                    if item.name == live_selected_name
                ),
                live_assessments[0],
            )
            live_primary = live_catalogue.primary
            live_target = live_catalogue.target
            live_primary_encounter = live_assessment.primary_assessment.encounters[0]
            live_secondary = live_assessment.secondary_assessment
            live_config = live_bundle["config"]

            live_primary_position = np.asarray(live_primary.position_m, dtype=float)
            live_target_position = np.asarray(live_target.position_m, dtype=float)
            live_primary_velocity = np.asarray(live_primary.velocity_m_s, dtype=float)
            live_target_velocity = np.asarray(live_target.velocity_m_s, dtype=float)
            live_relative_position = live_target_position - live_primary_position
            live_relative_velocity = live_target_velocity - live_primary_velocity

            st.caption(
                f"Selected candidate: {live_assessment.name} ? "
                f"Source: {live_bundle['source_label']} ? "
                f"Frame: {live_catalogue.source_frame}"
            )

            def _engineering_metrics(section_title, metrics):
                st.markdown(f"**{section_title}**")
                for start in range(0, len(metrics), 4):
                    metric_columns = st.columns(4)
                    for column, (label, value, help_text) in zip(
                        metric_columns, metrics[start:start + 4]
                    ):
                        column.metric(label, value, help=help_text)

            _engineering_metrics(
                "Catalogue and initial state",
                [
                    ("Catalogue epoch", f"{live_catalogue.source_epoch_s:,.3f} s",
                     "Shared input epoch; not a calendar timestamp."),
                    ("Primary object", live_primary.object_id, "Validated catalogue object ID."),
                    ("Target object", live_target.object_id, "Validated catalogue object ID."),
                    ("Surrounding objects", str(len(live_catalogue.surrounding)),
                     "Objects included in the separate secondary-conjunction assessment."),
                    ("Primary position norm", f"{np.linalg.norm(live_primary_position):,.1f} m",
                     "Magnitude of the primary input position vector."),
                    ("Target position norm", f"{np.linalg.norm(live_target_position):,.1f} m",
                     "Magnitude of the target input position vector."),
                    ("Primary speed", f"{np.linalg.norm(live_primary_velocity):,.3f} m/s",
                     "Magnitude of the primary input velocity vector."),
                    ("Target speed", f"{np.linalg.norm(live_target_velocity):,.3f} m/s",
                     "Magnitude of the target input velocity vector."),
                    ("Initial relative distance", f"{np.linalg.norm(live_relative_position):,.1f} m",
                     "Derived from the two input position vectors; not CPA."),
                    ("Initial relative speed", f"{np.linalg.norm(live_relative_velocity):,.3f} m/s",
                     "Derived from the two input velocity vectors; not CPA relative speed."),
                ],
            )

            live_rtn = live_assessment.delta_v_rtn_m_s
            _engineering_metrics(
                "Selected manoeuvre",
                [
                    ("Burn epoch", f"{live_assessment.burn_epoch_s:,.3f} s",
                     "Epoch at which the impulsive manoeuvre is applied."),
                    ("Radial ?v", f"{live_rtn[0]:+.6f} m/s", "RTN radial component."),
                    ("Along-track ?v", f"{live_rtn[1]:+.6f} m/s", "RTN along-track component."),
                    ("Cross-track ?v", f"{live_rtn[2]:+.6f} m/s", "RTN cross-track component."),
                    ("Total ?v", f"{live_assessment.delta_v_m_s:.6f} m/s",
                     "Magnitude of the selected RTN impulse."),
                ],
            )

            _engineering_metrics(
                "Primary-target propagated assessment",
                [
                    ("Baseline CPA", f"{live_primary_encounter.baseline_minimum_separation_m:,.2f} m",
                     "Engine-estimated baseline minimum separation."),
                    ("Baseline CPA epoch", f"{live_primary_encounter.baseline_closest_approach_s:,.3f} s",
                     "Engine-estimated baseline closest-approach epoch."),
                    ("Candidate CPA", f"{live_primary_encounter.maneuvered_minimum_separation_m:,.2f} m",
                     "Engine-estimated post-manoeuvre minimum separation."),
                    ("Candidate CPA epoch", f"{live_primary_encounter.maneuvered_closest_approach_s:,.3f} s",
                     "Engine-estimated post-manoeuvre closest-approach epoch."),
                    ("Screening radius", f"{live_config.screening_radius_m:,.1f} m",
                     "Configured geometric screening threshold."),
                ],
            )

            _engineering_metrics(
                "Secondary-conjunction assessment",
                [
                    ("SCA status", live_secondary.status,
                     "Status returned by the secondary-conjunction engine."),
                    ("Catalogue object count", str(live_secondary.catalogue_object_count),
                     "Count reported by the secondary assessment."),
                    ("Secondary encounters", str(len(live_secondary.encounters)),
                     "Surrounding-object encounter comparisons returned by the engine."),
                    ("SCA screening start", f"{live_secondary.screening_start_s:,.3f} s",
                     "Start epoch of the secondary screening interval."),
                    ("SCA screening end", f"{live_secondary.screening_end_s:,.3f} s",
                     "End epoch of the secondary screening interval."),
                ],
            )

            st.caption(
                "CPA values are geometric estimates from the configured propagation and "
                "interpolation model. Initial relative values are calculated from the "
                "catalogue input states. No covariance, uncertainty bounds or collision "
                "probability are produced."
            )
        else:
            st.info(
                "Live engineering parameters will appear here after you run a MissionGuard "
                "360 assessment. The existing model documentation remains available below."
            )

        st.markdown("### Data provenance and input contract")
        st.markdown(
            """
            - Built-in scenario: deterministic hypothetical Cartesian states for demonstration.
            - Uploaded scenario: user-supplied CSV; provenance and catalogue completeness are not independently verified.
            - Historical ESA CDM data is not converted into Cartesian initial states for this assessment.
            - Required roles: exactly one `PRIMARY`, exactly one `TARGET`, and zero or more `SURROUNDING`.
            - Required frame: `ECI_EARTH_EQUATORIAL`.
            - Every object must share one epoch. Positions are metres; velocities are metres per second; epochs are seconds.
            - TLE/OMM inputs and automatic frame conversion are not supported.
            """
        )

        st.markdown("### Propagation model")
        st.latex(r"\\ddot{\\mathbf r} = -\\frac{\\mu}{r^3}\\mathbf r + \\mathbf a_{J2}")
        st.markdown(
            """
            Classical fourth-order Runge–Kutta integration propagates each object.
            Earth gravity includes the central two-body term and first-order J2.
            The primary receives a single instantaneous RTN impulse at the selected burn epoch.
            Target and surrounding objects are propagated without manoeuvres.
            """
        )
        st.latex(
            r"\\Delta\\mathbf v_{ECI}="
            r"\\Delta v_R\\hat{\\mathbf R}+"
            r"\\Delta v_T\\hat{\\mathbf T}+"
            r"\\Delta v_N\\hat{\\mathbf N}"
        )

        st.markdown("### Closest-approach geometry")
        st.latex(r"\\rho(t)=\\left\\|\\mathbf r_{primary}(t)-\\mathbf r_{object}(t)\\right\\|")
        st.markdown(
            """
            The engine estimates the minimum separation along sampled trajectory segments
            using linear interpolation. It compares baseline and manoeuvred geometric
            closest approaches over the same screening horizon.
            """
        )

        st.markdown("### Propellant estimate")
        st.latex(
            r"m_p=m_0\\left(1-e^{-\\Delta v/(I_{sp}g_0)}\\right)"
        )
        st.markdown(
            """
            This is the ideal Tsiolkovsky estimate. It does not model tankage, residual
            propellant, thrust losses, finite burn duration, attitude constraints,
            manoeuvre execution error or operational reserves.
            """
        )

        st.markdown("### Cost model")
        st.latex(
            r"C_{event}=m_p c_{fuel}+h_a r_a+h_o r_o"
        )
        st.latex(
            r"C_{fleet}=C_{event}\\times N_{spacecraft}\\times N_{events}"
        )
        st.markdown(
            """
            Cost assumptions are editable and user supplied. The fleet scenario is a
            multiplication of those assumptions, not a measured programme budget.
            ROI is not established unless the user supplies explicit loss-exposure
            and avoided-loss assumptions; those inputs are not model predictions.
            """
        )

        st.markdown("### Safety interpretation")
        st.markdown(
            """
            - Primary target assessment and secondary-object assessment are separate.
            - `NEW`, `WORSENED`, `IMPROVED`, `RESOLVED` and `UNCHANGED` describe geometric
              screening-radius classifications and separation changes.
            - These labels are not collision-probability categories.
            - No covariance propagation, uncertainty bounds or Pc calculation is implemented.
            - No secondary catalogue means insufficient data, not a clear environment.
            - A lack of screened encounters does not prove orbital safety.
            """
        )

        st.markdown("### Validation and limitations")
        st.markdown(
            """
            - Input state accuracy, object identity and catalogue completeness are not independently validated.
            - Two-body + J2 omits drag, third-body gravity and solar radiation pressure.
            - The burn is impulsive; finite thrust, execution dispersion and attitude constraints are omitted.
            - Closest approach is sampled and interpolated, not solved with a high-fidelity event detector.
            - No covariance propagation, uncertainty bounds or collision probability are available.
            - The current prototype is not validated for operational collision-avoidance decisions.
            - Human operators retain final manoeuvre authority; no manoeuvre is executed by this application.
            """
        )

        st.markdown("### Historical ESA evidence boundary")
        st.markdown(
            """
            Historical ESA CDM records support event-level risk-data analysis, but their
            reported relative quantities at TCA are not automatically epoch-aligned ECI
            Cartesian initial states. MissionGuard therefore requires a separate Cartesian
            catalogue for physical trajectory propagation. Historical ESA predictions are
            not presented as proof that a candidate manoeuvre is safe or effective.
            """
        )
