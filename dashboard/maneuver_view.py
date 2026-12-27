"""Independent hypothetical HCW maneuver physics sandbox."""

import numpy as np
import pandas as pd
import streamlit as st

from src.maneuver_advisor import (
    calculate_propellant_mass,
    mean_motion_from_semi_major_axis,
    propagate_hcw_state,
    simulate_impulsive_maneuver,
)


def _build_trajectory(
    tca_state,
    mean_motion,
    burn_time_s,
    burn_epoch_state_after,
    sample_count=81,
):
    """Build baseline and maneuvered separation histories.

    The initial state is defined at reference TCA in the rotating HCW
    frame. The burn is applied at the beginning of the displayed interval.
    """
    times = np.linspace(-burn_time_s, 0.0, sample_count)

    baseline_separation = []
    maneuvered_separation = []

    for elapsed in times:
        baseline_state = propagate_hcw_state(
            tca_state,
            mean_motion,
            elapsed,
        )

        maneuvered_state = propagate_hcw_state(
            burn_epoch_state_after,
            mean_motion,
            elapsed + burn_time_s,
        )

        baseline_separation.append(
            float(np.linalg.norm(baseline_state[:3]))
        )
        maneuvered_separation.append(
            float(np.linalg.norm(maneuvered_state[:3]))
        )

    return pd.DataFrame(
        {
            "Minutes to reference TCA": times / 60.0,
            "Baseline separation (m)": baseline_separation,
            "Maneuvered separation (m)": maneuvered_separation,
        }
    )


def render_maneuver_physics_sandbox():
    """Render an independent, hypothetical HCW maneuver sandbox."""

    st.header("Maneuver Physics Sandbox")
    st.write(
        "Explore how an idealized impulsive velocity change affects "
        "relative separation in a restricted circular-reference HCW model."
    )
    st.caption(
        "Independent hypothetical scenario ? inputs are user-controlled; "
        "no historical ESA event state is automatically used."
    )

    st.subheader("Reference orbit")

    orbit_col, burn_col = st.columns(2)

    with orbit_col:
        semi_major_axis_km = st.number_input(
            "Reference semi-major axis (km)",
            min_value=1000.0,
            max_value=100000.0,
            value=7000.0,
            step=10.0,
            key="maneuver_sandbox_sma_km",
        )

    with burn_col:
        burn_hours = st.number_input(
            "Burn lead time before reference TCA (hours)",
            min_value=0.01,
            max_value=72.0,
            value=6.0,
            step=0.25,
            key="maneuver_sandbox_burn_hours",
        )

    st.subheader("Initial relative state at reference TCA")

    st.caption(
        "Position is in metres; velocity is in metres/second. "
        "These six values use the rotating HCW RTN frame and are "
        "defined at the reference TCA, not at the burn epoch."
    )

    position_cols = st.columns(3)
    position_defaults = (100.0, 200.0, 50.0)
    position_labels = ("x / radial (m)", "y / along-track (m)", "z / normal (m)")
    position_values = []

    for index, column in enumerate(position_cols):
        with column:
            position_values.append(
                st.number_input(
                    position_labels[index],
                    value=position_defaults[index],
                    step=10.0,
                    format="%.4f",
                    key=f"maneuver_sandbox_position_{index}",
                )
            )

    velocity_cols = st.columns(3)
    velocity_defaults = (0.2, -0.1, 0.03)
    velocity_labels = (
        "x-dot / radial (m/s)",
        "y-dot / along-track (m/s)",
        "z-dot / normal (m/s)",
    )
    velocity_values = []

    for index, column in enumerate(velocity_cols):
        with column:
            velocity_values.append(
                st.number_input(
                    velocity_labels[index],
                    value=velocity_defaults[index],
                    step=0.01,
                    format="%.6f",
                    key=f"maneuver_sandbox_velocity_{index}",
                )
            )

    st.subheader("Impulsive maneuver")

    dv_cols = st.columns(3)
    dv_labels = (
        "Radial ?v (m/s)",
        "Along-track ?v (m/s)",
        "Normal ?v (m/s)",
    )
    dv_defaults = (0.0, 0.001, 0.0)
    delta_v_values = []

    for index, column in enumerate(dv_cols):
        with column:
            delta_v_values.append(
                st.number_input(
                    dv_labels[index],
                    value=dv_defaults[index],
                    step=0.0001,
                    format="%.7f",
                    key=f"maneuver_sandbox_dv_{index}",
                )
            )

    mass_col, isp_col = st.columns(2)

    with mass_col:
        initial_mass_kg = st.number_input(
            "Initial spacecraft mass (kg)",
            min_value=0.001,
            max_value=1000000.0,
            value=500.0,
            step=10.0,
            key="maneuver_sandbox_mass",
        )

    with isp_col:
        specific_impulse_s = st.number_input(
            "Engine specific impulse (seconds)",
            min_value=1.0,
            max_value=10000.0,
            value=220.0,
            step=5.0,
            key="maneuver_sandbox_isp",
        )

    st.divider()

    if not st.button(
        "Run maneuver simulation",
        type="primary",
        use_container_width=True,
        key="run_maneuver_sandbox",
    ):
        st.caption(
            "Adjust the scenario inputs and run the simulation to "
            "calculate the trajectory and propellant estimate."
        )
        return

    try:
        semi_major_axis_m = semi_major_axis_km * 1000.0
        burn_time_s = burn_hours * 3600.0

        mean_motion = mean_motion_from_semi_major_axis(
            semi_major_axis_m
        )

        tca_state = np.asarray(
            position_values + velocity_values,
            dtype=np.float64,
        )
        delta_v = np.asarray(delta_v_values, dtype=np.float64)

        result = simulate_impulsive_maneuver(
            tca_hcw_state=tca_state,
            mean_motion_rad_s=mean_motion,
            burn_time_before_tca_s=burn_time_s,
            delta_v_rtn_m_s=delta_v,
        )

        propellant_mass = calculate_propellant_mass(
            delta_v_m_s=result.delta_v_m_s,
            initial_mass_kg=initial_mass_kg,
            specific_impulse_s=specific_impulse_s,
        )

        trajectory = _build_trajectory(
            tca_state=tca_state,
            mean_motion=mean_motion,
            burn_time_s=burn_time_s,
            burn_epoch_state_after=result.burn_epoch_state_after,
        )

    except (ValueError, FloatingPointError, OverflowError) as exc:
        st.error(f"Simulation could not be completed: {exc}")
        return

    st.subheader("Simulation results")

    baseline = result.baseline_separation_at_reference_tca_m
    maneuvered = result.maneuvered_separation_at_reference_tca_m
    separation_change = maneuvered - baseline

    metric_cols = st.columns(3)

    metric_cols[0].metric(
        "Baseline separation at reference TCA",
        f"{baseline:,.3f} m",
    )
    metric_cols[1].metric(
        "Maneuvered separation at reference TCA",
        f"{maneuvered:,.3f} m",
    )
    metric_cols[2].metric(
        "Separation change",
        f"{separation_change:+,.3f} m",
    )

    secondary_cols = st.columns(3)

    secondary_cols[0].metric(
        "Applied ?v magnitude",
        f"{result.delta_v_m_s:.7f} m/s",
    )
    secondary_cols[1].metric(
        "Ideal propellant estimate",
        f"{propellant_mass:.6f} kg",
    )
    secondary_cols[2].metric(
        "Reference mean motion",
        f"{mean_motion:.8f} rad/s",
    )

    st.subheader("Relative separation over time")

    chart_data = trajectory.set_index("Minutes to reference TCA")[
        [
            "Baseline separation (m)",
            "Maneuvered separation (m)",
        ]
    ]

    st.line_chart(chart_data, use_container_width=True)

    st.caption(
        "The maneuvered curve applies the impulse at the beginning "
        "of the displayed interval. Both cases are evaluated at the "
        "same reference TCA epoch."
    )

    with st.expander("Burn-epoch state details"):
        before_col, after_col = st.columns(2)

        with before_col:
            st.markdown("**Before impulse**")
            st.write(
                {
                    "Position (m)": result.burn_epoch_state_before[:3].tolist(),
                    "Rotating-frame velocity (m/s)": (
                        result.burn_epoch_state_before[3:].tolist()
                    ),
                }
            )

        with after_col:
            st.markdown("**After impulse**")
            st.write(
                {
                    "Position (m)": result.burn_epoch_state_after[:3].tolist(),
                    "Rotating-frame velocity (m/s)": (
                        result.burn_epoch_state_after[3:].tolist()
                    ),
                }
            )

    with st.expander("Model assumptions and limitations"):
        st.markdown(
            """
            - Linear Hill-Clohessy-Wiltshire equations are used.
            - The reference orbit is treated as circular.
            - The relative state is supplied in the rotating HCW RTN frame.
            - The impulse is instantaneous and applied to the relative
              velocity of Object 2.
            - The comparison is made at the original reference TCA;
              closest approach is not re-optimized.
            - Finite thrust, attitude dynamics, navigation errors,
              maneuver execution errors and target maneuvers are omitted.
            - Covariance is not propagated through the maneuver.
            - Collision probability is not calculated.
            - The ideal rocket-equation estimate excludes tankage,
              residual propellant, thrust losses and system margins.
            - A larger separation at the reference TCA does not by itself
              establish lower collision probability or operational safety.
            - This sandbox is not flight software or an operational
              maneuver recommendation.
            """
        )
