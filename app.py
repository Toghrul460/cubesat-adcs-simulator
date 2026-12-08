"""Streamlit mission dashboard for the CubeSat ADCS simulator."""

from __future__ import annotations

from base64 import b64encode
from itertools import product
from typing import Sequence

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from numpy.typing import NDArray

from src.comment_ui import show_comments
from src.controller import ControllerConfig, ControlMode
from src.dynamics import cube_sat
from src.exports import mission_telemetry_csv, monte_carlo_summary_csv
from src.math_utils import quaternion_to_dcm
from src.scenarios import CUSTOM_SCENARIO, FAULT_DEMO_CONFIG, FAULT_SCENARIO, ISS_SCENARIO, MISSION_SCENARIOS
from src.simulator import (
    POINTING_LIMIT_DEG,
    MonteCarloResult,
    ReferenceFrame,
    SimulationConfig,
    SimulationResult,
    run_monte_carlo,
    run_simulation,
)


FloatArray = NDArray[np.float64]
MODE_LABELS = {
    ControlMode.BDOT: "B-Dot Detumble",
    ControlMode.POINTING: "3-Axis Reaction Wheel Pointing",
    ControlMode.FAULT_RECOVERY: "Single-Wheel Fault Tolerance",
}
REFERENCE_LABELS: dict[ReferenceFrame, str] = {
    "nadir": "Nadir-relative", "inertial": "Inertial", "sun": "Sun-relative",
}
COLORS = ("#67e8f9", "#a79bfa", "#72e4ae", "#ffb86b")
INK = "#ecf2ff"
MUTED = "#a5b6cf"
PANEL = "#101a2b"
GRID = "#273a52"
FAULT = "#fb8291"
CHART_CONFIG = {"displaylogo": False, "responsive": True}

_ARCHITECTURE_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="adcs-diagram-title" aria-describedby="adcs-diagram-desc"
     viewBox="0 0 1098 137">
  <title id="adcs-diagram-title">Closed-loop attitude determination and control</title>
  <desc id="adcs-diagram-desc">RK4 advances true quaternion dynamics. The noisy star tracker and gyro
  feed the MEKF attitude estimate. The PD and LQR controller commands the four-wheel pyramid and
  magnetorquer unloading. Their torques feed back into the true dynamics.</desc>
  <defs>
    <marker id="adcs-arrow" viewBox="0 0 8 8" refX="7" refY="4"
            markerWidth="7" markerHeight="7" orient="auto">
      <path d="M0 0L8 4L0 8Z" fill="#67e8f9"/>
    </marker>
  </defs>
  <g fill="#14233a" stroke="#45617e" stroke-width="1.5">
    <rect x="1" y="5" width="192" height="78" rx="10"/>
    <rect x="227" y="5" width="192" height="78" rx="10"/>
    <rect x="453" y="5" width="192" height="78" rx="10"/>
    <rect x="679" y="5" width="192" height="78" rx="10"/>
    <rect x="905" y="5" width="192" height="78" rx="10"/>
  </g>
  <g fill="none" stroke="#67e8f9" stroke-width="1.8" marker-end="url(#adcs-arrow)">
    <path d="M199 44H221"/><path d="M425 44H447"/>
    <path d="M651 44H673"/><path d="M877 44H899"/>
    <path d="M1001 87V104Q1001 112 993 112H105Q97 112 97 104V87" stroke-dasharray="5 4"/>
  </g>
  <g fill="#ecf2ff" text-anchor="middle" font-family="system-ui, sans-serif" font-size="15" font-weight="600">
    <text x="97" y="29">True 6-DOF<tspan x="97" dy="19">Quaternion Dynamics</tspan><tspan x="97" dy="19">(RK4)</tspan></text>
    <text x="323" y="39">Noisy Star Tracker<tspan x="323" dy="19">&amp; Gyro Sensors</tspan></text>
    <text x="549" y="39">MEKF<tspan x="549" dy="19">State Estimator</tspan></text>
    <text x="775" y="29">PD / LQR Controller<tspan x="775" dy="19">+ Magnetorquer</tspan><tspan x="775" dy="19">Unloading</tspan></text>
    <text x="1001" y="39">4-Wheel Reaction<tspan x="1001" dy="19">Wheel Pyramid</tspan></text>
  </g>
  <text x="549" y="132" fill="#a5b6cf" text-anchor="middle" font-family="system-ui, sans-serif" font-size="13">
    Actuator torques feed back into the dynamics
  </text>
</svg>
"""
# The HTML sanitizer allows an image data URI and removes bare SVG elements.
_ARCHITECTURE_SVG_DATA = b64encode(_ARCHITECTURE_SVG.encode("utf-8")).decode("ascii")

_ARCHITECTURE_HTML = f"""
<div style="overflow-x:auto" tabindex="0" aria-label="Scrollable ADCS architecture diagram">
  <img src="data:image/svg+xml;base64,{_ARCHITECTURE_SVG_DATA}"
       style="display:block;width:100%;min-width:710px;height:auto"
       alt="Closed-loop ADCS. RK4 dynamics feed noisy star tracker and gyro measurements to the MEKF.
       The PD/LQR controller drives four reaction wheels and magnetorquer unloading, returning torque to the dynamics.">
</div>
"""

_DASHBOARD_STYLE = """
<style>
    :root {
        color-scheme: dark;
        --mission-text: #ecf2ff;
        --mission-muted: #a5b6cf;
        --mission-border: #273a52;
        --mission-panel: #101a2b;
    }
    [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        color: var(--mission-text);
        background: radial-gradient(ellipse at 72% 0%, #172947 0, #0a1323 55%);
    }
    [data-testid="stHeader"] {background: #0a1323; color: var(--mission-muted);}
    [data-testid="stSidebar"] {
        background: #0d1829;
        border-right: 1px solid var(--mission-border);
    }
    [data-testid="stMainBlockContainer"] {max-width: 1580px; padding-top: 2.4rem;}
    [data-testid="stSidebarContent"] h2 {font-size: 1.23rem; letter-spacing: -.02em;}
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap: .7rem;}
    [data-testid="stSidebar"] :is(h2, label, p),
    [data-testid="stAppViewContainer"] :is(h1, h2, h3, label, p),
    [data-testid="stAppViewContainer"] [data-testid="stMetricValue"] {
        color: var(--mission-text);
    }
    [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] p {
        color: var(--mission-muted);
    }
    [data-testid="stAppViewContainer"] h1 {
        font-size: clamp(2rem, 4vw, 3.4rem);
        letter-spacing: -.06em;
        line-height: 1.04;
        padding-bottom: .2rem;
    }
    [data-testid="stAppViewContainer"] h3 {font-size: 1.2rem; letter-spacing: -.02em;}
    [data-testid="stMetric"] {
        min-height: 5.4rem;
        padding: .9rem 1rem;
        background: linear-gradient(150deg, #16243b, #111c30);
        border-radius: 12px;
        border: 1px solid var(--mission-border);
    }
    [data-testid="stMetricLabel"] p {color: var(--mission-muted) !important;}
    [data-testid="stMetricValue"] {
        font-size: clamp(1rem, 2.05vw, 1.78rem);
        font-variant-numeric: tabular-nums;
        letter-spacing: -.045em;
    }
    [data-testid="stAppViewContainer"] [role="tab"] {color: var(--mission-muted);}
    [data-testid="stAppViewContainer"] [role="tab"][aria-selected="true"] {
        color: #67e8f9;
        border-bottom: 2px solid #67e8f9;
    }
    [data-testid="stAppViewContainer"] [data-testid="stForm"] {
        border-color: var(--mission-border);
    }
    [data-testid="stSidebar"] [data-baseweb="select"] > div,
    [data-testid="stSidebar"] [data-baseweb="input"],
    [data-testid="stSidebar"] [data-baseweb="base-input"],
    [data-testid="stSidebar"] [data-testid="stSelectbox"] div:has(> input[role="combobox"]),
    [data-testid="stSidebar"] [data-testid="stNumberInputContainer"],
    [data-testid="stSidebar"] [data-testid="stNumberInput"] button,
    [data-testid="stSelectboxVirtualDropdown"],
    [data-baseweb="popover"] [role="listbox"] {
        background: #16243b !important;
        color: var(--mission-text) !important;
        border-color: var(--mission-border) !important;
    }
    [data-testid="stSidebar"] :is(input, svg),
    [data-testid="stSelectboxVirtualDropdown"] [role="option"],
    [data-baseweb="popover"] [role="option"] {
        color: var(--mission-text) !important;
    }
    [data-testid="stSidebar"] :is([data-testid="stNumberInputField"], input[role="combobox"]) {
        background: transparent !important;
    }
    [data-testid="stSelectboxVirtualDropdown"] [role="option"]:is(:hover, [aria-selected="true"]),
    [data-baseweb="popover"] [role="option"]:is(:hover, [aria-selected="true"]) {
        background: #223754 !important;
    }
    [data-testid="stSidebar"] div:has(> input[role="combobox"]:focus-visible),
    [data-testid="stSidebar"] [data-testid="stNumberInputContainer"]:focus-within {
        box-shadow: 0 0 0 1px #67e8f9;
    }
    [data-testid="stAppViewContainer"] button[kind="primaryFormSubmit"],
    [data-testid="stAppViewContainer"] button[kind="primary"] {
        background: #67e8f9;
        border-color: #67e8f9;
        color: #0a1323;
    }
    [data-testid="stAppViewContainer"] button[kind="primaryFormSubmit"] p,
    [data-testid="stAppViewContainer"] button[kind="primary"] p {color: #0a1323;}
    [data-testid="stAppViewContainer"] button:focus-visible {
        outline: 2px solid #67e8f9;
        outline-offset: 2px;
    }
    @media (max-width: 800px) {
        [data-testid="stMainBlockContainer"] {padding-top: 2rem;}
        [data-testid="stMetric"] {padding: .65rem .7rem;}
    }
</style>
"""


def _set_mission_widgets(config: SimulationConfig) -> None:
    """Set editable mission widgets before Streamlit renders the form."""
    wx, wy, wz = config.initial_rates_deg_s
    roll, pitch, yaw = config.target_angles_deg
    st.session_state.update({
        "mission_mode": config.mode,
        "mission_form_factor": config.form_factor,
        "mission_wx": wx, "mission_wy": wy, "mission_wz": wz,
        "mission_reference": config.reference_frame,
        "mission_roll": roll, "mission_pitch": pitch, "mission_yaw": yaw,
        "mission_duration": int(config.duration_s),
        "mission_noise": config.sensor_noise,
        "mission_disturbances": config.include_disturbances,
        "mission_unloading": config.controller.enable_momentum_unloading,
        "mission_failure": config.inject_wheel_failure,
    })


def _apply_mission_preset() -> None:
    """Populate the form when the preset selector changes."""
    _set_mission_widgets(MISSION_SCENARIOS[st.session_state["mission_scenario"]])


def _queue_fault_demo() -> None:
    """Select the fault preset and request a run before the sidebar renders."""
    st.session_state["mission_scenario"] = FAULT_SCENARIO
    _set_mission_widgets(FAULT_DEMO_CONFIG)
    st.session_state["run_fault_demo"] = True


def _change_control_mode() -> None:
    """Restore mode-specific time and rate defaults for manual setups."""
    mode_defaults = {
        ControlMode.BDOT: ISS_SCENARIO,
        ControlMode.POINTING: CUSTOM_SCENARIO,
        ControlMode.FAULT_RECOVERY: FAULT_SCENARIO,
    }
    defaults = MISSION_SCENARIOS[mode_defaults[st.session_state["mission_mode"]]]
    wx, wy, wz = defaults.initial_rates_deg_s
    st.session_state.update({
        "mission_scenario": CUSTOM_SCENARIO,
        "mission_wx": wx, "mission_wy": wy, "mission_wz": wz,
        "mission_duration": int(defaults.duration_s),
        "mission_unloading": defaults.controller.enable_momentum_unloading,
        "mission_failure": defaults.inject_wheel_failure,
    })


def _mission_controls() -> tuple[SimulationConfig, bool]:
    """Collect a simulation configuration and the form submission state."""
    with st.sidebar:
        st.header("Mission controls")
        if "mission_mode" not in st.session_state:
            _set_mission_widgets(MISSION_SCENARIOS[CUSTOM_SCENARIO])
        st.selectbox(
            "Mission Scenario Preset", tuple(MISSION_SCENARIOS),
            key="mission_scenario", on_change=_apply_mission_preset,
            help="A preset fills the editable controls. Select Run simulation to apply them.",
        )
        mode = st.selectbox(
            "Control mode", tuple(MODE_LABELS), format_func=MODE_LABELS.__getitem__,
            key="mission_mode", on_change=_change_control_mode,
        )
        detumble = mode is ControlMode.BDOT
        forced_failure = mode is ControlMode.FAULT_RECOVERY
        with st.form("mission-setup", border=False):
            form_factor = st.selectbox("CubeSat form factor", ("1U", "3U", "6U"), key="mission_form_factor")
            st.markdown("**Initial body rates (°/s)**")
            wx = st.slider("Roll rate ωₓ", -30.0, 30.0, step=0.5, key="mission_wx")
            wy = st.slider("Pitch rate ωᵧ", -30.0, 30.0, step=0.5, key="mission_wy")
            wz = st.slider("Yaw rate ω_z", -30.0, 30.0, step=0.5, key="mission_wz")
            reference = st.selectbox(
                "Target reference",
                tuple(REFERENCE_LABELS),
                format_func=REFERENCE_LABELS.__getitem__,
                key="mission_reference",
                help="At zero offset, body +Z points toward Earth in Nadir-relative mode and toward the Sun in Sun-relative mode.",
            )
            st.markdown("**Target attitude (°)**")
            roll_col, pitch_col, yaw_col = st.columns(3)
            roll = roll_col.number_input("Roll", -180.0, 180.0, step=5.0, key="mission_roll")
            pitch = pitch_col.number_input("Pitch", -180.0, 180.0, step=5.0, key="mission_pitch")
            yaw = yaw_col.number_input("Yaw", -180.0, 180.0, step=5.0, key="mission_yaw")
            duration = st.number_input(
                "Simulation duration (s)",
                10,
                18000 if detumble else 3600,
                step=10,
                key="mission_duration",
            )
            noise = st.toggle("Sensor noise", key="mission_noise")
            disturbances = st.toggle(
                "Enable LEO Environmental Disturbances (500 km)", key="mission_disturbances",
                help="Apply gravity-gradient, residual magnetic dipole, and aerodynamic loads.",
            )
            unloading = st.toggle(
                "Enable Magnetorquer Momentum Unloading", key="mission_unloading", disabled=detumble,
                help="Use the magnetic coils to unload reaction-wheel momentum. B-dot uses the coils for detumbling.",
            )
            inject_failure = st.checkbox(
                "Inject Wheel #1 Failure at t = T/2",
                disabled=detumble or forced_failure,
                key="mission_failure",
                help="Single-wheel mode always injects the fault. Pointing mode enables optional injection.",
            )
            submitted = st.form_submit_button("Run simulation", type="primary", width="stretch")
    config = SimulationConfig(
        form_factor=form_factor,
        mode=mode,
        initial_rates_deg_s=(wx, wy, wz),
        target_angles_deg=(roll, pitch, yaw),
        reference_frame=reference,
        duration_s=float(duration),
        sensor_noise=noise,
        inject_wheel_failure=forced_failure or (inject_failure and not detumble),
        dt_s=0.5 if detumble else 0.25,
        include_disturbances=disturbances,
        controller=ControllerConfig(enable_momentum_unloading=unloading and not detumble),
    )
    return config, submitted


def _show_metrics(result: SimulationResult) -> None:
    """Display the final-state and run-level telemetry metrics."""
    metrics = result.metrics
    settling = "Unsettled" if metrics.settling_time_s is None else f"{metrics.settling_time_s:.1f} s"
    fault = "No fault"
    if result.failure_time_s is not None:
        fault = "Recovered" if metrics.fault_recovered else "Unsettled"

    final_error, settle_time, wheel_speed, estimator_error, fault_status = st.columns(5)
    final_error.metric("Final pointing error", f"{metrics.final_pointing_error_deg:.3f}°")
    signal = (
        "body-rate magnitude below 0.5°/s"
        if result.config.mode is ControlMode.BDOT
        else "pointing error below 0.5°"
    )
    settle_time.metric(
        "Settling time",
        settling,
        help=f"Start of the final in-band interval with {signal} held for at least 5 seconds.",
    )
    wheel_speed.metric("Peak wheel speed", f"{metrics.peak_wheel_rpm:,.0f} RPM")
    estimator_error.metric("MEKF estimation error", f"{result.estimation_error_deg[-1]:.3f}°")
    fault_status.metric("Fault recovery status", fault)


def _show_reviewer_quick_start(result: SimulationResult, demo_active: bool) -> None:
    """Explain the demonstrated feedback loop and show the measured RMS outcome."""
    with st.container(border=True):
        st.subheader("System Architecture & Quick-Start", anchor=False)
        st.html(_ARCHITECTURE_HTML)
        with st.container(horizontal=True, vertical_alignment="center"):
            st.button(
                "Run Fault-Recovery Benchmark Demo", key="fault-demo", type="primary",
                icon=":material/play_arrow:", on_click=_queue_fault_demo,
            )
            if demo_active:
                rms = result.metrics.steady_state_error_deg
                passed = rms < POINTING_LIMIT_DEG
                st.badge(
                    f"{rms:.3f}° RMS pointing · target < {POINTING_LIMIT_DEG:g}°",
                    color="green" if passed else "orange",
                    icon=":material/check:" if passed else ":material/flag:",
                )
        st.caption("The 30 s demo uses a simulated star tracker and LEO disturbances. RW1 fails at 15 s. Play the slew below.")


def _arrow_points(direction: FloatArray, length: float) -> FloatArray:
    """Return a vector line and two arrowhead wings in Cartesian coordinates."""
    direction = direction / np.linalg.norm(direction)
    tip = length * direction
    reference = np.eye(3)[int(np.argmin(np.abs(direction)))]
    wing_axis = np.cross(direction, reference)
    wing_axis /= np.linalg.norm(wing_axis)
    back = 0.84 * tip
    wing = 0.075 * length * wing_axis
    return np.stack([np.zeros(3), tip, back + wing, tip, back - wing])


def _attitude_geometry(result: SimulationResult, index: int, dimensions: FloatArray) -> list[FloatArray]:
    """Return the prism edges, body axes, target and field in ECI coordinates."""
    body_to_inertial = quaternion_to_dcm(result.attitudes[index])
    corners = np.array(list(product((-1.0, 1.0), repeat=3))) * dimensions / 2.0
    corners = corners @ body_to_inertial.T
    edges: list[FloatArray] = []
    for corner in range(8):
        for mask in (1, 2, 4):
            neighbor = corner ^ mask
            if corner < neighbor:
                edges.extend((corners[corner], corners[neighbor], np.full(3, np.nan)))
    scale = float(np.max(dimensions))
    axes = [_arrow_points(axis, 0.78 * scale) for axis in body_to_inertial.T]
    target = quaternion_to_dcm(result.target_attitudes[index])[:, 2]
    magnetic_field = result.magnetic_fields[index]
    return [
        np.stack(edges),
        *axes,
        _arrow_points(target, 1.03 * scale),
        _arrow_points(magnetic_field, 0.97 * scale),
    ]


def _geometry_trace(points: FloatArray, name: str, color: str, width: int, dash: str) -> go.Scatter3d:
    """Build a named trace for an inertial-frame geometric element."""
    x, y, z = points.T
    return go.Scatter3d(
        x=x,
        y=y,
        z=z,
        name=name,
        mode="lines",
        line={"color": color, "width": width, "dash": dash},
        hovertemplate=f"{name}<extra></extra>",
    )


def attitude_figure(result: SimulationResult, form_factor: str) -> go.Figure:
    """Build the interactive, fixed-scale 3D attitude playback and time scrubber."""
    dimensions = np.asarray(cube_sat(form_factor).dimensions, dtype=float)
    times = result.times_s
    indices = np.unique(np.linspace(0, times.size - 1, min(times.size, 110), dtype=int))
    if result.failure_time_s is not None:
        failure_index = min(int(np.searchsorted(times, result.failure_time_s)), times.size - 1)
        indices = np.union1d(indices, [failure_index])

    labels = ("CubeSat", "Xᵦ", "Yᵦ", "Zᵦ", "Target boresight", "Earth magnetic field")
    colors = (INK, COLORS[3], COLORS[2], COLORS[0], COLORS[1], "#f5df81")
    dashes = ("solid", "solid", "solid", "solid", "dash", "dot")
    initial = _attitude_geometry(result, 0, dimensions)
    traces = [
        _geometry_trace(points, name, color, 5, dash)
        for points, name, color, dash in zip(initial, labels, colors, dashes, strict=True)
    ]

    frames: list[go.Frame] = []
    for index in indices:
        geometry = _attitude_geometry(result, int(index), dimensions)
        frame_data = [go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2]) for points in geometry]
        frames.append(go.Frame(name=str(index), data=frame_data, traces=list(range(len(traces)))))

    limit = 1.13 * float(np.max(dimensions))
    axis = {
        "range": [-limit, limit],
        "backgroundcolor": "#121f33",
        "gridcolor": GRID,
        "zerolinecolor": "#415774",
        "showbackground": True,
        "showticklabels": False,
        "showspikes": False,
    }
    figure = go.Figure(data=traces, frames=frames)
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor=PANEL,
        font={"color": MUTED, "size": 12},
        height=490,
        margin={"l": 12, "r": 12, "t": 22, "b": 56},
        uirevision="attitude-camera",
        scene={
            "aspectmode": "cube",
            "xaxis": {**axis, "title": "Xᵢ"},
            "yaxis": {**axis, "title": "Yᵢ"},
            "zaxis": {**axis, "title": "Zᵢ"},
            "domain": {"y": [0.12, 1.0]},
            "camera": {"eye": {"x": 1.15, "y": -1.27, "z": 0.84}},
        },
        legend={"orientation": "h", "x": 0.02, "y": 1.01, "yanchor": "bottom"},
        sliders=[{
            "active": 0,
            "x": 0.04,
            "len": 0.92,
            "y": 0.12,
            "pad": {"t": 4, "b": 20},
            "currentvalue": {"prefix": "Time  ", "font": {"color": INK}},
            "font": {"color": MUTED, "size": 11},
            "bgcolor": "#172740",
            "activebgcolor": COLORS[0],
            "ticklen": 3,
            "minorticklen": 0,
            "steps": [
                {
                    "method": "animate",
                    "label": f"{times[index]:.2f} s",
                    "args": [[str(index)], {
                        "mode": "immediate",
                        "frame": {"duration": 0, "redraw": True},
                        "transition": {"duration": 0},
                    }],
                }
                for index in indices
            ],
        }],
        updatemenus=[{
            "type": "buttons",
            "direction": "right",
            "showactive": False,
            "x": 0.04,
            "y": -0.065,
            "xanchor": "left",
            "yanchor": "top",
            "pad": {"r": 6, "t": 4},
            "bgcolor": "#192c45",
            "bordercolor": GRID,
            "font": {"color": INK},
            "buttons": [
                {"label": "▶ Play", "method": "animate", "args": [None, {
                    "fromcurrent": True, "mode": "immediate", "frame": {"duration": 80, "redraw": True},
                    "transition": {"duration": 0},
                }]},
                {"label": "Ⅱ Pause", "method": "animate", "args": [[None], {
                    "mode": "immediate", "frame": {"duration": 0, "redraw": False}, "transition": {"duration": 0},
                }]},
            ],
        }],
    )
    return figure


def _series_chart(y_label: str, height: int = 300, x_label: str = "Time (s)") -> go.Figure:
    """Create a themed chart with consistent telemetry axes and hover behavior."""
    figure = go.Figure()
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font={"color": MUTED, "size": 12},
        margin={"l": 16, "r": 20, "t": 30, "b": 14},
        height=height,
        hovermode="x unified",
        xaxis={"title": x_label, "automargin": True, "gridcolor": GRID, "zeroline": False},
        yaxis={"title": y_label, "automargin": True, "gridcolor": GRID, "zerolinecolor": GRID},
        legend={"orientation": "h", "x": 0.0, "y": 1.03, "yanchor": "bottom"},
    )
    return figure


def _line(
    name: str,
    times: FloatArray,
    values: FloatArray,
    color: str,
    *,
    dash: str = "solid",
    display: str = ".3f",
) -> go.Scatter:
    """Create an SVG telemetry line with a consistent time and value format."""
    return go.Scatter(
        name=name,
        x=times,
        y=values,
        mode="lines",
        line={"color": color, "width": 2, "dash": dash},
        hovertemplate=f"%{{y:{display}}}",
    )


def _series_indices(result: SimulationResult) -> NDArray[np.intp]:
    """Thin long runs for plotting while preserving events and signal extrema."""
    size = result.times_s.size
    indices = np.linspace(0, size - 1, min(size, 2600), dtype=np.intp)
    if size <= 2600:
        return indices
    signals = np.column_stack((
        result.pointing_error_deg,
        result.estimation_error_deg,
        result.body_rates_rad_s,
        result.wheel_rpm,
        np.linalg.norm(result.control_torques_nm, axis=1),
        np.linalg.norm(result.disturbance_torques_nm, axis=1),
    ))
    peaks = np.concatenate((np.argmin(signals, axis=0), np.argmax(signals, axis=0)))
    return np.union1d(indices, peaks)


def _mark_fault(figure: go.Figure, time: float) -> None:
    """Annotate the wheel failure on a time series."""
    figure.add_vline(x=time, line={"color": FAULT, "width": 1.4, "dash": "dot"})
    figure.add_annotation(
        x=time,
        y=1,
        yref="paper",
        yanchor="bottom",
        xanchor="center",
        text="RW1 failure",
        font={"color": FAULT, "size": 11},
        showarrow=False,
    )


def error_figure(result: SimulationResult, logarithmic: bool) -> go.Figure:
    """Plot truth-to-target and truth-to-estimate attitude errors."""
    idx = _series_indices(result)
    figure = _series_chart("Angle error (°)", height=429)
    for name, series, color in (
        ("Pointing error", result.pointing_error_deg, COLORS[0]),
        ("MEKF estimation error", result.estimation_error_deg, COLORS[1]),
    ):
        values = series[idx]
        if logarithmic:
            values = np.where(values > 0.0, values, np.nan)
        figure.add_trace(_line(name, result.times_s[idx], values, color))
    if logarithmic:
        figure.update_yaxes(type="log")
    return figure


def rates_figure(result: SimulationResult) -> go.Figure:
    """Plot signed angular velocities about all three body axes."""
    idx = _series_indices(result)
    figure = _series_chart("Body rate (°/s)")
    rates = np.rad2deg(result.body_rates_rad_s[idx]).T
    for axis, values, color in zip(("ωₓ", "ωᵧ", "ω_z"), rates, COLORS[:3], strict=True):
        figure.add_trace(_line(axis, result.times_s[idx], values, color))
    return figure


def wheels_figure(result: SimulationResult) -> go.Figure:
    """Plot actual wheel speeds and switch a failed motor to a dashed coast trace."""
    idx = _series_indices(result)
    figure = _series_chart("Wheel speed (RPM)")
    for wheel, color in enumerate(COLORS):
        name = f"RW{wheel + 1}"
        series = result.wheel_rpm[:, wheel]
        failed = np.flatnonzero(result.failed_wheels[:, wheel])
        if failed.size == 0:
            figure.add_trace(_line(name, result.times_s[idx], series[idx], color, display=",.0f"))
            continue
        first = int(failed[0])
        before = np.union1d(idx[idx < first], [first])
        after = np.union1d([first], idx[idx > first])
        figure.add_trace(_line(name, result.times_s[before], series[before], color, display=",.0f"))
        figure.add_trace(
            _line(f"{name} coasting", result.times_s[after], series[after], color, dash="dash", display=",.0f")
        )
    if result.failure_time_s is not None:
        _mark_fault(figure, result.failure_time_s)
    return figure


def torques_figure(result: SimulationResult) -> go.Figure:
    """Plot the magnitudes of the applied control and environmental torques."""
    idx = _series_indices(result)
    times = result.times_s[idx]
    control = 1000.0 * np.linalg.norm(result.control_torques_nm[idx], axis=1)
    disturbance = 1000.0 * np.linalg.norm(result.disturbance_torques_nm[idx], axis=1)
    figure = _series_chart("Control (mNm)")
    figure.add_trace(_line("Control", times, control, COLORS[0], display=".4g"))
    figure.add_trace(_line("Disturbance", times, disturbance, COLORS[3], display=".4g").update(yaxis="y2"))
    figure.update_layout(
        yaxis={"rangemode": "tozero", "tickfont": {"color": COLORS[0]}},
        yaxis2={
            "title": "Disturbance (mNm)",
            "overlaying": "y",
            "side": "right",
            "showgrid": False,
            "zeroline": False,
            "rangemode": "tozero",
            "tickfont": {"color": COLORS[3]},
            "automargin": True,
        },
    )
    return figure


def _show_telemetry(result: SimulationResult, csv_data: bytes) -> None:
    """Render the viewer and time histories for the active trajectory."""
    attitude_column, error_column = st.columns([1.3, 1], gap="medium")
    with attitude_column:
        st.subheader("Attitude playback")
        st.plotly_chart(attitude_figure(result, result.config.form_factor), theme=None, config=CHART_CONFIG, key="attitude-live")
    with error_column:
        st.subheader("Pointing and estimation")
        error_scale = st.radio("Error scale", ("Linear", "Log"), horizontal=True)
        error_chart = error_figure(result, error_scale == "Log")
        st.plotly_chart(error_chart, theme=None, config=CHART_CONFIG, key="error-live")
    st.download_button(
        "Download Mission Telemetry (CSV)", csv_data, file_name="mission-telemetry.csv",
        mime="text/csv", on_click="ignore",
    )
    rates_column, wheels_column = st.columns(2, gap="medium")
    with rates_column:
        st.subheader("Body angular rates")
        st.plotly_chart(rates_figure(result), theme=None, config=CHART_CONFIG, key="rates-live")
    with wheels_column:
        st.subheader("Reaction-wheel speeds")
        st.plotly_chart(wheels_figure(result), theme=None, config=CHART_CONFIG, key="wheels-live")
    st.subheader("Control and disturbance torques")
    st.plotly_chart(torques_figure(result), theme=None, config=CHART_CONFIG, key="torques-live")


def _settling_figure(times: Sequence[float]) -> go.Figure:
    """Plot settling times for successful trials, or show an empty-state annotation."""
    figure = _series_chart("Trials", height=325, x_label="Settling time (s)")
    if times:
        figure.add_trace(go.Histogram(x=times, marker_color=COLORS[0], opacity=0.85))
    else:
        figure.add_annotation(x=0.5, y=0.5, xref="paper", yref="paper", text="No trials settled", showarrow=False)
        figure.update_xaxes(showticklabels=False)
        figure.update_yaxes(showticklabels=False)
    return figure


def _dispersion_figure(errors: Sequence[float]) -> go.Figure:
    """Plot the distribution of steady-state errors against the pass threshold."""
    figure = _series_chart("Steady-state pointing error (°)", height=325, x_label="")
    figure.add_trace(go.Box(
        name="All trials",
        y=errors,
        boxpoints="all",
        jitter=0.28,
        pointpos=0.0,
        line={"color": COLORS[1]},
        marker={"color": COLORS[1], "opacity": 0.53, "size": 5},
    ))
    figure.add_hline(y=0.5, line_dash="dot", line_color=COLORS[2], annotation_text="0.5° pass threshold")
    return figure


def _show_benchmark(config: SimulationConfig) -> None:
    """Run and display a reproducible Monte Carlo run for the active mission."""
    st.subheader("Monte Carlo stress test")
    st.caption(
        "Trials randomize the initial body rates and sensor realization. "
        "Passing requires a steady-state pointing error below 0.5°."
    )
    n_trials = st.radio("Number of trials", (50, 100), horizontal=True)
    if st.button("Run stress test", type="primary"):
        progress = st.progress(0.0, text=f"Completed 0 of {n_trials} trials")

        def update_progress(completed: int, total: int) -> None:
            """Keep the benchmark progress visible while trials complete."""
            progress.progress(completed / total, text=f"Completed {completed} of {total} trials")

        try:
            report = run_monte_carlo(config, n_trials=n_trials, progress=update_progress)
        finally:
            progress.empty()
        st.session_state["benchmark_report"] = (config, report)

    saved = st.session_state.get("benchmark_report")
    if saved is None or saved[0] != config or len(saved[1].trials) != n_trials:
        return
    report: MonteCarloResult = saved[1]
    settled = [trial.settling_time_s for trial in report.trials if trial.settling_time_s is not None]
    errors = [trial.steady_state_error_deg for trial in report.trials]
    pass_rate, settled_count, wheel_peak, control_energy = st.columns(4)
    pass_rate.metric("Pointing pass rate", f"{report.pass_rate:.0%}")
    settled_count.metric("Settled trials", f"{len(settled)} / {len(report.trials)}")
    wheel_peak.metric("Highest wheel speed", f"{max(trial.peak_wheel_rpm for trial in report.trials):,.0f} RPM")
    median_energy = np.median([trial.control_energy_j for trial in report.trials])
    control_energy.metric("Median control energy", f"{median_energy:.2f} J")
    settling_column, dispersion_column = st.columns(2, gap="medium")
    with settling_column:
        st.subheader("Settling-time distribution")
        st.plotly_chart(_settling_figure(settled), theme=None, config=CHART_CONFIG, key="monte-settling")
    with dispersion_column:
        st.subheader("Pointing dispersion")
        st.plotly_chart(_dispersion_figure(errors), theme=None, config=CHART_CONFIG, key="monte-dispersion")
    st.download_button(
        "Download Monte Carlo Summary (CSV)", monte_carlo_summary_csv(report),
        file_name="monte-carlo-summary.csv", mime="text/csv", on_click="ignore",
    )


def main() -> None:
    """Run the mission controls, active simulation and Monte Carlo dashboard."""
    st.set_page_config(page_title="CubeSat ADCS Simulator", layout="wide")
    st.markdown(_DASHBOARD_STYLE, unsafe_allow_html=True)
    config, submitted = _mission_controls()
    demo_requested = st.session_state.pop("run_fault_demo", False)
    if demo_requested or submitted or "active_mission" not in st.session_state:
        if demo_requested:
            config = FAULT_DEMO_CONFIG
        with st.spinner("Propagating orbit and attitude…"):
            run = run_simulation(config)
            st.session_state["active_mission"] = (run, mission_telemetry_csv(run))
            st.session_state["fault_demo_active"] = demo_requested
            preset = st.session_state["mission_scenario"]
            active_preset = preset if demo_requested or config == MISSION_SCENARIOS[preset] else CUSTOM_SCENARIO
            st.session_state["active_mission_preset"] = active_preset

    result, csv_data = st.session_state["active_mission"]
    active_config = result.config
    disturbance_status = "on" if active_config.include_disturbances else "off"
    st.title("CubeSat ADCS Simulator", anchor=False)
    st.caption(
        f"{active_config.form_factor}  ·  500 km LEO  ·  {MODE_LABELS[active_config.mode]}  ·  "
        f"{REFERENCE_LABELS[active_config.reference_frame]} target  ·  {active_config.duration_s:g} s run  ·  "
        f"Disturbances {disturbance_status}"
    )
    _show_metrics(result)
    _show_reviewer_quick_start(result, st.session_state.get("fault_demo_active", False))
    telemetry, benchmark = st.tabs(("Mission telemetry", "Monte Carlo stress test"))
    with telemetry:
        _show_telemetry(result, csv_data)
    with benchmark:
        _show_benchmark(active_config)
    show_comments(st.session_state.get("active_mission_preset", CUSTOM_SCENARIO))


if __name__ == "__main__":
    main()
