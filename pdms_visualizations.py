"""
Publication-Grade SCI Q1 Figure, Graphical Abstract, and 2D/3D Animation Engine.

Strict visual standards:
- 300 DPI pure-white backgrounds, serif STIX math typography
- Zero overlapping legends, labels, annotations, or clipped 3D tick labels
- Geometrically accurate PneuNet kinematics (convex outer dorsal chambers!)
- Generates: Graphical Abstract, Fig 01–12 (Main), Fig S1–S6 (Supplementary),
  and 4 standalone animations (.gif + .mp4)
"""

from __future__ import annotations

import io
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.patches import Polygon, Rectangle, FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from scipy.stats import probplot
from PIL import Image as PILImage
import imageio.v2 as imageio

from pdms_physics_models import (
    FILLER_PARAMS,
    ARCH_COEFFS,
    pdms_base_modulus_model,
    pdms_modulus_full,
    compute_nanocomposite_properties,
    stress_neo_hookean,
    stress_mooney_rivlin,
    stress_yeoh,
    stress_ogden,
    prony_relaxation_modulus,
    prony_creep_compliance,
    boltzmann_cyclic_hysteresis,
    capacitive_sensor_response,
    capacitive_low_pressure_sensitivity,
    dynamic_sensor_step,
    percolation_conductivity,
    piezoresistive_sensor_response,
    gauge_factor_range,
    solve_pneunet_actuator,
    run_closed_loop_sim,
)
from pdms_ml_optimization import FEATURE_COLS, TARGET_COLS, TARGET_LABELS, TARGET_SHORT, FILLER_LIST

warnings.filterwarnings("ignore")

# Global SCI Q1 Styling
def set_pub_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10.0,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.4,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
        "axes.edgecolor": "#222222",
        "axes.linewidth": 1.0,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "lines.linewidth": 1.9,
        "figure.autolayout": False,
    })

PAL = [
    "#0B4F6C", "#D62828", "#2A9D8F", "#E76F51", "#6A4C93",
    "#1D3557", "#F4A261", "#457B9D", "#2B9348", "#BC4749",
]


def _save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    plt.close(fig)
    return path


def _save_anim(frames_pil, gif_path, mp4_path=None, fps=12, keyframe_path=None, keyframe_titles=None):
    # Ensure identical RGB size across all frames
    w0, h0 = frames_pil[0].size
    # Force even dimensions for H.264 MP4 compatibility
    we = w0 if w0 % 2 == 0 else w0 - 1
    he = h0 if h0 % 2 == 0 else h0 - 1
    norm_frames = [f.resize((we, he), PILImage.LANCZOS).convert("RGB") for f in frames_pil]
    dur_ms = int(round(1000 / fps))
    # Quantized GIF for crisp compact size
    p_frames = [f.quantize(colors=128, method=PILImage.Quantize.MEDIANCUT) for f in norm_frames]
    p_frames[0].save(
        gif_path, save_all=True, append_images=p_frames[1:],
        duration=dur_ms, loop=0, optimize=True,
    )
    if mp4_path:
        writer = imageio.get_writer(mp4_path, fps=fps, codec="libx264", quality=8, macro_block_size=1)
        for f in norm_frames:
            writer.append_data(np.asarray(f))
        writer.close()

    if keyframe_path:
        idxs = np.linspace(0, len(norm_frames) - 1, 6, dtype=int)
        fig, axes = plt.subplots(2, 3, figsize=(14.0, 6.8), dpi=220)
        plt.subplots_adjust(hspace=0.18, wspace=0.06)
        for ax, fi, ki in zip(axes.flat, idxs, range(6)):
            ax.imshow(norm_frames[fi])
            ax.axis("off")
            ttl = keyframe_titles[ki] if keyframe_titles else f"Frame {fi+1}/{len(norm_frames)}"
            ax.set_title(ttl, fontsize=10, fontweight="bold", pad=4)
        _save(fig, keyframe_path)
    return gif_path, mp4_path


def _pneunet_finger_coords(s_arr, kappa, h_top, curl_down=True):
    """
    Geometrically exact PneuNet coordinates with dorsal chambers strictly on
    the CONVEX OUTER side (radius R + h_top), strain-limiting layer at inner arc R.
    """
    sgn = -1.0 if curl_down else 1.0
    if kappa < 1e-6:
        xb = s_arr.copy()
        yb = np.zeros_like(s_arr)
        nx = np.zeros_like(s_arr)
        ny = np.full_like(s_arr, -sgn)  # +1 upward when curl_down=True
    else:
        R_mm = 1000.0 / kappa
        ang = s_arr / R_mm
        xb = R_mm * np.sin(ang)
        yb = sgn * R_mm * (1.0 - np.cos(ang))
        # Outward unit normal pointing AWAY from center (0, sgn*R_mm)
        nx = np.sin(ang)
        ny = -sgn * np.cos(ang)
    xt = xb + h_top * nx
    yt = yb + h_top * ny
    return xb, yb, xt, yt, nx, ny


# ---------------------------------------------------------------------------
# Figure 1: Extended Material Library & Hyperelastic Constitutive Validation
# ---------------------------------------------------------------------------

def plot_fig01(fit_params, df_mat, out_dir):
    set_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.6))
    plt.subplots_adjust(hspace=0.40, wspace=0.28)

    # (a) 4 Hyperelastic laws under uniaxial tension & compression (Sylgard 184 10:1, 100 C)
    ax = axes[0, 0]
    eps = np.linspace(-0.35, 1.00, 220)
    lam = 1.0 + eps
    E_ref = 2.05
    ax.plot(eps * 100, stress_neo_hookean(lam, E_ref), "--", color=PAL[0], label="Neo-Hookean ($\\mu=0.683$ MPa)")
    ax.plot(eps * 100, stress_mooney_rivlin(lam, E_ref, 0.20), "-.", color=PAL[2], label="Mooney-Rivlin ($C_{10}, C_{01}$)")
    ax.plot(eps * 100, stress_yeoh(lam, E_ref), ":", color=PAL[4], linewidth=2.2, label="Yeoh (3-parameter)")
    ax.plot(eps * 100, stress_ogden(lam, E_ref, alpha=2.60), "-", color=PAL[1], linewidth=2.2, label="1st-Order Ogden ($\\alpha=2.60$)")
    ax.axhline(0, color="#666", lw=0.8)
    ax.axvline(0, color="#666", lw=0.8)
    ax.set_xlabel("Engineering Strain, $\\varepsilon$ (%)")
    ax.set_ylabel("Engineering Stress, $\\sigma_{\\mathrm{eng}}$ (MPa)")
    ax.set_title("(a) Hyperelastic Models: Tension–Compression (10:1, 100 °C)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.0)

    # (b) Loading mode comparison across material stiffness (Ogden uniaxial vs planar vs equibiaxial)
    ax = axes[0, 1]
    eps_t = np.linspace(0, 0.80, 180)
    lam_t = 1.0 + eps_t
    for mode, lbl, ls in [("uniaxial", "Uniaxial (10:1)", "-"),
                          ("planar", "Planar Shear (10:1)", "--"),
                          ("equibiaxial", "Equibiaxial (10:1)", "-.")]:
        ax.plot(eps_t * 100, stress_ogden(lam_t, 2.05, 2.60, mode=mode), ls, color=PAL[0], label=lbl)
    ax.plot(eps_t * 100, stress_ogden(lam_t, 0.62, 2.35, "uniaxial"), "-", color=PAL[3], label="Uniaxial (20:1, $E=0.62$)")
    ax.plot(eps_t * 100, stress_ogden(lam_t, 0.17, 2.38, "uniaxial"), "-", color=PAL[2], label="Uniaxial (Dragon Skin 10)")
    ax.plot(eps_t * 100, stress_ogden(lam_t, 0.069, 2.18, "uniaxial"), "-", color=PAL[4], label="Uniaxial (Ecoflex 00-30)")
    ax.set_xlabel("Tensile Strain, $\\varepsilon$ (%)")
    ax.set_ylabel("Engineering Stress, $\\sigma_{\\mathrm{eng}}$ (MPa)")
    ax.set_title("(b) Deformation Modes & Soft Silicone Comparison")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.8, ncol=1)

    # (c) Cure-Temperature & Stoichiometry Validation (Johnston 2014 + Wang 2014!)
    ax = axes[1, 0]
    T_f = np.linspace(25, 205, 200)
    for r, col, ls, lbl in [(5.0, PAL[4], "-.", "Model 5:1"),
                            (10.0, PAL[0], "-", "Model 10:1 (Johnston)"),
                            (15.0, PAL[3], "--", "Model 15:1"),
                            (20.0, PAL[2], ":", "Model 20:1")]:
        ax.plot(T_f, pdms_modulus_full(T_f, mix_ratio=r, blend_527=0.0, fit_params=fit_params), ls, color=col, label=lbl)
    ax.errorbar(fit_params["T_exp"], fit_params["E_exp"], yerr=fit_params["E_sd"],
                fmt="o", color=PAL[1], ms=6.5, capsize=3.5, label="Exp. Johnston (2014) 10:1", zorder=5)
    # Wang 2014 stoichiometry points at 100 C
    ax.scatter([100, 100, 100], [3.59, 1.13, 0.62], marker="D", s=46,
               color="black", zorder=6, label="Wang (2014) 5:1/15:1/20:1")
    for t_c, e_x in zip(fit_params["T_exp"], fit_params["E_exp"]):
        e_s = pdms_base_modulus_model(t_c, *fit_params["popt_T"])
        err = abs(e_s - e_x) / e_x * 100
        dy = 10 if t_c != 150 else -16
        ax.annotate(f"{err:.1f}%", (t_c, e_x), xytext=(0, dy), textcoords="offset points",
                    ha="center", fontsize=7.6, color="#8b0000", fontweight="bold")
    ax.set_xlabel("Curing Temperature, $T_{\\mathrm{cure}}$ (°C)")
    ax.set_ylabel("Young's Modulus, $E$ (MPa)")
    ax.set_ylim(0.1, 4.95)
    ax.set_title("(c) Cure-Temperature & Stoichiometry Validation")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.4, ncol=2)

    # (d) Sylgard 184:527 Blend Validation (Palchesko 2012) — semilog spanning 2.5 decades!
    ax = axes[1, 1]
    f_grid = np.linspace(0.0, 1.0, 200)
    b1, b2, b3 = fit_params["popt_blend"]
    E_b_fit = 1.72 * np.exp(-b1 * f_grid - b2 * f_grid**3 - b3 * f_grid**8)
    ax.semilogy(f_grid * 100, E_b_fit, "-", color=PAL[0], lw=2.3, label="Calibrated Blend Model")
    ax.semilogy(fit_params["f527_exp"] * 100, fit_params["E527_exp"], "s", color=PAL[1],
                ms=7, zorder=5, label="Palchesko et al. (2012)")
    # Reference horizontal bands for Ecoflex 00-30 and Dragon Skin 10
    ax.axhline(0.069, color=PAL[2], ls="--", lw=1.3, label="Ecoflex 00-30 (0.069 MPa)")
    ax.axhline(0.170, color=PAL[4], ls=":", lw=1.5, label="Dragon Skin 10 (0.17 MPa)")
    ax.set_xlabel("Sylgard 527 Mass Fraction in 184:527 Blend (%)")
    ax.set_ylabel("Young's Modulus, $E$ (MPa, log scale)")
    ax.set_ylim(0.003, 3.5)
    ax.set_title("(d) Tunable Sylgard 184:527 Blend (2.5-Decade Range)")
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.9)

    return _save(fig, os.path.join(out_dir, "Fig01_PDMS_Material_Library_Hyperelastic.png"))


# ---------------------------------------------------------------------------
# Figure 2: Prony Viscoelasticity, Creep, Rate-Dependent Hysteresis & Mullins
# ---------------------------------------------------------------------------

def plot_fig02(df_mat, out_dir):
    set_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.4))
    plt.subplots_adjust(hspace=0.38, wspace=0.28)

    sel_ids = ["M02", "M05", "M08", "M09", "M11", "M13"]
    sub = df_mat.set_index("ID").loc[sel_ids]

    # (a) Normalized Prony Relaxation Modulus G(t)/G0
    ax = axes[0, 0]
    t = np.linspace(0, 30, 300)
    for k, (_, r) in enumerate(sub.iterrows()):
        Er = prony_relaxation_modulus(t, r["E_MPa"], r["g1"], r["tau1"], r["g2"], r["tau2"])
        ax.plot(t, Er / r["E_MPa"], color=PAL[k], label=r["Short"])
    ax.set_xlabel("Relaxation Time, $t$ (s)")
    ax.set_ylabel("Normalized Modulus, $E(t)/E_0$")
    ax.set_title("(a) Prony-Series Stress Relaxation Across Formulations")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.0, ncol=2)

    # (b) Creep Compliance J(t) via Volterra Inversion
    ax = axes[0, 1]
    t_cr = np.linspace(0, 20, 120)
    for k, mid in enumerate(["M02", "M08", "M09", "M14"]):
        r = df_mat.set_index("ID").loc[mid]
        J = prony_creep_compliance(t_cr, r["E_MPa"], r["g1"], r["tau1"], r["g2"], r["tau2"])
        ax.plot(t_cr, J, color=PAL[k], label=f"{r['Short']} ($E_0={r['E_MPa']:.2f}$ MPa)")
    ax.set_xlabel("Creep Time, $t$ (s)")
    ax.set_ylabel("Creep Compliance, $J(t)$ (MPa$^{-1}$)")
    ax.set_title("(b) Viscoelastic Creep Compliance (Volterra Inversion)")
    ax.legend(loc="center right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.0)

    # (c) Rate-Dependent Cyclic Hysteresis Loops (Boltzmann integral, Cycle 3 steady state)
    ax = axes[1, 0]
    for k, (sr, col, ls) in enumerate([(0.05, PAL[0], "-"), (0.25, PAL[2], "--"), (1.00, PAL[1], "-.")]):
        t_c, eps_c, sig_c, _ = boltzmann_cyclic_hysteresis(
            strain_rate=sr, eps_max=0.60, n_cycles=3, n_per_cycle=160,
            E0=2.05, alpha=2.60, g1=0.14, tau1=0.8, g2=0.09, tau2=12.0,
            mullins_r=8.0, mullins_m=0.10,
        )
        i0 = 2 * 160
        ax.plot(eps_c[i0:] * 100, sig_c[i0:], ls, color=col, label=f"$\\dot{{\\varepsilon}} = {sr:.2f}$ s$^{{-1}}$")
    ax.set_xlabel("Engineering Strain, $\\varepsilon$ (%)")
    ax.set_ylabel("Engineering Stress, $\\sigma$ (MPa)")
    ax.set_title("(c) Rate-Dependent Cyclic Hysteresis (Cycle 3, 10:1 PDMS)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.4)

    # (d) Ogden-Roxburgh Mullins Softening (Cycles 1 -> 4, MWCNT/PDMS 2.5 wt%)
    ax = axes[1, 1]
    t_m, eps_m, sig_m, sig_el = boltzmann_cyclic_hysteresis(
        strain_rate=0.25, eps_max=0.65, n_cycles=4, n_per_cycle=160,
        E0=2.84, alpha=2.72, g1=0.15, tau1=0.90, g2=0.10, tau2=13.5,
        mullins_r=2.6, mullins_m=0.25,
    )
    cyc_cols = [PAL[1], PAL[3], PAL[2], PAL[0]]
    for c in range(4):
        s0, s1 = c * 160, (c + 1) * 160
        ax.plot(eps_m[s0:s1] * 100, sig_m[s0:s1], color=cyc_cols[c],
                lw=2.2 if c == 0 else 1.7, alpha=0.95 if c in (0, 3) else 0.78, label=f"Cycle {c+1}")
    ax.plot(eps_m[:80] * 100, sig_el[:80], "k:", lw=1.3, label="Primary Hyperelastic")
    ax.set_xlabel("Engineering Strain, $\\varepsilon$ (%)")
    ax.set_ylabel("Engineering Stress, $\\sigma$ (MPa)")
    ax.set_title("(d) Mullins Stress Softening (MWCNT/PDMS 2.5 wt%)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.0)

    return _save(fig, os.path.join(out_dir, "Fig02_Viscoelastic_Cyclic_Mullins.png"))


# ---------------------------------------------------------------------------
# Figure 3: Microstructured Capacitive Pressure Sensor (Smooth C1 — NO Kink!)
# ---------------------------------------------------------------------------

def plot_fig03(out_dir):
    set_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.4))
    plt.subplots_adjust(hspace=0.39, wspace=0.28)

    P = np.linspace(0, 12, 300)
    # (a) 4 Geometries vs Mannsfeld (2010)
    ax = axes[0, 0]
    for geom, lbl, col, ls in [
        ("pyramidal", "6 μm Pyramids", PAL[1], "-"),
        ("dome", "6 μm Domes", PAL[3], "-."),
        ("line", "6 μm Lines/Ridges", PAL[0], "--"),
        ("planar", "Planar Unstructured", "#555555", ":"),
    ]:
        dC, _, _ = capacitive_sensor_response(P, geom, E_MPa=1.80, pitch_um=6.0)
        S0 = capacitive_low_pressure_sensitivity(1.80, 6.0, 2.75, geom, p_hi=0.5)
        ax.plot(P, dC, ls, color=col, lw=2.2, label=f"{lbl} ($S_0={S0:.3f}$ kPa$^{{-1}}$)")
    pv = np.linspace(0, 1.5, 6)
    ax.plot(pv, 0.55 * pv, "ko", ms=4.5, label="Mannsfeld (2010): 0.55 kPa$^{-1}$")
    ax.set_xlabel("Applied Normal Pressure, $P$ (kPa)")
    ax.set_ylabel("Relative Capacitance Change, $\\Delta C / C_0$")
    ax.set_title("(a) Dielectric Microstructure Geometries vs. Experiment")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.9)

    # (b) Smooth C1-Continuous Instantaneous Sensitivity S(P) — ZERO CLIFF!
    ax = axes[0, 1]
    for geom, lbl, col, ls in [
        ("pyramidal", "6 μm Pyramids", PAL[1], "-"),
        ("dome", "6 μm Domes", PAL[3], "-."),
        ("line", "6 μm Lines", PAL[0], "--"),
        ("planar", "Planar PDMS", "#555555", ":"),
    ]:
        dC, _, _ = capacitive_sensor_response(P, geom, E_MPa=1.80, pitch_um=6.0)
        S_c = np.gradient(dC, P)
        ax.semilogy(P, np.maximum(S_c, 1e-3), ls, color=col, lw=2.1, label=lbl)
    ax.axhline(0.55, color=PAL[1], ls=":", lw=1.2, alpha=0.7)
    ax.annotate("Mannsfeld (2010)\nPeak: 0.55 kPa$^{-1}$", xy=(0.5, 0.55), xytext=(5.4, 0.88),
                arrowprops=dict(arrowstyle="->", color="#8b0000", lw=1.0),
                fontsize=7.8, color="#8b0000", fontweight="bold")
    ax.set_ylim(0.008, 1.50)
    ax.set_xlabel("Applied Normal Pressure, $P$ (kPa)")
    ax.set_ylabel("Instantaneous Sensitivity, $S(P)$ (kPa$^{-1}$)")
    ax.set_title("(b) Smooth $C^\\infty$-Continuous Sensitivity Regimes")
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.0)

    # (c) EMT Models & High-k BaTiO3/PDMS Loading Effect
    ax = axes[1, 0]
    P_b = np.linspace(0, 10, 200)
    for emt, ls, lbl in [("parallel", "-", "Wiener Parallel (Neat)"),
                         ("bruggeman", "--", "Bruggeman EMT (Neat)"),
                         ("series", ":", "Reuss Series (Neat)")]:
        dC, _, _ = capacitive_sensor_response(P_b, "pyramidal", 2.05, 6.0, 2.75, emt_model=emt)
        ax.plot(P_b, dC, ls, color=PAL[0], lw=2.0, label=lbl)
    for k, wt in enumerate([10.0, 20.0, 35.0]):
        e_c, _, eps_c, _ = compute_nanocomposite_properties(2.05, 2.75, 6.25, 965.0, "BaTiO3", wt)
        dC, _, _ = capacitive_sensor_response(P_b, "pyramidal", e_c, 6.0, eps_c, emt_model="parallel")
        ax.plot(P_b, dC, "-", color=PAL[k + 1], lw=2.0,
                label=f"{wt:.0f} wt% BaTiO$_3$ ($\\varepsilon_r={eps_c:.1f}$)")
    ax.set_xlabel("Applied Normal Pressure, $P$ (kPa)")
    ax.set_ylabel("Relative Capacitance Change, $\\Delta C / C_0$")
    ax.set_title("(c) Effective Medium Theory & BaTiO$_3$/PDMS Dielectric")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.6)

    # (d) Pitch Sweep (4-16 um) & Dynamic Step Response Inset-free Dual Comparison
    ax = axes[1, 1]
    t_d = np.linspace(0, 10, 500)
    e_bto_30, _, eps_bto_30, _ = compute_nanocomposite_properties(2.05, 2.75, 6.25, 965.0, "BaTiO3", 30.0)
    cases = [
        ("6 μm Pyramids (10:1)", 0.045, 0.065, "pyramidal", 2.05, 2.75, PAL[1], "-"),
        ("6 μm Pyramids (20:1)", 0.070, 0.110, "pyramidal", 0.62, 2.70, PAL[2], "--"),
        (f"30 wt% BaTiO$_3$ Pyr. ($\\varepsilon_r$={eps_bto_30:.2f})", 0.055, 0.085, "pyramidal", e_bto_30, eps_bto_30, PAL[4], "-."),
        ("Planar Unstructured", 0.450, 2.200, "planar", 2.05, 2.75, "#555555", ":"),
    ]
    for lbl, tr, tx, gm, Em, ep, col, ls in cases:
        y = dynamic_sensor_step(t_d, tr, tx, P_step=10.0, t_on=1.0, t_off=4.5,
                                geometry=gm, E_MPa=Em, pitch_um=6.0, eps_pdms=ep)
        ax.plot(t_d, y / max(np.max(y), 1e-6), ls, color=col, lw=2.1, label=lbl)
    ax.axvspan(1.0, 4.5, color="#e9f1f7", alpha=0.85, zorder=0, label="10 kPa Load Pulse")
    ax.set_xlabel("Time, $t$ (s)")
    ax.set_ylabel("Normalized Response, $(\\Delta C/C_0)/(\\Delta C/C_0)_{\\max}$")
    ax.set_title("(d) Dynamic Step Response & Recovery Time")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.8)

    return _save(fig, os.path.join(out_dir, "Fig03_Capacitive_Sensor_Multiphysics.png"))


# ---------------------------------------------------------------------------
# Figure 4: Piezoresistive Nanocomposites (4 Fillers + Percolation + E_c)
# ---------------------------------------------------------------------------

def plot_fig04(out_dir):
    set_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.4))
    plt.subplots_adjust(hspace=0.39, wspace=0.28)

    f_specs = [
        ("MWCNT", 2.5, PAL[1], "-", "MWCNT (2.5 wt%)"),
        ("GNP",   3.5, PAL[0], "--", "GNP (3.5 wt%)"),
        ("CB",    7.0, PAL[2], "-.", "Carbon Black (7.0 wt%)"),
        ("AgNW",  1.5, PAL[4], ":", "AgNW (1.5 wt%)"),
    ]

    # (a) dR/R0 vs tensile strain across 4 nanofillers
    ax = axes[0, 0]
    eps = np.linspace(0, 0.45, 200)
    for fn, wt, col, ls, lbl in f_specs:
        dR = piezoresistive_sensor_response(eps, wt_pct=wt, filler_type=fn, E_matrix_MPa=2.05)
        gf = gauge_factor_range(wt, fn, 2.05, eps_max=0.30)
        ax.plot(eps * 100, dR, ls, color=col, lw=2.2, label=f"{lbl} ($GF_{{0-30\\%}}={gf:.1f}$)")
    ax.set_xlabel("Applied Tensile Strain, $\\varepsilon$ (%)")
    ax.set_ylabel("Relative Resistance Change, $\\Delta R / R_0$")
    ax.set_title("(a) Quantum-Tunneling Piezoresistive Response (10:1 PDMS)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.0)

    # (b) Gauge Factor vs Filler Loading above Percolation
    ax = axes[0, 1]
    for fn, _, col, ls, _ in f_specs:
        wc = FILLER_PARAMS[fn]["w_c"]
        ws = np.linspace(wc + 0.15, wc * 4.5, 100)
        gfs = [gauge_factor_range(w, fn, 2.05, eps_max=0.30) for w in ws]
        ax.plot(ws, gfs, ls, color=col, lw=2.2, label=f"{fn} ($w_c={wc:.2f}$ wt%)")
    ax.set_xlabel("Nanofiller Loading, $w_f$ (wt%)")
    ax.set_ylabel("Gauge Factor, $GF_{0-30\\%}$")
    ax.set_title("(b) Sensitivity Tuning Near Electrical Percolation Threshold")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.1)

    # (c) Electrical Percolation Conductivity Curves
    ax = axes[1, 0]
    w_all = np.linspace(0.1, 14.0, 400)
    for fn, _, col, ls, _ in f_specs:
        sig = percolation_conductivity(w_all, filler_type=fn)
        ax.semilogy(w_all, sig, ls, color=col, lw=2.2, label=fn)
    ax.set_xlabel("Nanofiller Loading, $w_f$ (wt%)")
    ax.set_ylabel("Electrical Conductivity, $\\sigma_e$ (S/m)")
    ax.set_ylim(1e-14, 1e2)
    ax.set_title("(c) Power-Law Percolation Transition Across Fillers")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.4)

    # (d) Mechanical Coupling: Halpin-Tsai / Guth-Gold Effective Modulus E_c
    ax = axes[1, 1]
    w_m = np.linspace(0.0, 10.0, 100)
    for fn, _, col, ls, _ in f_specs:
        Es = [compute_nanocomposite_properties(2.05, 2.75, 6.25, 965.0, fn, w)[0] for w in w_m]
        ax.plot(w_m, Es, ls, color=col, lw=2.2, label=fn)
    Es_b = [compute_nanocomposite_properties(2.05, 2.75, 6.25, 965.0, "BaTiO3", w)[0] for w in w_m]
    ax.plot(w_m, Es_b, "-", color="#555555", lw=1.9, label="BaTiO$_3$ (Dielectric)")
    ax.set_xlabel("Filler Mass Loading, $w_f$ (wt%)")
    ax.set_ylabel("Effective Composite Modulus, $E_c$ (MPa)")
    ax.set_title("(d) Active Filler Reinforcement (Halpin–Tsai Coupling)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.0)

    return _save(fig, os.path.join(out_dir, "Fig04_Piezoresistive_Nanocomposites.png"))


# ---------------------------------------------------------------------------
# Figure 5: Actuator Validation, Multi-Material & Bi-Material Comparisons
# ---------------------------------------------------------------------------

def plot_fig05(df_mat, gains, out_dir):
    set_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6))
    plt.subplots_adjust(hspace=0.42, wspace=0.30)

    P = np.linspace(0, 45, 120)

    # (a) Out-of-Sample Literature Validation vs Yu & Fu (2023) (0°, 5°, Hybrid!)
    ax = axes[0, 0]
    Pu = np.linspace(0, 20, 80)
    for arch, lbl, col, ls, p_pts, th_pts in [
        ("inclined_5", "5° Wedge (Cal. 16 kPa)", PAL[1], "-", [4, 16], [26.92, 78.97]),
        ("rectangular", "0° Rect. (Held-Out)", PAL[0], "--", [16], [75.18]),
        ("hybrid", "Hybrid (Held-Out)", PAL[2], "-.", [16], [69.59]),
    ]:
        ths = [solve_pneunet_actuator(p, E_MPa=0.68, t_w_mm=2.0, h_c_mm=25.0, w_c_mm=27.0,
                                      N_c=14, L_act_mm=160.0, architecture=arch, arch_gain=gains["g_yu"])["theta_deg"] for p in Pu]
        ax.plot(Pu, ths, ls, color=col, lw=2.1, label=lbl)
        ax.scatter(p_pts, th_pts, color=col, s=55, edgecolor="black", zorder=5)
    ax.set_xlabel("Pneumatic Pressure, $P$ (kPa)")
    ax.set_ylabel("Bending Angle, $\\theta$ (deg)")
    ax.set_title("(a) Cavity Validation vs. Yu & Fu (2023) [Dots = Exp.]")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.0)

    # (b) Multi-Material + Bi-Material PneuNet Bending (All @ unified baseline geometry!)
    ax = axes[0, 1]
    mat_idx = df_mat.set_index("ID")
    cases_b = [
        ("Sylgard 184 (10:1, 100 °C)", mat_idx.loc["M02", "E_MPa"], None, PAL[0], "-"),
        ("Sylgard 184 (15:1, 100 °C)", mat_idx.loc["M07", "E_MPa"], None, PAL[3], "--"),
        ("Sylgard 184 (20:1, 100 °C)", mat_idx.loc["M08", "E_MPa"], None, PAL[1], "-."),
        ("MWCNT/PDMS (2.5 wt%)", mat_idx.loc["M15", "E_MPa"], None, "#555555", ":"),
        ("Dragon Skin 30", mat_idx.loc["M14", "E_MPa"], None, PAL[4], "-"),
        ("Dragon Skin 10", mat_idx.loc["M13", "E_MPa"], None, PAL[2], "--"),
        ("Graded: 20:1 Top / 10:1 Base", 0.62, 2.05, "#000000", "-"),
    ]
    for lbl, Em, Eb, col, ls in cases_b:
        ths = [solve_pneunet_actuator(p, E_MPa=Em, E_base_MPa=Eb, t_w_mm=2.0, h_c_mm=16.0,
                                      w_c_mm=20.0, N_c=14, L_act_mm=130.0, architecture="nested",
                                      arch_gain=gains["g_lv"])["theta_deg"] for p in P]
        ax.plot(P, ths, ls, color=col, lw=1.9, label=lbl)
    ax.errorbar([43.0], [260.0], yerr=[5.0], fmt="D", color="black", ms=6, capsize=3, zorder=6, label="Lv et al. (2025)")
    ax.set_xlabel("Pneumatic Pressure, $P$ (kPa)")
    ax.set_ylabel("Bending Angle, $\\theta$ (deg)")
    ax.set_ylim(0, 375)
    ax.set_title("(b) Bending Performance Across PDMS & Graded Designs")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.2, ncol=1)

    # (c) Blocked Tip Force & 3D von Mises Wall Stress (Lv et al. 2025 held-out check!)
    ax = axes[1, 0]
    Fs = [solve_pneunet_actuator(p, E_MPa=1.15, t_w_mm=2.0, h_c_mm=16.0, w_c_mm=20.0,
                                 N_c=14, L_act_mm=130.0, architecture="nested", arch_gain=gains["g_lv"])["F_blocked"] for p in P]
    sigs = [solve_pneunet_actuator(p, E_MPa=1.15, t_w_mm=2.0, h_c_mm=16.0, w_c_mm=20.0,
                                   N_c=14, L_act_mm=130.0, architecture="nested", arch_gain=gains["g_lv"])["sigma_vM_kPa"] for p in P]
    l1 = ax.plot(P, Fs, "-", color=PAL[0], lw=2.3, label="Predicted $F_b$ (N)")
    l3 = ax.errorbar([43.0], [6.0], yerr=[0.1], fmt="s", color=PAL[0], ms=6.5, capsize=3, zorder=5, label="Lv (2025) Force: 6.0 N")
    ax.set_xlabel("Pneumatic Pressure, $P$ (kPa)")
    ax.set_ylabel("Blocked Tip Force, $F_b$ (N)", color=PAL[0])
    ax.tick_params(axis="y", labelcolor=PAL[0])
    ax.set_ylim(0, 7.6)
    ax2 = ax.twinx()
    l2 = ax2.plot(P, sigs, "--", color=PAL[1], lw=2.2, label="3D von Mises $\\sigma_{vM}$ (kPa)")
    ax2.set_ylabel("Peak Wall Stress, $\\sigma_{vM}$ (kPa)", color=PAL[1])
    ax2.tick_params(axis="y", labelcolor=PAL[1])
    ax2.grid(False)
    ax2.set_ylim(0, 380)
    # Legend ABOVE axes to NEVER overlap lines!
    handles = l1 + [l3] + l2
    ax.legend(handles, [h.get_label() for h in handles], loc="lower center",
              bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.6)
    ax.set_title("(c) Blocked Force & 3D Stress", pad=32)

    # (d) Chamber Architecture Comparison (5 Architectures @ 10:1 100C vs 15:1)
    ax = axes[1, 1]
    archs = list(ARCH_COEFFS.keys())
    lbls_a = [ARCH_COEFFS[a]["label"].replace(" ", "\n", 1) for a in archs]
    x_i = np.arange(len(archs))
    th_10 = [solve_pneunet_actuator(35.0, E_MPa=2.05, t_w_mm=2.0, h_c_mm=16.0, w_c_mm=20.0,
                                    N_c=14, L_act_mm=130.0, architecture=a, arch_gain=gains["g_lv"])["theta_deg"] for a in archs]
    th_15 = [solve_pneunet_actuator(35.0, E_MPa=1.13, t_w_mm=2.0, h_c_mm=16.0, w_c_mm=20.0,
                                    N_c=14, L_act_mm=130.0, architecture=a, arch_gain=gains["g_lv"])["theta_deg"] for a in archs]
    b1 = ax.bar(x_i - 0.18, th_10, 0.35, color=PAL[0], edgecolor="k", lw=0.6, label="10:1 PDMS ($E=2.05$ MPa)")
    b2 = ax.bar(x_i + 0.18, th_15, 0.35, color=PAL[2], edgecolor="k", lw=0.6, label="15:1 PDMS ($E=1.13$ MPa)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 4, f"{h:.0f}°",
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x_i)
    ax.set_xticklabels(lbls_a, fontsize=8.0)
    ax.set_ylabel("Bending Angle at 35 kPa (deg)")
    ax.set_ylim(0, max(th_15) * 1.24)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True,
              facecolor="white", edgecolor="#cccccc", fontsize=7.8)
    ax.set_title("(d) Chamber Architecture Effect (P = 35 kPa)", pad=26)

    return _save(fig, os.path.join(out_dir, "Fig05_Actuator_Validation_MultiMaterial.png"))


# ---------------------------------------------------------------------------
# Figure 6: Corrected Kinematics Profiles, Workspace, Closed Hysteresis & SF Map
# ---------------------------------------------------------------------------

def plot_fig06(gains, out_dir):
    set_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6))
    plt.subplots_adjust(hspace=0.40, wspace=0.30)

    # (a) 2D Deformed PneuNet Centerline Profiles — LEGEND OUTSIDE (NO OVERLAP!)
    ax = axes[0, 0]
    s_arc = np.linspace(0, 130.0, 120)
    p_vals = [0, 8, 16, 24, 32, 40, 45]
    norm = colors.Normalize(vmin=0, vmax=45)
    cmap = cm.plasma
    txs, tys = [], []
    for pv in p_vals:
        r = solve_pneunet_actuator(pv, E_MPa=1.15, t_w_mm=2.0, h_c_mm=16.0, w_c_mm=20.0,
                                   N_c=14, L_act_mm=130.0, architecture="nested", arch_gain=gains["g_lv"])
        xb, yb, _, _, _, _ = _pneunet_finger_coords(s_arc, r["kappa"], 16.0, curl_down=True)
        ax.plot(xb, yb, color=cmap(norm(pv)), lw=2.3, label=f"{pv} kPa ({r['theta_deg']:.0f}°)")
        txs.append(xb[-1])
        tys.append(yb[-1])
    ax.plot(txs, tys, "k:", lw=1.6, label="Tip Trajectory")
    ax.scatter(txs, tys, c=p_vals, cmap="plasma", s=44, edgecolor="k", zorder=5)
    ax.set_xlabel("Horizontal Position, $x$ (mm)")
    ax.set_ylabel("Vertical Deflection, $y$ (mm)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=True,
              facecolor="white", edgecolor="#cccccc", fontsize=6.8)
    ax.set_title("(a) 2D Deformed Centerline Profiles", pad=32)

    # (b) Tip Trajectory Workspace Comparison across 4 Formulations
    ax = axes[0, 1]
    P_sw = np.linspace(0, 45, 90)
    for lbl, Em, col, ls in [
        ("20:1 Ultra-Soft (0.62 MPa)", 0.62, PAL[1], "-"),
        ("15:1 Soft (1.13 MPa)", 1.13, PAL[3], "--"),
        ("10:1 Standard (2.05 MPa)", 2.05, PAL[0], "-."),
        ("Dragon Skin 10 (0.17 MPa)", 0.17, PAL[2], ":"),
    ]:
        xs, ys = [], []
        for pv in P_sw:
            r = solve_pneunet_actuator(pv, E_MPa=Em, t_w_mm=2.0, h_c_mm=16.0, w_c_mm=20.0,
                                       N_c=14, L_act_mm=130.0, architecture="nested", arch_gain=gains["g_lv"])
            xb, yb, _, _, _, _ = _pneunet_finger_coords(np.array([130.0]), r["kappa"], 16.0, curl_down=True)
            xs.append(xb[0]); ys.append(yb[0])
        ax.plot(xs, ys, ls, color=col, lw=2.2, label=lbl)
    ax.scatter([130.0], [0.0], s=60, color="k", marker="o", zorder=6, label="Rest Tip (130, 0)")
    ax.set_xlabel("Tip Horizontal Position, $x_{\\mathrm{tip}}$ (mm)")
    ax.set_ylabel("Tip Vertical Position, $y_{\\mathrm{tip}}$ (mm)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True,
              facecolor="white", edgecolor="#cccccc", fontsize=7.2)
    ax.set_title("(b) Multi-Material Workspace Reach Envelopes", pad=42)

    # (c) Steady-State CLOSED Cyclic Hysteresis Loops (Cycle 3, 2 frequencies!)
    ax = axes[1, 0]
    from scipy.integrate import solve_ivp
    for freq, col, ls, lbl in [(0.15, PAL[0], "-", "0.15 Hz (Quasi-static)"),
                               (0.40, PAL[1], "--", "0.40 Hz (Dynamic)")]:
        T_per = 1.0 / freq
        t_tot = np.linspace(0, 3.0 * T_per, 900)
        P_c = 22.5 * (1.0 - np.cos(2.0 * np.pi * freq * t_tot))
        th_ss = np.array([
            solve_pneunet_actuator(p, E_MPa=1.15, t_w_mm=2.0, h_c_mm=16.0, w_c_mm=20.0,
                                   N_c=14, L_act_mm=130.0, architecture="nested", arch_gain=gains["g_lv"])["theta_deg"]
            for p in P_c
        ])
        tau_a, zeta_a = 0.11, 0.88
        sol = solve_ivp(lambda t, y: [y[1], (np.interp(t, t_tot, th_ss) - y[0] - 2*zeta_a*tau_a*y[1]) / tau_a**2],
                        [0, 3.0 * T_per], [0.0, 0.0], t_eval=t_tot)
        # Plot ONLY steady-state Cycle 3 -> perfectly closed loop!
        i0 = 600
        ax.plot(P_c[i0:], sol.y[0, i0:], ls, color=col, lw=2.2, label=lbl)
        ax.fill(P_c[i0:], sol.y[0, i0:], color=col, alpha=0.08)
    ax.set_xlabel("Pneumatic Pressure, $P$ (kPa)")
    ax.set_ylabel("Steady-State Bending Angle, $\\theta(t)$ (deg)")
    ax.set_title("(c) Closed Cyclic Hysteresis Loops (Cycle 3 Steady State)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.2)

    # (d) Burst Safety Factor Design Map SF(P, t_wall) for 20:1 Soft PDMS (UTS=2.65 MPa)
    ax = axes[1, 1]
    Pg = np.linspace(5, 50, 45)
    twg = np.linspace(1.0, 3.2, 40)
    PP, TW = np.meshgrid(Pg, twg)
    SF = np.zeros_like(PP)
    for ii in range(PP.shape[0]):
        for jj in range(PP.shape[1]):
            SF[ii, jj] = solve_pneunet_actuator(
                PP[ii, jj], E_MPa=0.62, t_w_mm=TW[ii, jj], h_c_mm=16.0, w_c_mm=20.0,
                N_c=14, L_act_mm=130.0, UTS_MPa=2.65, architecture="nested", arch_gain=gains["g_lv"]
            )["safety_factor"]
    cf = ax.contourf(PP, TW, np.clip(SF, 0, 25), levels=15, cmap="RdYlGn")
    cs = ax.contour(PP, TW, SF, levels=[2.0, 4.0, 8.0, 12.0], colors="k", linewidths=1.1)
    ax.clabel(cs, fmt="SF=%.0f", fontsize=8.0, inline=True)
    cb = fig.colorbar(cf, ax=ax, pad=0.02)
    cb.set_label("Burst Safety Factor, $UTS/\\sigma_{vM}$", fontsize=9.2)
    ax.set_xlabel("Operating Pressure, $P$ (kPa)")
    ax.set_ylabel("Chamber Wall Thickness, $t_w$ (mm)")
    ax.set_title("(d) Structural Safety Factor Map (20:1 PDMS, UTS=2.65 MPa)")

    return _save(fig, os.path.join(out_dir, "Fig06_Actuator_Kinematics_Hysteresis_Workspace.png"))


# ---------------------------------------------------------------------------
# Figure 7: Closed-Loop 4-Controller Benchmark (Legend Outside — Zero Overlap!)
# ---------------------------------------------------------------------------

def plot_fig07(cl_ctrls, df_ctrl, out_dir):
    set_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.2))
    plt.subplots_adjust(hspace=0.52, wspace=0.34)

    cols_c = {"Open-Loop FF": "#7f7f7f", "PID": PAL[3], "FF-PID-AW": PAL[0], "SMC": PAL[2]}
    lss_c = {"Open-Loop FF": ":", "PID": "-.", "FF-PID-AW": "-", "SMC": "--"}

    # (a) Trajectory Tracking
    ax = axes[0, 0]
    t = cl_ctrls["FF-PID-AW"]["t"]
    ax.plot(t, cl_ctrls["FF-PID-AW"]["theta_ref"], "k--", lw=1.6, label="Reference $\\theta_{\\mathrm{ref}}$")
    for name, d in cl_ctrls.items():
        ax.plot(t, d["theta_act"], lss_c[name], color=cols_c[name], lw=1.8, label=name)
    ax.axvspan(6.0, 6.8, color="#ffe0e0", alpha=0.75, zorder=0, label="1.5 N Disturbance")
    ax.set_xlabel("Time, $t$ (s)")
    ax.set_ylabel("Bending Angle, $\\theta$ (deg)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True,
              facecolor="white", edgecolor="#cccccc", fontsize=7.6)
    ax.set_title("(a) Multi-Controller Trajectory Tracking", pad=32)

    # (b) FF-PID-AW Pneumatic Effort & Sensor Signal (Legend strictly ABOVE plot!)
    ax = axes[0, 1]
    d_best = cl_ctrls["FF-PID-AW"]
    l1 = ax.plot(t, d_best["P_cmd"], "-", color=PAL[2], lw=1.9, label="Control Pressure $P(t)$ (kPa)")
    ax.set_xlabel("Time, $t$ (s)")
    ax.set_ylabel("Control Pressure, $P$ (kPa)", color=PAL[2])
    ax.tick_params(axis="y", labelcolor=PAL[2])
    ax2 = ax.twinx()
    l2 = ax2.plot(t, d_best["sensor_trace"], "-", color=PAL[3], lw=1.3, alpha=0.85,
                  label=f"Sensor {d_best['sig_unit']}")
    ax2.set_ylabel(f"Embedded Sensor, {d_best['sig_unit']}", color=PAL[3])
    ax2.tick_params(axis="y", labelcolor=PAL[3])
    ax2.grid(False)
    ax.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="lower center",
              bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.0)
    ax.set_title("(b) FF-PID-AW Actuation Effort & Sensor", pad=26)

    # (c) Tracking Error Comparison
    ax = axes[1, 0]
    for name in ["PID", "FF-PID-AW", "SMC"]:
        d = cl_ctrls[name]
        ax.plot(t, d["err"], lss_c[name], color=cols_c[name], lw=1.5, alpha=0.9, label=f"{name} (RMSE={d['metrics']['RMSE_deg']:.1f}°)")
    ax.axhline(0, color="k", lw=0.8)
    ax.axvspan(6.0, 6.8, color="#ffe0e0", alpha=0.75, zorder=0)
    ax.annotate("1.5 N Load\nWindow", xy=(6.4, -18), xytext=(7.6, -34),
                arrowprops=dict(arrowstyle="->", color="#8b0000"), fontsize=7.8, color="#8b0000", fontweight="bold")
    ax.set_xlabel("Time, $t$ (s)")
    ax.set_ylabel("Tracking Error, $e(t)$ (deg)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.8)
    ax.set_title("(c) Error Convergence & Derivative-Kick Elimination")

    # (d) Normalized Multi-Metric Bar Benchmark (RMSE, Overshoot, Dist. Drop, Settling Time)
    ax = axes[1, 1]
    metrics_keys = ["RMSE_deg", "Overshoot_pct", "Dist_Drop_deg", "Effort_kPas"]
    m_lbls = ["RMSE\n(deg)", "Overshoot\n(%)", "Load Drop\n(deg)", "Effort/10\n(kPa·s)"]
    x_i = np.arange(len(metrics_keys))
    w = 0.19
    for k, name in enumerate(df_ctrl["Controller"].values):
        row = df_ctrl[df_ctrl["Controller"] == name].iloc[0]
        vals = [row["RMSE_deg"], row["Overshoot_pct"], row["Dist_Drop_deg"], row["Effort_kPas"] / 10.0]
        ax.bar(x_i + (k - 1.5) * w, vals, w, color=cols_c[name], edgecolor="k", lw=0.5, label=name)
    ax.set_xticks(x_i)
    ax.set_xticklabels(m_lbls, fontsize=8.8)
    ax.set_ylabel("Metric Value (lower is better)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True,
              facecolor="white", edgecolor="#cccccc", fontsize=7.8)
    ax.set_title("(d) Quantitative Controller Benchmark", pad=40)

    return _save(fig, os.path.join(out_dir, "Fig07_ClosedLoop_Control_Benchmark.png"))


# ---------------------------------------------------------------------------
# Figure 8: Closed-Loop Material, Sensor, Payload & Noise Cases
# ---------------------------------------------------------------------------

def plot_fig08(cl_mats, df_cl_mats, df_cl_sens, df_dist, df_noise_cl, out_dir):
    set_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))
    plt.subplots_adjust(hspace=0.42, wspace=0.30)

    # (a) 6 Material Formulations Closed-Loop Step Zoom (t = 0.3–8.0 s)
    ax = axes[0, 0]
    t = list(cl_mats.values())[0]["t"]
    zm = (t >= 0.3) & (t <= 8.0)
    ax.plot(t[zm], list(cl_mats.values())[0]["theta_ref"][zm], "k--", lw=1.4, label="Reference")
    for k, (mlbl, d) in enumerate(cl_mats.items()):
        ax.plot(t[zm], d["theta_act"][zm], color=PAL[k % len(PAL)], lw=1.6, label=mlbl)
    ax.axvspan(6.0, 6.8, color="#ffe0e0", alpha=0.65, zorder=0)
    ax.set_xlabel("Time, $t$ (s)")
    ax.set_ylabel("Bending Angle, $\\theta$ (deg)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.3, ncol=2)
    ax.set_title("(a) FF-PID-AW Response Across 6 Elastomer Formulations")

    # (b) Sensor Modality Benchmark (MWCNT, GNP, AgNW, Capacitive-BTO)
    ax = axes[0, 1]
    x_s = np.arange(len(df_cl_sens))
    b1 = ax.bar(x_s - 0.19, df_cl_sens["RMSE_deg"], 0.37, color=PAL[0], edgecolor="k", lw=0.6, label="RMSE (deg)")
    ax2 = ax.twinx()
    b2 = ax2.bar(x_s + 0.19, df_cl_sens["SNR_dB"], 0.37, color=PAL[2], edgecolor="k", lw=0.6, label="SNR (dB)")
    ax2.grid(False)
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.18, f"{bar.get_height():.2f}", ha="center", fontsize=7.4, fontweight="bold")
    for bar in b2:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.6, f"{bar.get_height():.1f}", ha="center", fontsize=7.4, fontweight="bold")
    ax.set_xticks(x_s)
    ax.set_xticklabels(df_cl_sens["Sensor"], fontsize=8.3, rotation=10)
    ax.set_ylabel("Tracking RMSE (deg)", color=PAL[0])
    ax2.set_ylabel("Feedback SNR (dB)", color=PAL[2])
    ax.set_ylim(0, max(df_cl_sens["RMSE_deg"]) * 1.32)
    ax2.set_ylim(0, max(df_cl_sens["SNR_dB"]) * 1.25)
    ax.legend([b1, b2], ["Tracking RMSE (deg)", "Feedback SNR (dB)"], loc="lower center",
              bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.8)
    ax.set_title("(b) Embedded Sensor Modality Performance", pad=32)

    # (c) Tip Payload Disturbance Sweep (0.5 - 2.0 N)
    ax = axes[1, 0]
    for col_m, lbl, col in [("PID_Drop", "Classical PID", PAL[3]),
                            ("FFPID_Drop", "FF-PID-AW", PAL[0]),
                            ("SMC_Drop", "SMC", PAL[2])]:
        ax.plot(df_dist["Dist_N"], df_dist[col_m], "o-", color=col, lw=2.0, ms=6, label=lbl)
    ax.set_xlabel("External Tip Payload Disturbance, $F_{\\mathrm{dist}}$ (N)")
    ax.set_ylabel("Peak Angular Drop (deg)")
    ax.set_title("(c) Payload Disturbance Rejection Sweep")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.2)

    # (d) Sensor Noise Robustness (0.2% - 3.0% Gaussian noise)
    ax = axes[1, 1]
    for col_m, lbl, col in [("PID_RMSE", "Classical PID", PAL[3]),
                            ("FFPID_RMSE", "FF-PID-AW", PAL[0]),
                            ("SMC_RMSE", "SMC", PAL[2])]:
        ax.plot(df_noise_cl["Noise_pct"], df_noise_cl[col_m], "s-", color=col, lw=2.0, ms=5.5, label=lbl)
    ax.set_xlabel("Sensor Instrumentation Noise $\\sigma_{\\mathrm{noise}}$ (%)")
    ax.set_ylabel("Closed-Loop Tracking RMSE (deg)")
    ax.set_title("(d) Closed-Loop Noise Robustness")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.2)

    return _save(fig, os.path.join(out_dir, "Fig08_ClosedLoop_Material_Sensor_Cases.png"))


# ---------------------------------------------------------------------------
# Figure 9: 8-Model ML Benchmark, 5-Fold CV, Parity, Residuals & Convergence
# ---------------------------------------------------------------------------

def plot_fig09(ml_res, out_dir):
    set_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.8))
    plt.subplots_adjust(hspace=0.44, wspace=0.30)

    best = ml_res["best_model_name"]
    Y_te = ml_res["Y_test"]
    yp = ml_res["preds_test"][best]

    # (a) Multi-Output Normalized Parity Plot
    ax = axes[0, 0]
    for j, (t_sh, col) in enumerate(zip(TARGET_SHORT, PAL[:5])):
        mn, mx = Y_te[:, j].min(), Y_te[:, j].max()
        r2_j = ml_res["df_bench"][(ml_res["df_bench"]["Model"] == best) & (ml_res["df_bench"]["Target_Col"] == TARGET_COLS[j])]["R2"].values[0]
        ax.scatter((Y_te[:, j] - mn) / (mx - mn), (yp[:, j] - mn) / (mx - mn),
                   s=16, alpha=0.52, color=col, label=f"{t_sh} ($R^2={r2_j:.4f}$)")
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Ideal $y=x$")
    ax.set_xlabel("Normalized Exact Physics Value")
    ax.set_ylabel(f"Normalized {best} Prediction")
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.06)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.6)
    ax.set_title(f"(a) Held-Out Test Parity Plot ({best})")

    # (b) 5-Fold CV Mean R² Bar Chart (7 Models w/ Error Bars, LEGEND ABOVE BARS!)
    ax = axes[0, 1]
    cv_sum = ml_res["df_cv_summary"]
    cv_models = ["Poly-Ridge", "SVR (RBF)", "Random Forest", "XGBoost", "LightGBM", "CatBoost", "PyTorch ResMLP"]
    bcols = ["#7f7f7f", "#8c564b", "#1f77b4", "#2ca02c", "#ff7f0e", "#6A4C93", "#D62828"]
    x_i = np.arange(len(TARGET_LABELS))
    w = 0.115
    for k, (m, c) in enumerate(zip(cv_models, bcols)):
        means, stds = [], []
        for tl in TARGET_LABELS:
            row = cv_sum[(cv_sum["Model"] == m) & (cv_sum["Target"] == tl)].iloc[0]
            means.append(row["mean"])
            stds.append(row["std"])
        ax.bar(x_i + (k - 3) * w, means, w, yerr=stds, capsize=1.8, color=c, edgecolor="k", lw=0.4, label=m, error_kw=dict(lw=0.8))
    ax.set_xticks(x_i)
    ax.set_xticklabels(["Angle", "Force", "Sens.", "GF", "Stress"], fontsize=9.0)
    ax.set_ylabel("5-Fold CV $R^2$ (mean $\\pm$ SD)")
    ax.set_ylim(0.84, 1.012)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=True,
              facecolor="white", edgecolor="#cccccc", fontsize=6.9)
    ax.set_title("(b) 5-Fold CV Surrogate Benchmark", pad=42)

    # (c) Bending Angle Residuals + Normal Fit Inset-free QQ
    ax = axes[1, 0]
    res_a = Y_te[:, 0] - yp[:, 0]
    ax.hist(res_a, bins=30, color=PAL[0], edgecolor="white", alpha=0.82, density=True, label="Residuals")
    mu_r, sd_r = np.mean(res_a), np.std(res_a)
    xg = np.linspace(res_a.min(), res_a.max(), 200)
    ax.plot(xg, (1 / (sd_r * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((xg - mu_r) / sd_r) ** 2),
            color=PAL[1], lw=2.0, label=f"Gaussian ($\\mu={mu_r:.2f}^\\circ, \\sigma={sd_r:.2f}^\\circ$)")
    ax.axvline(0, color="k", ls="--", lw=1.1)
    ax.set_xlabel("Angle Residual, $\\theta_{\\mathrm{sim}} - \\theta_{\\mathrm{pred}}$ (deg)")
    ax.set_ylabel("Probability Density")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.9)
    ax.set_title(f"(c) Test Residual Distribution ({best}, MAE={np.mean(np.abs(res_a)):.2f}°)")

    # (d) ResMLP Leak-Free Train vs. Validation Loss Curve + Early Stop Marker
    ax = axes[1, 1]
    mb = ml_res["mlp_bundle"]
    eps_h = np.arange(1, len(mb["tr_hist"]) + 1)
    ax.semilogy(eps_h, mb["tr_hist"], "-", color=PAL[0], lw=2.0, label="Training MSE (70% Split)")
    ax.semilogy(eps_h, mb["va_hist"], "--", color=PAL[1], lw=2.0, label="Validation MSE (15% Split)")
    ax.axvline(mb["best_ep"], color=PAL[2], ls=":", lw=1.8, label=f"Best Checkpoint (Ep. {mb['best_ep']})")
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Standardized MSE Loss (log scale)")
    ax.set_title("(d) PyTorch ResMLP Convergence (Leak-Free Early Stopping)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.0)

    return _save(fig, os.path.join(out_dir, "Fig09_ML_Surrogate_Benchmark_CV.png"))


# ---------------------------------------------------------------------------
# Figure 10: Generalization (LOMO), UQ Calibration, Learning Curve & Ablation
# ---------------------------------------------------------------------------

def plot_fig10(ml_res, out_dir):
    set_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4))
    plt.subplots_adjust(hspace=0.42, wspace=0.30)

    # (a) LOMO Out-of-Distribution Generalization Heatmap
    ax = axes[0, 0]
    piv = ml_res["df_lomo"].pivot(index="Held_Out_Filler", columns="Target", values="R2")
    piv = piv.reindex(index=FILLER_LIST, columns=["Angle (°)", "Force (N)", "Sens. (kPa⁻¹)", "Stress (kPa)"])
    im = ax.imshow(piv.values, cmap="YlGnBu", aspect="auto", vmin=0.5, vmax=1.0)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Angle", "Force", "Sens.", "Stress"], fontsize=9.2)
    ax.set_yticks(range(len(FILLER_LIST)))
    ax.set_yticklabels(FILLER_LIST, fontsize=9.2)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.6,
                    fontweight="bold", color="white" if v > 0.78 else "black")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("Out-of-Class Test $R^2$", fontsize=9.0)
    ax.set_title("(a) Leave-One-Material-Class-Out (LOMO) Test")

    # (b) GPR & MC-Dropout 95% Predictive Interval Coverage
    ax = axes[0, 1]
    df_uq = ml_res["df_uq"]
    x_u = np.arange(len(df_uq))
    b1 = ax.bar(x_u - 0.19, df_uq["GPR_95_Cov_pct"], 0.36, color=PAL[0], edgecolor="k", lw=0.6, label="GPR Analytical $\\pm 1.96\\sigma$")
    b2 = ax.bar(x_u + 0.19, df_uq["ResMLP_MC_Cov_pct"], 0.36, color=PAL[3], edgecolor="k", lw=0.6, label="ResMLP MC-Dropout")
    ax.axhline(95.0, color=PAL[1], ls="--", lw=1.6, label="Nominal 95% Target")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 2.2, f"{h:.0f}%", ha="center", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x_u)
    ax.set_xticklabels(["Angle", "Force", "Sens.", "GF", "Stress"], fontsize=9.0)
    ax.set_ylabel("Empirical 95% PI Coverage (%)")
    ax.set_ylim(0, 118)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True,
              facecolor="white", edgecolor="#cccccc", fontsize=7.5)
    ax.set_title("(b) Uncertainty Quantification Calibration", pad=40)

    # (c) Dataset Size Learning Curve
    ax = axes[1, 0]
    lc = ml_res["df_lc"]
    ax.plot(lc["N_train"], lc["ResMLP_Mean_R2"], "o-", color=PAL[1], lw=2.2, ms=6.5, label="PyTorch ResMLP")
    ax.plot(lc["N_train"], lc["XGBoost_Mean_R2"], "s--", color=PAL[0], lw=2.0, ms=6, label="XGBoost")
    ax.set_xlabel("Training Dataset Size, $N_{\\mathrm{train}}$")
    ax.set_ylabel("Mean 5-Target Test $R^2$")
    ax.set_ylim(0.88, 1.005)
    ax.set_title("(c) Sample-Size Learning Curve")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.4)

    # (d) Noise Robustness & Physics-Feature Ablation
    ax = axes[1, 1]
    dn = ml_res["df_noise"]
    ax.plot(dn["Noise_pct"], dn["ResMLP_R2"], "o-", color=PAL[1], lw=2.2, ms=6, label="ResMLP (Raw 10 feat.)")
    ax.plot(dn["Noise_pct"], dn["XGBoost_R2"], "s--", color=PAL[0], lw=2.0, ms=5.8, label="XGBoost (Raw 10 feat.)")
    ab = ml_res["df_ablation"]
    r2_raw = ab.loc[ab["Config"].str.contains("Raw"), "Mean_R2"].values[0]
    r2_aug = ab.loc[ab["Config"].str.contains("Aug"), "Mean_R2"].values[0]
    ax.annotate(f"0% Test Noise Ablation:\nRaw 10: $R^2={r2_raw:.4f}$\nPhys-Aug 13: $R^2={r2_aug:.4f}$",
                xy=(0.15, r2_raw), xytext=(1.5, 0.960),
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#aaaaaa"),
                fontsize=7.9, color="#222")
    ax.set_xlabel("Added Test Measurement Noise $\\sigma$ (%)")
    ax.set_ylabel("Mean 5-Target Test $R^2$")
    ax.set_ylim(0.945, 1.003)
    ax.set_title("(d) Measurement Noise Robustness & Feature Ablation")
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.0)

    return _save(fig, os.path.join(out_dir, "Fig10_ML_Generalization_UQ_Ablation.png"))


# ---------------------------------------------------------------------------
# Figure 11: SHAP + Saltelli-Jansen Sobol Explainability (ALL Features Active!)
# ---------------------------------------------------------------------------

def plot_fig11(ml_res, out_dir):
    set_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.8))
    plt.subplots_adjust(hspace=0.42, wspace=0.34)

    feat_pretty = [
        "$T_{\\mathrm{cure}}$", "Mix Ratio", "527 Blend", "Filler Type", "Filler wt%",
        "$t_{\\mathrm{wall}}$", "$h_{\\mathrm{chamber}}$", "$N_{\\mathrm{chambers}}$", "Pressure $P$", "Pitch $p_\\mu$",
    ]

    # (a) Normalized SHAP Mean |phi| Matrix across ALL 5 targets
    ax = axes[0, 0]
    mat = ml_res["shap_mean_mat"]
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=0.65)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["Angle", "Force", "Sens.", "GF", "Stress"], fontsize=8.8)
    ax.set_yticks(range(len(feat_pretty)))
    ax.set_yticklabels(feat_pretty, fontsize=8.8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.6,
                    fontweight="bold", color="white" if v > 0.34 else "black")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("Normalized Mean $|\\mathrm{SHAP}|$", fontsize=8.8)
    ax.set_title("(a) SHAP Global Importance Matrix (All Features Active)")

    # (b) Custom crisp SHAP Beeswarm for Bending Angle (zero overlap!)
    ax = axes[0, 1]
    sv = ml_res["shap_values_angle"]
    Xs = ml_res["X_shap"]
    order = np.argsort(np.mean(np.abs(sv), axis=0))  # ascending (top feature at top)
    rng = np.random.default_rng(42)
    for pos, fi in enumerate(order):
        vals = sv[:, fi]
        fv = Xs[:, fi]
        fnorm = (fv - fv.min()) / max(fv.max() - fv.min(), 1e-9)
        jitter = rng.uniform(-0.26, 0.26, size=len(vals))
        sc = ax.scatter(vals, np.full_like(vals, pos) + jitter, c=fnorm, cmap="coolwarm",
                        s=11, alpha=0.72, edgecolors="none", vmin=0, vmax=1)
    ax.axvline(0, color="k", lw=0.9, ls="--")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([feat_pretty[i] for i in order], fontsize=8.6)
    ax.set_xlabel("SHAP Value (Impact on Bending Angle, deg)")
    cb2 = fig.colorbar(sc, ax=ax, pad=0.02)
    cb2.set_ticks([0, 0.5, 1])
    cb2.set_ticklabels(["Low", "Mid", "High"])
    cb2.set_label("Normalized Feature Value", fontsize=8.4)
    ax.set_title("(b) SHAP Beeswarm: Bending Angle Drivers")

    # (c) Saltelli-Jansen Sobol Indices (S1 vs ST) for Bending Angle
    ax = axes[1, 0]
    ds = ml_res["df_sobol"].copy()
    ds["Pretty"] = feat_pretty
    ds = ds.sort_values("ST_Angle", ascending=True)
    y_i = np.arange(len(ds))
    ax.barh(y_i - 0.18, ds["S1_Angle"], 0.35, color=PAL[0], edgecolor="k", lw=0.4, label="First-Order $S_1$")
    ax.barh(y_i + 0.18, ds["ST_Angle"], 0.35, color=PAL[3], edgecolor="k", lw=0.4, label="Total-Order $S_T$")
    ax.set_yticks(y_i)
    ax.set_yticklabels(ds["Pretty"], fontsize=8.6)
    ax.set_xlabel("Sobol Sensitivity Index (Bending Angle)")
    ax.set_xlim(0, min(1.05, max(ds["ST_Angle"].max() * 1.25, 0.45)))
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.0)
    ax.set_title("(c) Saltelli–Jansen Sobol Variance Sensitivity")

    # (d) SHAP Dependence Plot: Pressure P colored by Wall Thickness t_w
    ax = axes[1, 1]
    p_vals = Xs[:, 8]
    tw_vals = Xs[:, 5]
    sc3 = ax.scatter(p_vals, sv[:, 8], c=tw_vals, cmap="viridis", s=26, alpha=0.85, edgecolor="k", lw=0.25)
    cb3 = fig.colorbar(sc3, ax=ax, pad=0.02)
    cb3.set_label("Wall Thickness, $t_w$ (mm)", fontsize=8.8)
    ax.axhline(0, color="k", ls="--", lw=0.8)
    ax.set_xlabel("Applied Pneumatic Pressure, $P$ (kPa)")
    ax.set_ylabel("SHAP Impact on $\\theta$ (deg)")
    ax.set_title("(d) Feature Interaction: Pressure $P$ vs. Wall Thickness $t_w$")

    return _save(fig, os.path.join(out_dir, "Fig11_SHAP_Sobol_Explainability.png"))


# ---------------------------------------------------------------------------
# Figure 12: NSGA-II Pareto Front & 4 Verified Application Optimal Designs
# ---------------------------------------------------------------------------

def plot_fig12(ml_res, df_ml, out_dir):
    set_pub_style()
    fig = plt.figure(figsize=(13.6, 9.6))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.32)

    df_pf = ml_res["pareto"]["df_pareto"]
    df_sel = ml_res["pareto"]["df_selected"]
    app_cols = [PAL[2], PAL[0], PAL[4], PAL[1]]
    app_mk = ["*", "D", "^", "s"]

    # (a) Angle vs Force Pareto Front vs Feasible LHS Population
    ax = fig.add_subplot(gs[0, 0])
    feas = df_ml[df_ml["Safety_Factor"] >= 2.0]
    ax.scatter(feas["Bending_Angle_deg"], feas["Blocked_Force_N"], s=8, color="#cbd5e1", alpha=0.55, label="LHS Feasible ($SF\\geq 2$)")
    sc = ax.scatter(df_pf["Phys_Angle"], df_pf["Phys_Force"], c=df_pf["Phys_Sens"], cmap="plasma",
                    s=36, edgecolor="k", lw=0.3, zorder=4, label="NSGA-II Pareto Front")
    for k, r in df_sel.iterrows():
        ax.scatter([r["Phys_Angle"]], [r["Phys_Force"]], s=180 if k == 0 else 95,
                   color=app_cols[k], marker=app_mk[k], edgecolor="k", lw=0.9, zorder=6, label=r["Application"])
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("Sensor Sensitivity $S$ (kPa$^{-1}$)", fontsize=8.4)
    ax.set_xlabel("Bending Angle, $\\theta$ (deg)")
    ax.set_ylabel("Blocked Tip Force, $F_b$ (N)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=3, frameon=True,
              facecolor="white", edgecolor="#cccccc", fontsize=6.9)
    ax.set_title("(a) NSGA-II Pareto Front: $\\theta$ vs. $F_b$", pad=42)

    # (b) Force vs Peak Wall Stress (Safety Constraint Boundary)
    ax = fig.add_subplot(gs[0, 1])
    sc2 = ax.scatter(df_pf["Phys_Stress"], df_pf["Phys_Force"], c=df_pf["Safety_Factor"], cmap="RdYlGn",
                     s=38, edgecolor="k", lw=0.3, vmin=2.0, vmax=25.0, zorder=4)
    for k, r in df_sel.iterrows():
        ax.scatter([r["Phys_Stress"]], [r["Phys_Force"]], s=180 if k == 0 else 95,
                   color=app_cols[k], marker=app_mk[k], edgecolor="k", lw=0.9, zorder=6, label=r["Application"])
    ax.axvline(240.0, color=PAL[1], ls="--", lw=1.6, label="Stress Limit (240 kPa)")
    cb2 = fig.colorbar(sc2, ax=ax, pad=0.02)
    cb2.set_label("Safety Factor, $UTS/\\sigma_{vM}$", fontsize=8.4)
    ax.set_xlabel("Peak Wall von Mises Stress, $\\sigma_{vM}$ (kPa)")
    ax.set_ylabel("Blocked Tip Force, $F_b$ (N)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.4)
    ax.set_title("(b) Stress-Constrained Trade-Off Surface")

    # (c) Radar Chart comparing 4 Application-Optimal Designs
    ax = fig.add_subplot(gs[1, 0], projection="polar")
    cats = ["Angle\n$\\theta$", "Force\n$F_b$", "Cap. Sens.\n$S$", "Strain\n$GF$", "Safety\n$SF$"]
    ang = np.linspace(0, 2 * np.pi, len(cats), endpoint=False).tolist()
    ang += ang[:1]
    mx_th = max(df_sel["Phys_Angle"].max(), 1.0)
    mx_fb = max(df_sel["Phys_Force"].max(), 1.0)
    mx_sc = max(df_sel["Phys_Sens"].max(), 1.0)
    mx_gf = max(df_sel["Phys_GF"].max(), 1.0)
    mx_sf = max(df_sel["Safety_Factor"].max(), 1.0)
    for k, r in df_sel.iterrows():
        vals = [r["Phys_Angle"]/mx_th, r["Phys_Force"]/mx_fb, r["Phys_Sens"]/mx_sc,
                r["Phys_GF"]/mx_gf, r["Safety_Factor"]/mx_sf]
        vals += vals[:1]
        ax.plot(ang, vals, color=app_cols[k], lw=2.0, label=r["Application"])
        ax.fill(ang, vals, color=app_cols[k], alpha=0.10)
    ax.set_xticks(ang[:-1])
    ax.set_xticklabels(cats, fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.0"], fontsize=6.8, color="#555")
    ax.legend(loc="center left", bbox_to_anchor=(1.12, 0.5), frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.6)
    ax.set_title("(c) Normalized Performance Profile", pad=16)

    # (d) Exact Physics Verification Relative Error (%) across 4 Designs
    ax = fig.add_subplot(gs[1, 1])
    x_a = np.arange(len(df_sel))
    w = 0.20
    for k, (col_e, lbl, c) in enumerate([
        ("Err_Angle_pct", "Angle", PAL[0]),
        ("Err_Force_pct", "Force", PAL[2]),
        ("Err_Sens_pct", "Sens.", PAL[4]),
        ("Err_Stress_pct", "Stress", PAL[3]),
    ]):
        ax.bar(x_a + (k - 1.5) * w, df_sel[col_e], w, color=c, edgecolor="k", lw=0.4, label=lbl)
    ax.axhline(5.0, color=PAL[1], ls="--", lw=1.3, label="5% Threshold")
    ax.set_xticks(x_a)
    ax.set_xticklabels([a.replace(" ", "\n") for a in df_sel["Application"]], fontsize=7.8)
    ax.set_ylabel("ML vs. Exact Physics Error (%)")
    ax.set_ylim(0, max(6.2, float(df_sel[["Err_Angle_pct", "Err_Force_pct", "Err_Sens_pct", "Err_Stress_pct"]].values.max()) * 1.25))
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.3, ncol=2)
    ax.set_title("(d) Surrogate-to-Physics Verification Error")

    return _save(fig, os.path.join(out_dir, "Fig12_NSGAII_Pareto_Inverse_Design.png"))


# ---------------------------------------------------------------------------
# Graphical Abstract (High-Impact Visual Summary with ACTUAL Numerical Results)
# ---------------------------------------------------------------------------

def plot_graphical_abstract(df_mat, df_val, ml_res, df_ctrl, out_dir):
    set_pub_style()
    fig = plt.figure(figsize=(14.0, 5.6), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    # Clean header strip
    ax.add_patch(Rectangle((0, 4.78), 14, 0.82, facecolor="#0B3954", edgecolor="none"))
    ax.text(7.0, 5.26, "PDMS Soft Sensors & Pneumatic Actuators: Multiphysics, Closed-Loop Control & ML Inverse Design",
            ha="center", va="center", color="white", fontsize=13.5, fontweight="bold")
    ax.text(7.0, 4.95, f"{len(df_mat)} Material Formulations  |  4 Nanocomposite Fillers  |  {len(df_val)} Literature Benchmarks  |  8 ML Surrogates + NSGA-II Pareto Optimization",
            ha="center", va="center", color="#D8ECF8", fontsize=9.3)

    best = ml_res["best_model_name"]
    best_r2 = ml_res["df_bench"][ml_res["df_bench"]["Model"] == best]["R2"].mean()
    ff_rmse = df_ctrl[df_ctrl["Controller"] == "FF-PID-AW"]["RMSE_deg"].values[0]
    speedup = ml_res["speedup_x"]
    mean_verr = df_val["Rel_Err_pct"].mean()
    sel = ml_res["pareto"]["df_selected"]
    n_pf = len(ml_res["pareto"]["df_pareto"])

    cards = [
        (0.28, 0.45, 2.95, 3.95, "#F0F6FA", "#0B4F6C", "1. Material Matrix",
         ["• 16 PDMS/Silicone Formulations",
          "• Sylgard 184: 25–200 °C, 5:1–20:1",
          "• 184:527 Blends (2.5-dec. $E$)",
          "• Ecoflex 00-30/50, Dragon Skin",
          "• MWCNT, GNP, CB, AgNW, BaTiO$_3$",
          "• Halpin–Tsai + Bruggeman EMT"],
         "E = 0.069–3.6 MPa | εᵣ = 2.7–7.6"),
        (3.68, 0.45, 3.05, 3.95, "#F8F3F2", "#B5382A", "2. Coupled Multiphysics",
         ["• 4 Hyperelastic Laws + Prony",
          "• Boltzmann + Mullins Softening",
          "• $C^\\infty$ Cap. Sensor (4 Geom.)",
          "• Simmons Tunneling Strain Sensor",
          "• PneuNet 3D $\\sigma_{vM}$ & Coil Limit",
          "• Bi-Material Graded Actuators"],
         f"22 Benchmarks | Mean Err = {mean_verr:.2f}%"),
        (7.18, 0.45, 3.05, 3.95, "#F2F8F6", "#1F7A6F", "3. Closed-Loop Control",
         ["• Dorsal Strain & Cap. Feedback",
          "• Open-Loop, PID, FF-PID-AW, SMC",
          "• 6 Materials × 4 Sensor Modes",
          "• Payload Dist. (0.5–2.0 N)",
          "• Noise Sweep (0.2–3.0%)",
          "• Derivative-Kick Eliminated"],
         f"FF-PID-AW RMSE = {ff_rmse:.2f}°"),
        (10.68, 0.45, 3.04, 3.95, "#F6F3FA", "#5B3E8E", "4. ML & NSGA-II Design",
         ["• N = 4,000 LHS (Leak-Free 70/15/15)",
          "• 8 Models, 5-Fold CV, LOMO, UQ",
          "• SHAP + Saltelli–Jansen Sobol",
          f"• {n_pf} Verified Pareto Designs",
          "• 4 App.-Optimal Solutions",
          "• Exact Physics Verification"],
         f"{best}: R²={best_r2:.4f} | {speedup:.0f}× Faster"),
    ]

    for x, y, w, h, fc, ec, title, bullets, footer in cards:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
                                    facecolor=fc, edgecolor=ec, lw=2.0))
        ax.add_patch(FancyBboxPatch((x + 0.08, y + h - 0.62), w - 0.16, 0.52,
                                    boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=ec, edgecolor="none"))
        ax.text(x + w / 2, y + h - 0.36, title, ha="center", va="center",
                color="white", fontsize=10.8, fontweight="bold")
        for bi, btxt in enumerate(bullets):
            ax.text(x + 0.14, y + h - 0.96 - bi * 0.36, btxt, ha="left", va="center",
                    color="#1F2933", fontsize=8.4)
        ax.add_patch(FancyBboxPatch((x + 0.10, y + 0.14), w - 0.20, 0.48,
                                    boxstyle="round,pad=0.02,rounding_size=0.07",
                                    facecolor="white", edgecolor=ec, lw=1.2))
        ax.text(x + w / 2, y + 0.38, footer, ha="center", va="center",
                color=ec, fontsize=8.1, fontweight="bold")

    # Clean directional arrows between cards
    for ax_x in [3.29, 6.79, 10.29]:
        ax.add_patch(FancyArrowPatch((ax_x, 2.45), (ax_x + 0.33, 2.45),
                                     arrowstyle="-|>,head_length=8,head_width=5",
                                     lw=2.2, color="#334E68"))

    # Bottom concise takeaway strip
    ax.add_patch(Rectangle((0, 0), 14, 0.30, facecolor="#EAF2F8", edgecolor="none"))
    ax.text(7.0, 0.15,
            f"Optimal Verified Designs: Biomedical Gripper ({sel.iloc[0]['Phys_Angle']:.0f}°, {sel.iloc[0]['Phys_Force']:.1f} N)  |  "
            f"High-Force Finger ({sel.iloc[1]['Phys_Force']:.1f} N, SF={sel.iloc[1]['Safety_Factor']:.1f})  |  "
            f"Wearable e-Skin (S={sel.iloc[2]['Phys_Sens']:.2f} kPa⁻¹)  |  "
            f"Proprioceptive Arm (GF={sel.iloc[3]['Phys_GF']:.1f})",
            ha="center", va="center", color="#0B3954", fontsize=8.2, fontweight="bold")

    return _save(fig, os.path.join(out_dir, "GA_Graphical_Abstract.png"))


# ---------------------------------------------------------------------------
# Supplementary Figures S1 & S2
# ---------------------------------------------------------------------------

def plot_figs_supp(df_mat, gains, out_dir):
    set_pub_style()
    paths = []

    # Fig S1: Ashby Material Selection Charts (3 panels)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9))
    plt.subplots_adjust(wspace=0.32)
    cls_cols = {
        "Neat Cure-T": PAL[0], "Stoichiometry": PAL[3], "PDMS Blend": PAL[2],
        "Soft Silicone": PAL[4], "Nanocomposite": PAL[1],
    }
    ax = axes[0]
    for cls, grp in df_mat.groupby("Class"):
        ax.loglog(grp["E_MPa"], grp["UTS_MPa"], "o", color=cls_cols[cls], ms=8, markeredgecolor="k", mew=0.6, label=cls)
    for _, r in df_mat.iterrows():
        ax.annotate(r["ID"], (r["E_MPa"], r["UTS_MPa"]), xytext=(4, 3), textcoords="offset points", fontsize=6.5)
    ax.set_xlabel("Young's Modulus, $E$ (MPa)")
    ax.set_ylabel("Ultimate Tensile Strength, $UTS$ (MPa)")
    ax.set_title("(a) Ashby Map: $UTS$ vs. $E$")
    ax.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#ccc")

    ax = axes[1]
    for cls, grp in df_mat.groupby("Class"):
        ax.semilogx(grp["E_MPa"], grp["eps_r"], "s", color=cls_cols[cls], ms=8, markeredgecolor="k", mew=0.6, label=cls)
    for _, r in df_mat.iterrows():
        ax.annotate(r["ID"], (r["E_MPa"], r["eps_r"]), xytext=(4, 3), textcoords="offset points", fontsize=6.5)
    ax.set_xlabel("Young's Modulus, $E$ (MPa)")
    ax.set_ylabel("Relative Permittivity, $\\varepsilon_r$")
    ax.set_title("(b) Dielectric Constant vs. Stiffness")

    ax = axes[2]
    for cls, grp in df_mat.groupby("Class"):
        ax.loglog(grp["E_MPa"], grp["Elong_pct"], "^", color=cls_cols[cls], ms=8, markeredgecolor="k", mew=0.6, label=cls)
    for _, r in df_mat.iterrows():
        ax.annotate(r["ID"], (r["E_MPa"], r["Elong_pct"]), xytext=(4, 3), textcoords="offset points", fontsize=6.5)
    ax.set_xlabel("Young's Modulus, $E$ (MPa)")
    ax.set_ylabel("Elongation at Break (%)")
    ax.set_title("(c) Stretchability vs. Stiffness")
    paths.append(_save(fig, os.path.join(out_dir, "FigS1_Material_Ashby_Maps.png")))

    # Fig S2: All 16 Materials × 5 Pressure Levels Actuator Performance Heatmaps
    Ps = [10, 20, 30, 40, 50]
    th_m = np.zeros((len(df_mat), len(Ps)))
    sf_m = np.zeros((len(df_mat), len(Ps)))
    for i, r in df_mat.iterrows():
        for j, pv in enumerate(Ps):
            res = solve_pneunet_actuator(pv, E_MPa=r["E_MPa"], t_w_mm=2.0, h_c_mm=16.0, w_c_mm=20.0,
                                         N_c=14, L_act_mm=130.0, UTS_MPa=r["UTS_MPa"],
                                         architecture="nested", arch_gain=gains["g_lv"])
            th_m[i, j] = res["theta_deg"]
            sf_m[i, j] = min(res["safety_factor"], 30.0)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 7.6))
    plt.subplots_adjust(wspace=0.45)
    im1 = axes[0].imshow(th_m, cmap="viridis", aspect="auto", vmin=0, vmax=355)
    im2 = axes[1].imshow(sf_m, cmap="RdYlGn", aspect="auto", vmin=0, vmax=25)
    for ax, mat, fmt, title, cbl, im in [
        (axes[0], th_m, "{:.0f}°", "(a) Bending Angle Across All 16 Formulations", "Angle $\\theta$ (deg)", im1),
        (axes[1], sf_m, "{:.1f}", "(b) Burst Safety Factor ($UTS/\\sigma_{vM}$)", "Safety Factor", im2),
    ]:
        ax.set_xticks(range(len(Ps)))
        ax.set_xticklabels([f"{p} kPa" for p in Ps], fontsize=8.8)
        ax.set_yticks(range(len(df_mat)))
        ax.set_yticklabels(df_mat["Short"].values, fontsize=8.2)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                dark = (v > 180 if ax is axes[0] else (v > 7 and v < 21))
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7.0,
                        fontweight="bold", color="white" if (ax is axes[0] and v < 150) else "black")
        cb = fig.colorbar(im, ax=ax, pad=0.02)
        cb.set_label(cbl, fontsize=8.8)
        ax.set_title(title)
    paths.append(_save(fig, os.path.join(out_dir, "FigS2_All_Cases_Sensitivity_Grid.png")))
    return paths


# ---------------------------------------------------------------------------
# 4 Geometrically Accurate, Non-Overlapping Animations (GIF + MP4 + Keyframes)
# ---------------------------------------------------------------------------

def generate_all_animations(gains, anim_dir, fig_dir):
    set_pub_style()
    n_frames = 36
    s_body = np.linspace(0, 130.0, 96)
    t_ph = np.linspace(0, 2 * np.pi, n_frames, endpoint=False)
    P_anim = 22.5 * (1.0 - np.cos(t_ph))
    t_disp = np.linspace(0, 4.0, n_frames)

    # --- ANIMATION 1: 2D Multi-Material Coupled PneuNet (CONVEX OUTER CHAMBERS!) + Sensors ---
    mats_a1 = [
        ("20:1 Soft (0.62 MPa)", 0.62, PAL[1]),
        ("15:1 Soft (1.13 MPa)", 1.13, PAL[3]),
        ("10:1 Std (2.05 MPa)", 2.05, PAL[0]),
        ("Dragon Skin 10", 0.17, PAL[2]),
    ]
    th_hist_m = {lbl: [] for lbl, _, _ in mats_a1}
    dR_hist = []
    dC_hist = []
    for p in P_anim:
        for lbl, Em, _ in mats_a1:
            rr = solve_pneunet_actuator(p, E_MPa=Em, t_w_mm=2.0, h_c_mm=16.0, w_c_mm=20.0,
                                        N_c=14, L_act_mm=130.0, architecture="nested", arch_gain=gains["g_lv"])
            th_hist_m[lbl].append(rr["theta_deg"])
        r_ref = solve_pneunet_actuator(p, E_MPa=1.13, t_w_mm=2.0, h_c_mm=16.0, w_c_mm=20.0,
                                       N_c=14, L_act_mm=130.0, architecture="nested", arch_gain=gains["g_lv"])
        dR_hist.append(float(piezoresistive_sensor_response(r_ref["kappa"] * 0.0085, 2.5, "MWCNT", 1.13)))
        dC_hist.append(float(capacitive_sensor_response(p * 0.18, "pyramidal", 1.13, 6.0, 2.72)[0]))

    cmap_s = cm.plasma
    norm_s = colors.Normalize(vmin=0, vmax=340)
    frames_1 = []
    for idx in range(n_frames):
        p = P_anim[idx]
        r_ref = solve_pneunet_actuator(p, E_MPa=1.13, t_w_mm=2.0, h_c_mm=16.0, w_c_mm=20.0,
                                       N_c=14, L_act_mm=130.0, architecture="nested", arch_gain=gains["g_lv"])
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.7), dpi=115)
        plt.subplots_adjust(wspace=0.30, left=0.07, right=0.96, top=0.84, bottom=0.14)

        # Draw baseline 15:1 PneuNet with chambers strictly on OUTER CONVEX arc!
        h_bulge = 16.0 + 0.09 * p
        xb, yb, xt, yt, nx, ny = _pneunet_finger_coords(s_body, r_ref["kappa"], h_bulge, curl_down=True)
        # Subtle chamber ribs modulating outer profile
        rib = 1.6 * (np.sin(np.pi * s_body / (130.0 / 12.0)) ** 2) * (0.25 + 0.75 * p / 45.0)
        xt_r, yt_r = xt + rib * nx, yt + rib * ny
        px = np.concatenate([xb, xt_r[::-1]])
        py = np.concatenate([yb, yt_r[::-1]])
        ax1.fill(px, py, color=cmap_s(norm_s(r_ref["sigma_vM_kPa"])), alpha=0.88, edgecolor="#222", lw=1.1)
        ax1.plot(xb, yb, color="#111111", lw=3.2, label="Strain-Limiting Layer")
        # Draw inner chamber cavity divider walls
        for ci in np.linspace(8, 88, 12, dtype=int):
            ax1.plot([xb[ci], xt_r[ci]], [yb[ci], yt_r[ci]], color="white", lw=1.1, alpha=0.85)
        # Fixed base mount
        ax1.add_patch(Rectangle((-9, -6), 9, 26, facecolor="#444", edgecolor="k", lw=1.0))

        ax1.set_xlim(-65, 148)
        ax1.set_ylim(-115, 42)
        ax1.set_aspect("equal")
        ax1.set_xlabel("x (mm)")
        ax1.set_ylabel("y (mm)")
        ax1.set_title(f"15:1 PDMS PneuNet | P = {p:.1f} kPa | $\\theta$ = {r_ref['theta_deg']:.1f}°", pad=8)
        ax1.text(142, -109, f"$F_b$ = {r_ref['F_blocked']:.2f} N\n$\\sigma_{{vM}}$ = {r_ref['sigma_vM_kPa']:.0f} kPa",
                 ha="right", va="bottom", fontsize=8.4,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#aaa"))
        sm = cm.ScalarMappable(cmap=cmap_s, norm=norm_s)
        cbar = fig.colorbar(sm, ax=ax1, fraction=0.042, pad=0.025)
        cbar.set_label("$\\sigma_{vM}$ (kPa)", fontsize=8.2)

        # Right: Live synchronized bending angle + sensors (normalized cleanly)
        ax2.plot(t_disp, dR_hist, "-", color=PAL[1], lw=1.3, alpha=0.25)
        ax2.plot(t_disp[:idx+1], dR_hist[:idx+1], "-", color=PAL[1], lw=2.3, label="MWCNT $\\Delta R/R_0$")
        ax2.scatter([t_disp[idx]], [dR_hist[idx]], color=PAL[1], s=48, zorder=5)
        ax2.plot(t_disp, dC_hist, "--", color=PAL[0], lw=1.3, alpha=0.25)
        ax2.plot(t_disp[:idx+1], dC_hist[:idx+1], "--", color=PAL[0], lw=2.3, label="Pyramid $\\Delta C/C_0$")
        ax2.scatter([t_disp[idx]], [dC_hist[idx]], color=PAL[0], s=48, zorder=5)
        ax2.set_xlim(0, 4.0)
        ax2.set_ylim(-0.08, max(max(dR_hist), max(dC_hist)) * 1.24)
        ax2.set_xlabel("Cycle Time, $t$ (s)")
        ax2.set_ylabel("Sensor Output Signal")
        ax2.set_title("Synchronized Embedded Sensor Signals", pad=8)
        ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=True,
                   facecolor="white", edgecolor="#ccc", fontsize=7.8)

        fig.suptitle("Coupled 2D PneuNet Bending (Convex Dorsal Chambers) & Live Sensors", fontsize=11.5, fontweight="bold", y=0.96)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="white")
        plt.close(fig)
        buf.seek(0)
        frames_1.append(PILImage.open(buf).copy())

    a1_gif, a1_mp4 = _save_anim(
        frames_1,
        os.path.join(anim_dir, "Anim1_2D_MultiMaterial_PneuNet_Sensors.gif"),
        os.path.join(anim_dir, "Anim1_2D_MultiMaterial_PneuNet_Sensors.mp4"),
        fps=11,
        keyframe_path=os.path.join(fig_dir, "FigS3_Animation1_Keyframes.png"),
        keyframe_titles=[f"t={t_disp[i]:.2f}s | P={P_anim[i]:.1f} kPa" for i in np.linspace(0, n_frames-1, 6, dtype=int)],
    )

    # --- ANIMATION 2: 3D Spatial PneuNet Bending (OUTER CONVEX + COLORBAR + NO CLIPPING!) ---
    frames_2 = []
    tx3, ty3, tz3 = [], [], []
    s_3d = np.linspace(0, 130.0, 48)
    z_3d = np.linspace(-10.0, 10.0, 8)
    S3, Z3 = np.meshgrid(s_3d, z_3d)
    norm_e = colors.Normalize(vmin=0, vmax=60)
    cmap_e = cm.viridis

    for idx in range(n_frames):
        p = P_anim[idx]
        r_ref = solve_pneunet_actuator(p, E_MPa=1.13, t_w_mm=2.0, h_c_mm=16.0, w_c_mm=20.0,
                                       N_c=14, L_act_mm=130.0, architecture="nested", arch_gain=gains["g_lv"])
        h_loc = 16.0 + 0.08 * p + 1.8 * (np.sin(np.pi * S3 / (130.0 / 12.0)) ** 2) * (0.25 + 0.75 * p / 45.0)
        Xb, Yb, Xt, Yt, _, _ = _pneunet_finger_coords(S3, r_ref["kappa"], h_loc, curl_down=True)

        fig = plt.figure(figsize=(8.6, 5.8), dpi=115)
        ax = fig.add_axes([0.04, 0.08, 0.78, 0.80], projection="3d")
        ax.set_facecolor("white")

        d_strain = r_ref["kappa"] * 0.016 * 100.0 * (0.75 + 0.25 * np.cos(np.pi * S3 / 130.0))
        fcol = cmap_e(np.clip(d_strain / 60.0, 0, 1))
        ax.plot_surface(Xt, Z3, Yt, facecolors=fcol, shade=True, alpha=0.94, lw=0.22, edgecolor="#333")
        ax.plot_surface(Xb, Z3, Yb, color="#222222", alpha=0.92, lw=0)

        # Side walls closing the 3D solid body
        for z_idx in (0, -1):
            X_side = np.vstack([Xb[z_idx], Xt[z_idx]])
            Z_side = np.vstack([Z3[z_idx], Z3[z_idx]])
            Y_side = np.vstack([Yb[z_idx], Yt[z_idx]])
            ax.plot_surface(X_side, Z_side, Y_side, color=cmap_e(np.clip(r_ref["kappa"]*1.6/60.0, 0, 1)), alpha=0.72, lw=0)

        tx3.append(Xb[0, -1]); ty3.append(0.0); tz3.append(Yb[0, -1])
        ax.plot(tx3, ty3, tz3, "r--", lw=2.0, label="3D Tip Trajectory")
        ax.scatter([Xb[0, -1]], [0.0], [Yb[0, -1]], color="#D62828", s=45)

        ax.set_xlim(-55, 138)
        ax.set_ylim(-32, 32)
        ax.set_zlim(-112, 32)
        ax.set_xlabel("X Length (mm)", labelpad=8)
        ax.set_ylabel("Z Width (mm)", labelpad=8)
        ax.set_zlabel("Y Deflection (mm)", labelpad=8)
        ax.view_init(elev=22, azim=-52)
        ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")

        cax = fig.add_axes([0.86, 0.22, 0.028, 0.56])
        sm = cm.ScalarMappable(cmap=cmap_e, norm=norm_e)
        cb = fig.colorbar(sm, cax=cax)
        cb.set_label("Dorsal Axial Strain $\\varepsilon$ (%)", fontsize=8.8)

        fig.suptitle(f"3D PDMS PneuNet Actuator  |  P = {p:.1f} kPa  |  $\\theta$ = {r_ref['theta_deg']:.1f}°  |  $\\varepsilon_{{max}}$ = {r_ref['kappa']*1.6:.1f}%",
                     fontsize=10.8, fontweight="bold", y=0.95)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="white")
        plt.close(fig)
        buf.seek(0)
        frames_2.append(PILImage.open(buf).copy())

    a2_gif, a2_mp4 = _save_anim(
        frames_2,
        os.path.join(anim_dir, "Anim2_3D_Spatial_PneuNet_Strain.gif"),
        os.path.join(anim_dir, "Anim2_3D_Spatial_PneuNet_Strain.mp4"),
        fps=11,
        keyframe_path=os.path.join(fig_dir, "FigS4_Animation2_Keyframes.png"),
        keyframe_titles=[f"t={t_disp[i]:.2f}s | P={P_anim[i]:.1f} kPa" for i in np.linspace(0, n_frames-1, 6, dtype=int)],
    )

    # --- ANIMATION 3: Closed-Loop FF-PID-AW Tracking + Animated Disturbance Arrow ---
    cl_d = run_closed_loop_sim(controller="FF-PID-AW", E_MPa=1.15, architecture="nested",
                               arch_gain=gains["g_lv"], sensor_type="MWCNT", filler_wt=2.5,
                               disturbance_N=1.5, seed=42)
    idxs3 = np.linspace(0, len(cl_d["t"]) - 1, 40, dtype=int)
    frames_3 = []
    for k_i, ti_idx in enumerate(idxs3):
        tc = cl_d["t"][ti_idx]
        th_a = cl_d["theta_act"][ti_idx]
        th_r = cl_d["theta_ref"][ti_idx]
        pc = cl_d["P_cmd"][ti_idx]
        kap_a = np.radians(th_a) / 0.130
        kap_r = np.radians(th_r) / 0.130

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=115)
        plt.subplots_adjust(wspace=0.30, left=0.07, right=0.96, top=0.83, bottom=0.14)

        # Reference ghost finger
        xrb, yrb, xrt, yrt, _, _ = _pneunet_finger_coords(s_body, kap_r, 16.0, curl_down=True)
        ax1.plot(np.concatenate([xrb, xrt[::-1], [xrb[0]]]),
                 np.concatenate([yrb, yrt[::-1], [yrb[0]]]),
                 "--", color="#666666", lw=1.4, label="Target Pose $\\theta_{\\mathrm{ref}}$")
        # Actual finger
        xab, yab, xat, yat, _, _ = _pneunet_finger_coords(s_body, kap_a, 16.0, curl_down=True)
        ax1.fill(np.concatenate([xab, xat[::-1]]), np.concatenate([yab, yat[::-1]]),
                 color=PAL[0], alpha=0.80, edgecolor="#111", lw=1.1, label="Actual Pose $\\theta(t)$")
        ax1.plot(xab, yab, "k-", lw=2.8)
        # Disturbance arrow when 6.0 <= tc <= 6.8 s
        if 6.0 <= tc <= 6.8:
            ax1.annotate("1.5 N Load!", xy=(xab[-1], yab[-1]), xytext=(xab[-1] + 24, yab[-1] + 28),
                         arrowprops=dict(arrowstyle="-|>", color=PAL[1], lw=2.4),
                         fontsize=8.8, color=PAL[1], fontweight="bold")
        ax1.set_xlim(-60, 148)
        ax1.set_ylim(-112, 42)
        ax1.set_aspect("equal")
        ax1.set_xlabel("x (mm)")
        ax1.set_ylabel("y (mm)")
        ax1.set_title(f"Pose @ t={tc:.2f} s | P={pc:.1f} kPa")
        ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#ccc", fontsize=7.6)

        ax2.plot(cl_d["t"], cl_d["theta_ref"], "k--", lw=1.3, label="Ref. $\\theta_{\\mathrm{ref}}$")
        ax2.plot(cl_d["t"][:ti_idx+1], cl_d["theta_act"][:ti_idx+1], "-", color=PAL[0], lw=2.1, label="Actual $\\theta(t)$")
        ax2.scatter([tc], [th_a], color=PAL[1], s=48, zorder=5)
        ax2.axvspan(6.0, 6.8, color="#ffe0e0", alpha=0.7, label="1.5 N Load")
        ax2.set_xlim(0, 12.0)
        ax2.set_ylim(-8, 178)
        ax2.set_xlabel("Time, $t$ (s)")
        ax2.set_ylabel("Bending Angle, $\\theta$ (deg)")
        ax2.set_title(f"FF-PID-AW Tracking (Err = {th_r - th_a:+.1f}°)")
        ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#ccc", fontsize=7.6)

        fig.suptitle("Closed-Loop Sensor-Integrated PneuNet Co-Simulation & Disturbance Rejection",
                     fontsize=11.3, fontweight="bold", y=0.96)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="white")
        plt.close(fig)
        buf.seek(0)
        frames_3.append(PILImage.open(buf).copy())

    a3_gif, a3_mp4 = _save_anim(
        frames_3,
        os.path.join(anim_dir, "Anim3_ClosedLoop_Control_Disturbance.gif"),
        os.path.join(anim_dir, "Anim3_ClosedLoop_Control_Disturbance.mp4"),
        fps=8,
        keyframe_path=os.path.join(fig_dir, "FigS5_Animation3_Keyframes.png"),
        keyframe_titles=[f"t={cl_d['t'][i]:.2f}s | θ={cl_d['theta_act'][i]:.0f}°" for i in idxs3[np.linspace(0, len(idxs3)-1, 6, dtype=int)]],
    )

    # --- ANIMATION 4: Micropyramid Capacitive Sensor Compression (Neat vs BaTiO3/PDMS) ---
    P_s4 = 5.0 * (1.0 - np.cos(t_ph))  # 0 -> 10 -> 0 kPa
    dC_neat_all, ez_neat_all, _ = capacitive_sensor_response(P_s4, "pyramidal", 2.05, 6.0, 2.75)
    e_bto, _, eps_bto, _ = compute_nanocomposite_properties(2.05, 2.75, 6.25, 965.0, "BaTiO3", 30.0)
    dC_bto_all, ez_bto_all, _ = capacitive_sensor_response(P_s4, "pyramidal", e_bto, 6.0, eps_bto)

    frames_4 = []
    for idx in range(n_frames):
        p = P_s4[idx]
        ez = ez_neat_all[idx]
        h_p = 6.0 * (1.0 - ez)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5), dpi=115)
        plt.subplots_adjust(wspace=0.30, left=0.07, right=0.96, top=0.83, bottom=0.14)

        # Draw 4 compressing micro-pyramids between bottom & top electrodes
        ax1.add_patch(Rectangle((0, 0), 24, 0.8, facecolor="#334155", edgecolor="k", lw=0.8))  # bottom electrode
        ax1.add_patch(Rectangle((0, 0.8), 24, 1.0, facecolor="#90BE6D", alpha=0.85, edgecolor="k", lw=0.5))  # base PDMS
        y_base = 1.8
        tip_flat = 0.25 + 2.1 * ez  # contact flattening width
        for pk in range(4):
            cx = 3.0 + pk * 6.0
            poly = Polygon([
                (cx - 2.6, y_base), (cx + 2.6, y_base),
                (cx + tip_flat, y_base + h_p), (cx - tip_flat, y_base + h_p)
            ], facecolor=PAL[2], edgecolor="#0B4F6C", lw=1.1, alpha=0.92)
            ax1.add_patch(poly)
        y_top = y_base + h_p
        ax1.add_patch(Rectangle((0, y_top), 24, 0.8, facecolor="#E76F51", edgecolor="k", lw=0.8))  # top electrode
        # Pressure arrows
        if p > 0.3:
            al = 0.5 + 1.5 * (p / 10.0)
            for ax_x in [4, 12, 20]:
                ax1.annotate("", xy=(ax_x, y_top + 0.85), xytext=(ax_x, y_top + 0.85 + al),
                             arrowprops=dict(arrowstyle="-|>", color=PAL[1], lw=2.0))
        ax1.text(12, 9.75, f"Air-void collapse: {ez*100:.1f}% strain", ha="center", fontsize=8.8,
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#aaa"))
        ax1.set_xlim(-0.5, 24.5)
        ax1.set_ylim(-0.3, 10.8)
        ax1.set_xlabel("Lateral Position (μm)")
        ax1.set_ylabel("Height (μm)")
        ax1.set_title(f"6 μm Pyramid Compression | P = {p:.1f} kPa")

        ax2.plot(P_s4[:n_frames//2+1], dC_neat_all[:n_frames//2+1], "-", color=PAL[0], lw=1.4, alpha=0.3)
        ax2.plot(P_s4[:n_frames//2+1], dC_bto_all[:n_frames//2+1], "--", color=PAL[1], lw=1.4, alpha=0.3)
        ax2.plot(P_s4[:idx+1], dC_neat_all[:idx+1], "-", color=PAL[0], lw=2.3, label="Neat PDMS ($\\varepsilon_r=2.75$)")
        ax2.plot(P_s4[:idx+1], dC_bto_all[:idx+1], "--", color=PAL[1], lw=2.3, label=f"30 wt% BaTiO$_3$ ($\\varepsilon_r={eps_bto:.2f}$)")
        ax2.scatter([p], [dC_neat_all[idx]], color=PAL[0], s=50, zorder=5)
        ax2.scatter([p], [dC_bto_all[idx]], color=PAL[1], s=50, zorder=5)
        ax2.set_xlim(-0.2, 10.4)
        ax2.set_ylim(-0.15, max(dC_bto_all.max(), dC_neat_all.max()) * 1.18)
        ax2.set_xlabel("Applied Normal Pressure, $P$ (kPa)")
        ax2.set_ylabel("Relative Capacitance Change, $\\Delta C/C_0$")
        ax2.set_title("Live Capacitive Response (Neat vs. High-$k$)")
        ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#ccc", fontsize=7.9)

        fig.suptitle("Microstructured Pyramidal PDMS Capacitive Sensor Electromechanics",
                     fontsize=11.3, fontweight="bold", y=0.96)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="white")
        plt.close(fig)
        buf.seek(0)
        frames_4.append(PILImage.open(buf).copy())

    a4_gif, a4_mp4 = _save_anim(
        frames_4,
        os.path.join(anim_dir, "Anim4_Micropyramid_Capacitive_Sensor.gif"),
        os.path.join(anim_dir, "Anim4_Micropyramid_Capacitive_Sensor.mp4"),
        fps=10,
        keyframe_path=os.path.join(fig_dir, "FigS6_Animation4_Keyframes.png"),
        keyframe_titles=[f"P={P_s4[i]:.1f} kPa | εz={ez_neat_all[i]*100:.0f}%" for i in np.linspace(0, n_frames-1, 6, dtype=int)],
    )

    return [
        dict(name="Anim1", gif=a1_gif, mp4=a1_mp4, kf="FigS3_Animation1_Keyframes.png"),
        dict(name="Anim2", gif=a2_gif, mp4=a2_mp4, kf="FigS4_Animation2_Keyframes.png"),
        dict(name="Anim3", gif=a3_gif, mp4=a3_mp4, kf="FigS5_Animation3_Keyframes.png"),
        dict(name="Anim4", gif=a4_gif, mp4=a4_mp4, kf="FigS6_Animation4_Keyframes.png"),
    ]
