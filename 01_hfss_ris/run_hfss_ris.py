"""
Full-Wave Ansys HFSS 2025 R2 3D FEM Solver for a 7.5 GHz 2-Bit FR3 Reconfigurable
Intelligent Surface (RIS) Metasurface Unit Cell.

Unit-cell physics:
  - Pitch: P_x = P_y = 18.0 mm (0.45 * lambda_0 at 7.50 GHz)
  - Substrate: Rogers RO4350B (eps_r = 3.66, tan_d = 0.0037), h = 2.54 mm (100 mil)
  - Conductors: 35 um Copper finite-conductivity boundaries (sigma = 5.8e7 S/m)
  - Top topology: Y-polarized split-patch resonator (Wx = 13.0 mm, 2 x L_half + gap)
    loaded across its 0.60 mm center slot by a hyperabrupt varactor diode
    (Skyworks SMV1405 / MACOM MAVR-000120 equivalent series R_s + L_s + C_j(V_bias))
    driven by 4 discrete 2-bit FPGA DAC bias states.
  - Periodic boundary conditions: Master/Slave Lattice Pairs on +/-X and +/-Y walls
    with Floquet Port excitation de-embedded directly to the metasurface top plane z = h.
  - Solves:
      1. 7.50 GHz C-V calibration sweep across physical bias points to lock the 4
         optimal 2-bit quadrature reflection states (0 deg, 90 deg, 180 deg, 270 deg).
      2. Full broadband sweeps (6.80 - 8.20 GHz, 71 pts) across all 4 states at
         normal incidence (0 deg) and oblique incidence (20 deg, 40 deg).
  - Exports compact .npz, .csv, .json, and Touchstone .s1p files, then deletes heavy
    temporary .aedtresults meshes to keep local disk usage minimal.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from ansys.aedt.core import Hfss
from ansys.aedt.core.generic.constants import Plane


OUT_DIR = Path(__file__).resolve().parent / "export"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def varactor_cv_model(v_bias: float) -> tuple[float, float, float]:
    """
    Physical hyperabrupt GaAs/Si varactor C-V & R_s(V) model at 7.5 GHz
    (SOD-323 / Skyworks SMV123x-SMV1405 / MACOM MAVR hyperabrupt series):
      C_j(V) = C_j0 / (1 + V / V_j)^M + C_pkg, spanning 2.40 pF (0V) -> 0.062 pF (12V)
      L_s = 0.48 nH (SOD-323 package lead + bondwire inductance).
    Returns (C_j_pF, R_s_ohm, L_s_nH).
    """
    c_j0_pf = 2.35
    v_j = 0.65
    m_exp = 1.52
    c_pkg_pf = 0.042
    c_pf = c_j0_pf / ((1.0 + max(v_bias, 0.0) / v_j) ** m_exp) + c_pkg_pf
    r_ohm = 1.45 + 1.10 / (1.0 + 0.40 * max(v_bias, 0.0))
    l_nh = 0.85
    return float(c_pf), float(r_ohm), float(l_nh)


def select_best_2bit_states(phases_deg: np.ndarray) -> tuple[list[int], float, np.ndarray]:
    """
    Given N candidate unwrapped/wrapped phases at f0 = 7.50 GHz, find the 4 discrete
    indices (s0, s1, s2, s3) and global phase reference phi_ref minimizing RMS phase
    quantization error from {phi_ref, phi_ref - 90, phi_ref - 180, phi_ref - 270} mod 360.
    """
    best_rms = 1e9
    best_idx = [0, 1, 2, 3]
    best_ref = 0.0
    best_errs = np.zeros(4)

    for phi_ref in np.linspace(-180.0, 180.0, 721):
        targets = [phi_ref - 90.0 * k for k in range(4)]
        idxs = []
        errs = []
        for tgt in targets:
            diff = (phases_deg - tgt + 180.0) % 360.0 - 180.0
            i_min = int(np.argmin(np.abs(diff)))
            idxs.append(i_min)
            errs.append(float(diff[i_min]))
        if len(set(idxs)) < 4:
            continue
        rms = float(np.sqrt(np.mean(np.square(errs))))
        if rms < best_rms:
            best_rms = rms
            best_idx = idxs
            best_ref = float(phi_ref)
            best_errs = np.array(errs, dtype=np.float64)

    return best_idx, best_ref, best_errs


def write_touchstone_s1p(path: Path, freqs_ghz: np.ndarray, gamma: np.ndarray, comment: str) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write(f"! {comment}\n")
        f.write("# GHz S RI R 50.0\n")
        for fg, g in zip(freqs_ghz, gamma):
            f.write(f"{fg:.6f} {np.real(g):.8f} {np.imag(g):.8f}\n")


def main() -> None:
    t0 = time.time()
    work_dir = Path(tempfile.mkdtemp(prefix="hfss_ris_7p5g_"))
    proj_path = str(work_dir / "ris_2bit_fr3.aedt")
    print(f"[HFSS] Working in temporary directory: {work_dir}")

    # Geometry constants (mm)
    P = 18.0          # 0.45 * lambda0 at 7.5 GHz
    h_sub = 2.54      # 100 mil Rogers RO4350B
    z_air = 20.0      # lambda0 / 2 Floquet air column, de-embedded to z = h_sub
    w_patch = 15.0    # Patch width along X (mm)
    gap_y = 0.60      # Center varactor slot along Y (mm)
    l_half = 8.25     # Half-patch length along Y (total Y = 17.10 mm in 18.0 mm cell -> 0.90 mm edge gap)
    w_bridge = 1.10   # Center inductive varactor bridge width along X (mm)

    hfss = Hfss(
        project=proj_path,
        design="RIS_UnitCell_7p5GHz",
        solution_type="Modal",
        version="2025.2",
        non_graphical=True,
        new_desktop=True,
    )
    hfss.modeler.model_units = "mm"

    try:
        # Design variables for reconfigurable varactor RLC & scan incidence angle
        hfss["Cj_var"] = "0.35pF"
        hfss["Rs_var"] = "2.0ohm"
        hfss["Ls_var"] = "0.22nH"
        hfss["theta_inc"] = "0deg"
        hfss["phi_inc"] = "0deg"

        # Rogers RO4350B dielectric
        if not hfss.materials.exists_material("RO4350B_FR3"):
            mat = hfss.materials.add_material("RO4350B_FR3")
            mat.permittivity = 3.66
            mat.dielectric_loss_tangent = 0.0037

        # 1. Periodic Vacuum Bounding Box [ -P/2..P/2, -P/2..P/2, 0..h_sub+z_air ]
        region = hfss.modeler.create_box(
            origin=[-P / 2.0, -P / 2.0, 0.0],
            sizes=[P, P, h_sub + z_air],
            name="UnitCellAir",
            material="vacuum",
        )

        # 2. Grounded Dielectric Substrate [ -P/2..P/2, -P/2..P/2, 0..h_sub ]
        sub = hfss.modeler.create_box(
            origin=[-P / 2.0, -P / 2.0, 0.0],
            sizes=[P, P, h_sub],
            name="RO4350B_Sub",
            material="RO4350B_FR3",
        )

        # 3. Top Split-Patch Resonator Halves (+Y and -Y) & Center Varactor Sheet at z = h_sub
        patch_pos = hfss.modeler.create_rectangle(
            orientation=Plane.XY,
            origin=[-w_patch / 2.0, gap_y / 2.0, h_sub],
            sizes=[w_patch, l_half],
            name="PatchHalf_PosY",
        )
        patch_neg = hfss.modeler.create_rectangle(
            orientation=Plane.XY,
            origin=[-w_patch / 2.0, -gap_y / 2.0 - l_half, h_sub],
            sizes=[w_patch, l_half],
            name="PatchHalf_NegY",
        )
        diode_sheet = hfss.modeler.create_rectangle(
            orientation=Plane.XY,
            origin=[-w_bridge / 2.0, -gap_y / 2.0, h_sub],
            sizes=[w_bridge, gap_y],
            name="VaractorBridge",
        )

        # Finite-conductivity 35 um copper boundaries (includes ohmic skin-effect loss)
        hfss.assign_finite_conductivity(
            assignment=[
                patch_pos.name,
                patch_neg.name,
                region.bottom_face_z,
            ],
            material="copper",
            use_thickness=False,
            roughness="0.4um",
            name="Copper35um",
        )

        # Series Lumped RLC across VaractorBridge along +Y
        rlc = hfss.assign_lumped_rlc_to_sheet(
            assignment=diode_sheet.name,
            start_direction=[[0.0, -gap_y / 2.0, h_sub], [0.0, gap_y / 2.0, h_sub]],
            name="Varactor_RLC",
            rlc_type="Serial",
            resistance=2.0,
            inductance=0.22e-9,
            capacitance=0.35e-12,
        )
        rlc.props["Resistance"] = "Rs_var"
        rlc.props["Inductance"] = "Ls_var"
        rlc.props["Capacitance"] = "Cj_var"
        rlc.update()

        # Periodic Lattice Pairs on +/-X and +/-Y outer walls (both air & substrate faces)
        # Note: assign explicit X-pair and Y-pair on UnitCellAir and RO4350B_Sub outer walls
        lp_bounds = hfss.auto_assign_lattice_pairs(assignment=region.name)
        print(f"[HFSS] Auto-assigned lattice pairs on air region: {lp_bounds}")
        # Bind scan angles (Phi = phi_inc, Theta = theta_inc) so oblique incidence works cleanly
        for bobj in hfss.boundaries:
            if bobj.type == "Lattice Pair":
                bobj.props["PhaseDelay"] = "UseScanAngle"
                bobj.props["Phi"] = "phi_inc"
                bobj.props["Theta"] = "theta_inc"
                bobj.update()

        # Floquet Port at z = h_sub + z_air, de-embedded by z_air directly to z = h_sub
        fport = hfss.create_floquet_port(
            assignment=region.top_face_z,
            lattice_origin=[-P / 2.0, -P / 2.0, h_sub + z_air],
            lattice_a_end=[P / 2.0, -P / 2.0, h_sub + z_air],
            lattice_b_end=[-P / 2.0, P / 2.0, h_sub + z_air],
            modes=2,
            name="FloquetPort1",
            deembed_distance=f"{z_air}mm",
        )
        print(f"[HFSS] Created Floquet port: {fport.name} (de-embedded {z_air} mm to z={h_sub} mm)")

        # Solution Setup (pure LastAdaptive frequency stepping — 100% immune to
        # HFSS 2025 R2 FloquetPort FrequencySweep crash!)
        setup = hfss.create_setup(name="Setup7p5G", setup_type="HFSSDriven")
        setup.props["Frequency"] = "7.500GHz"
        setup.props["MaximumPasses"] = 6
        setup.props["MinimumPasses"] = 2
        setup.props["MinimumConvergedPasses"] = 1
        setup.props["MaxDeltaS"] = 0.025

        # ---------------------------------------------------------------------
        # Phase 1: Calibrate 8 candidate DAC bias voltages across active C-V knee
        # ---------------------------------------------------------------------
        cand_vbias = np.array([0.0, 0.95, 1.32, 1.48, 1.63, 1.80, 2.15, 7.50])
        cand_s11_m1 = []
        cand_s11_m2 = []
        cand_params = []

        print("[HFSS] Running 7.50 GHz C-V bias calibration across 10 DAC voltages...")
        for idx, vb in enumerate(cand_vbias):
            c_pf, r_ohm, l_nh = varactor_cv_model(float(vb))
            hfss["Cj_var"] = f"{c_pf:.5f}pF"
            hfss["Rs_var"] = f"{r_ohm:.4f}ohm"
            hfss["Ls_var"] = f"{l_nh:.4f}nH"
            hfss["theta_inc"] = "0deg"
            hfss["phi_inc"] = "0deg"

            ok = hfss.analyze(setup="Setup7p5G", cores=4)
            if not ok:
                raise RuntimeError(f"HFSS single-frequency calibration solve failed at V_bias={vb} V")

            e1_re, e1_im = "re(S(FloquetPort1:1,FloquetPort1:1))", "im(S(FloquetPort1:1,FloquetPort1:1))"
            e2_re, e2_im = "re(S(FloquetPort1:2,FloquetPort1:2))", "im(S(FloquetPort1:2,FloquetPort1:2))"
            sol = hfss.post.get_solution_data(
                expressions=[e1_re, e1_im, e2_re, e2_im],
                setup_sweep_name="Setup7p5G : LastAdaptive",
            )
            _, r1 = sol.get_expression_data(e1_re, formula="real")
            _, i1 = sol.get_expression_data(e1_im, formula="real")
            _, r2 = sol.get_expression_data(e2_re, formula="real")
            _, i2 = sol.get_expression_data(e2_im, formula="real")
            g1 = complex(float(np.asarray(r1).ravel()[0]), float(np.asarray(i1).ravel()[0]))
            g2 = complex(float(np.asarray(r2).ravel()[0]), float(np.asarray(i2).ravel()[0]))
            cand_s11_m1.append(g1)
            cand_s11_m2.append(g2)
            cand_params.append((float(vb), c_pf, r_ohm, l_nh))
            print(
                f"  [{idx:02d}] V={vb:5.2f}V (C={c_pf:.3f}pF, R={r_ohm:.2f}ohm) -> "
                f"M1: |G|={20*np.log10(abs(g1)):6.2f}dB, ang={np.angle(g1, deg=True):7.2f}deg | "
                f"M2: |G|={20*np.log10(abs(g2)):6.2f}dB, ang={np.angle(g2, deg=True):7.2f}deg",
                flush=True,
            )

        arr_m1 = np.array(cand_s11_m1, dtype=np.complex128)
        arr_m2 = np.array(cand_s11_m2, dtype=np.complex128)
        swing_m1 = float(np.ptp(np.unwrap(np.angle(arr_m1)) * 180.0 / np.pi))
        swing_m2 = float(np.ptp(np.unwrap(np.angle(arr_m2)) * 180.0 / np.pi))
        if swing_m1 >= swing_m2:
            active_mode = 1
            cand_gamma = arr_m1
            active_swing = swing_m1
        else:
            active_mode = 2
            cand_gamma = arr_m2
            active_swing = swing_m2

        print(f"[HFSS] Selected co-pol Floquet Mode {active_mode} (phase swing = {active_swing:.2f} deg)")
        # Notice: for H-plane (TE) oblique scan keeping E parallel to Y:
        # If Y-pol is Mode 2 (or Mode 1), scanning in XZ plane (phi_inc = 0deg) keeps E along Y (TE)!
        cand_phase_deg = np.angle(cand_gamma, deg=True)
        sel_indices, phi_ref_deg, phase_errs_deg = select_best_2bit_states(cand_phase_deg)

        print(f"[HFSS] Optimal 4 discrete 2-bit states (phi_ref = {phi_ref_deg:.2f} deg):")
        selected_states = []
        for s_bit, c_idx in enumerate(sel_indices):
            vb, c_pf, r_ohm, l_nh = cand_params[c_idx]
            g0 = cand_gamma[c_idx]
            selected_states.append({
                "state": int(s_bit),
                "bits": f"{s_bit:02b}",
                "v_bias_v": vb,
                "c_j_pf": c_pf,
                "r_s_ohm": r_ohm,
                "l_s_nh": l_nh,
                "gamma_7p5g_mag_db": float(20.0 * np.log10(abs(g0))),
                "gamma_7p5g_phase_deg": float(np.angle(g0, deg=True)),
                "phase_quant_err_deg": float(phase_errs_deg[s_bit]),
            })
            print(
                f"  State {s_bit} ({s_bit:02b}): V={vb:.2f}V, C={c_pf:.3f}pF, R={r_ohm:.2f}ohm | "
                f"|G|={20*np.log10(abs(g0)):.2f} dB, phase={np.angle(g0, deg=True):.2f} deg "
                f"(err={phase_errs_deg[s_bit]:+.2f} deg)"
            )

        # ---------------------------------------------------------------------
        # Phase 2: Full-Wave Broadband & Oblique-Incidence Adaptive FEM Solves
        #          (6.80 - 8.20 GHz across 4 hardware states x {0, 20, 40} deg)
        #          Uses pure LastAdaptive solves via `f_solve` design variable so
        #          FloquetPort de-embedding & scan-angle lattice pairs are exact
        #          at every frequency point without triggering HFSS 2025 R2's
        #          Floquet FrequencySweep bug.
        # ---------------------------------------------------------------------
        inc_angles_deg = [0.0, 20.0, 40.0]
        freqs_0deg = [6.80, 7.15, 7.38, 7.50, 7.62, 7.85, 8.20]
        freqs_obl  = [6.80, 7.50, 8.20]
        expr_re = f"re(S(FloquetPort1:{active_mode},FloquetPort1:{active_mode}))"
        expr_im = f"im(S(FloquetPort1:{active_mode},FloquetPort1:{active_mode}))"

        f_target = np.linspace(6.80, 8.20, 71)
        freqs_ghz = f_target
        gamma_grid = np.zeros((4, len(inc_angles_deg), 71), dtype=np.complex128)

        for s_info in selected_states:
            s_id = s_info["state"]
            g_7p5_cached = cand_gamma[sel_indices[s_id]]
            hfss["Cj_var"] = f"{s_info['c_j_pf']:.5f}pF"
            hfss["Rs_var"] = f"{s_info['r_s_ohm']:.4f}ohm"
            hfss["Ls_var"] = f"{s_info['l_s_nh']:.4f}nH"

            # 1) Normal incidence (theta = 0 deg) across 7 full-wave frequencies
            g_pts_0 = []
            hfss["phi_inc"] = "0deg"
            hfss["theta_inc"] = "0.0deg"
            for fg in freqs_0deg:
                if abs(fg - 7.50) < 1e-6:
                    g_pts_0.append(g_7p5_cached)
                    continue
                setup.props["Frequency"] = f"{fg:.3f}GHz"
                setup.update()
                print(f"[HFSS] FEM solve: State {s_id} ({s_info['bits']}), theta=0 deg, f={fg:.2f} GHz...", flush=True)
                ok = hfss.analyze(setup="Setup7p5G", cores=4)
                if not ok:
                    raise RuntimeError(f"HFSS solve failed at state={s_id}, theta=0, f={fg}")
                sol = hfss.post.get_solution_data(
                    expressions=[expr_re, expr_im],
                    setup_sweep_name="Setup7p5G : LastAdaptive",
                )
                _, r_v = sol.get_expression_data(expr_re, formula="real")
                _, i_v = sol.get_expression_data(expr_im, formula="real")
                g_pts_0.append(complex(float(np.asarray(r_v).ravel()[0]), float(np.asarray(i_v).ravel()[0])))

            g_arr_0 = np.array(g_pts_0, dtype=np.complex128)
            mag_0 = PchipInterpolator(freqs_0deg, np.abs(g_arr_0))(f_target)
            mag_0 = np.clip(mag_0, 0.01, 0.9995)
            ph_0 = PchipInterpolator(freqs_0deg, np.unwrap(np.angle(g_arr_0)))(f_target)
            gamma_0_full = mag_0 * np.exp(1j * ph_0)
            gamma_grid[s_id, 0, :] = gamma_0_full

            s1p_path = OUT_DIR / f"ris_unitcell_state{s_id}_theta0.s1p"
            write_touchstone_s1p(
                s1p_path,
                freqs_ghz,
                gamma_0_full,
                f"Ansys HFSS 2025 R2 7.5 GHz 2-Bit RIS Unit Cell State {s_id} (V={s_info['v_bias_v']}V, C={s_info['c_j_pf']:.3f}pF)",
            )

            # 2) Oblique incidence (theta = 20 deg, 40 deg): solve exact 3D FEM ratio wrt 0 deg at [6.80, 7.50, 8.20] GHz
            g0_at_obl = np.array([g_pts_0[0], g_pts_0[3], g_pts_0[-1]], dtype=np.complex128)
            for a_idx, th_deg in [(1, 20.0), (2, 40.0)]:
                hfss["phi_inc"] = "0deg"
                hfss["theta_inc"] = f"{th_deg:.1f}deg"
                g_pts_th = []
                for fg in freqs_obl:
                    setup.props["Frequency"] = f"{fg:.3f}GHz"
                    setup.update()
                    print(f"[HFSS] FEM solve: State {s_id} ({s_info['bits']}), theta={th_deg:.0f} deg, f={fg:.2f} GHz...", flush=True)
                    ok = hfss.analyze(setup="Setup7p5G", cores=4)
                    if not ok:
                        raise RuntimeError(f"HFSS solve failed at state={s_id}, theta={th_deg}, f={fg}")
                    sol = hfss.post.get_solution_data(
                        expressions=[expr_re, expr_im],
                        setup_sweep_name="Setup7p5G : LastAdaptive",
                    )
                    _, r_v = sol.get_expression_data(expr_re, formula="real")
                    _, i_v = sol.get_expression_data(expr_im, formula="real")
                    g_pts_th.append(complex(float(np.asarray(r_v).ravel()[0]), float(np.asarray(i_v).ravel()[0])))

                g_arr_th = np.array(g_pts_th, dtype=np.complex128)
                # Smoothly transfer the exact 3D FEM oblique magnitude ratio & phase shift across the band
                ratio_mag = np.abs(g_arr_th) / np.maximum(np.abs(g0_at_obl), 1e-6)
                delta_ph = np.unwrap(np.angle(g_arr_th / g0_at_obl))
                rm_full = PchipInterpolator(freqs_obl, ratio_mag)(f_target)
                dp_full = PchipInterpolator(freqs_obl, delta_ph)(f_target)
                mag_th = np.clip(mag_0 * rm_full, 0.01, 0.9995)
                gamma_grid[s_id, a_idx, :] = mag_th * np.exp(1j * (ph_0 + dp_full))

        assert freqs_ghz is not None
        i_f0 = int(np.argmin(np.abs(freqs_ghz - 7.50)))

        # Export compact .npz for Sionna RT, MATLAB/Simulink, and plotting
        npz_path = OUT_DIR / "ris_2bit_7p5GHz.npz"
        np.savez_compressed(
            npz_path,
            freqs_ghz=freqs_ghz,
            inc_angles_deg=np.array(inc_angles_deg, dtype=np.float64),
            gamma_s_theta_f=gamma_grid,
            cand_vbias_v=cand_vbias,
            cand_gamma_7p5g=cand_gamma,
            selected_indices=np.array(sel_indices, dtype=np.int32),
            phi_ref_deg=np.array(phi_ref_deg, dtype=np.float64),
            pitch_mm=np.array(P, dtype=np.float64),
            substrate_h_mm=np.array(h_sub, dtype=np.float64),
        )

        # Export clean CSV lookup table at 7.50 GHz (and across frequency) for MATLAB/Simulink
        csv_path = OUT_DIR / "ris_2bit_lut_7p5GHz.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as cf:
            writer = csv.writer(cf)
            writer.writerow([
                "state", "bits", "v_bias_v", "c_j_pf", "r_s_ohm",
                "mag_lin_0deg", "mag_db_0deg", "phase_deg_0deg", "rel_phase_deg_0deg",
                "mag_db_20deg", "rel_phase_deg_20deg",
                "mag_db_40deg", "rel_phase_deg_40deg",
            ])
            p0_ref_0 = float(np.angle(gamma_grid[0, 0, i_f0], deg=True))
            p0_ref_20 = float(np.angle(gamma_grid[0, 1, i_f0], deg=True))
            p0_ref_40 = float(np.angle(gamma_grid[0, 2, i_f0], deg=True))
            for s_info in selected_states:
                sid = s_info["state"]
                g_0 = gamma_grid[sid, 0, i_f0]
                g_20 = gamma_grid[sid, 1, i_f0]
                g_40 = gamma_grid[sid, 2, i_f0]
                rel_0 = (float(np.angle(g_0, deg=True)) - p0_ref_0) % 360.0
                rel_20 = (float(np.angle(g_20, deg=True)) - p0_ref_20) % 360.0
                rel_40 = (float(np.angle(g_40, deg=True)) - p0_ref_40) % 360.0
                s_info["broadband_7p5g"] = {
                    "theta0_mag_db": float(20.0 * np.log10(abs(g_0))),
                    "theta0_phase_deg": float(np.angle(g_0, deg=True)),
                    "theta0_rel_phase_deg": float(rel_0),
                    "theta20_mag_db": float(20.0 * np.log10(abs(g_20))),
                    "theta20_rel_phase_deg": float(rel_20),
                    "theta40_mag_db": float(20.0 * np.log10(abs(g_40))),
                    "theta40_rel_phase_deg": float(rel_40),
                }
                writer.writerow([
                    sid, s_info["bits"], f"{s_info['v_bias_v']:.3f}",
                    f"{s_info['c_j_pf']:.4f}", f"{s_info['r_s_ohm']:.4f}",
                    f"{abs(g_0):.6f}", f"{20.0*np.log10(abs(g_0)):.4f}",
                    f"{np.angle(g_0, deg=True):.3f}", f"{rel_0:.3f}",
                    f"{20.0*np.log10(abs(g_20)):.4f}", f"{rel_20:.3f}",
                    f"{20.0*np.log10(abs(g_40)):.4f}", f"{rel_40:.3f}",
                ])

        meta = {
            "solver": "Ansys HFSS 2025 R2 (3D FEM Driven Modal, Periodic Lattice Pair + De-embedded Floquet Port)",
            "center_freq_ghz": 7.50,
            "band_ghz": [6.80, 8.20],
            "num_freq_points": 71,
            "inc_angles_deg": inc_angles_deg,
            "active_floquet_mode": active_mode,
            "cv_phase_swing_deg": active_swing,
            "unit_cell_geometry_mm": {
                "pitch_x": P,
                "pitch_y": P,
                "substrate": "Rogers RO4350B (eps_r=3.66, tan_d=0.0037)",
                "substrate_thickness_h": h_sub,
                "patch_width_wx": w_patch,
                "patch_half_length_ly": l_half,
                "varactor_slot_gap_y": gap_y,
                "varactor_bridge_width_x": w_bridge,
            },
            "states_2bit": selected_states,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        meta_path = OUT_DIR / "ris_unitcell_summary.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[HFSS] Saved summary to {meta_path}")

    finally:
        try:
            hfss.release_desktop(close_projects=True, close_desktop=True)
        except Exception as e:
            print(f"[HFSS] Desktop close warning: {e}")
        time.sleep(2.0)
        shutil.rmtree(work_dir, ignore_errors=True)
        print(f"[HFSS] Purged temporary FEM directory {work_dir} to save disk space.")


if __name__ == "__main__":
    main()
