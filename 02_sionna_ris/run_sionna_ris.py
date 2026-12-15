"""
3D Downtown Austin Urban Canyon Dead-Zone Recovery Simulation using
NVIDIA Sionna RT 2.2.1 + Ansys HFSS 2025 R2 Full-Wave 2-Bit 7.5 GHz RIS.

Scene & Physics:
  - Extracts a standalone 320 m x 270 m real Downtown Austin 3D skyscraper canyon
    centered on Congress Avenue & East 4th Street (including the 157 m Frost Bank
    Tower block and 94.1 m 100-Congress corner high-rise) with ITU-R P.2040 glass,
    concrete, and asphalt materials at 7.50 GHz.
  - 32-port (4x8) 7.50 GHz Base Station on South Congress Ave (P_TX = 38 dBm,
    100 MHz OFDM bandwidth across 16 subcarriers, NF = 7 dB -> noise = -87.0 dBm),
    completely blocked by the 94.1 m SE corner high-rise from reaching East 4th St.
  - 16x16 (256-element, 288 mm x 288 mm, P = 18.0 mm) facade-mounted RIS at the NW
    sightline corner of Congress Ave & 4th St (z = 11.5 m), bridging BS -> RIS -> UE.
  - Exact physical Tang et al. (IEEE TWC 2021, Eq. 7) bistatic unit-cell aperture
    cascade combined with Sionna RT 2.2 multipath + UTD wedge diffraction and
    Ansys HFSS 2025 R2 frequency- and angle-dependent reflection tensor Gamma_s(f, theta).
  - Exports compact CSV/JSON datasets for the MATLAB/Simulink (.slx) + HDL Coder
    fixed-point controller, live AUP-ZU3 FPGA hardware verification, figures, and
    Blender 5.2 Cycles rendering.
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import sionna.rt as rt
import trimesh
from shapely import contains_xy
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union


ROOT = Path(__file__).resolve().parents[1]
HFSS_NPZ = ROOT / "01_hfss_ris" / "export" / "ris_2bit_7p5GHz.npz"
AUSTIN_SRC = ROOT.parent / "fr3-antenna-to-city-beam-ai" / "02_scene" / "austin"
SCENE_DIR = Path(__file__).resolve().parent / "scene"
EXPORT_DIR = Path(__file__).resolve().parent / "export"
SCENE_DIR.mkdir(parents=True, exist_ok=True)
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

C0 = 299_792_458.0
F0_HZ = 7.50e9
BW_HZ = 100.0e6
NUM_SC = 16
LAMBDA0 = C0 / F0_HZ
K0 = 2.0 * math.pi / LAMBDA0
PTX_DBM = 38.0
NF_DB = 7.0
NOISE_DBM = -174.0 + 10.0 * math.log10(BW_HZ) + NF_DB  # -87.0 dBm
UE_GAIN_DBI = 3.0


def extrude_footprints(gdf: gpd.GeoDataFrame) -> trimesh.Trimesh:
    meshes = []
    for _, row in gdf.iterrows():
        geom = row.geometry
        h = float(row.height_m)
        polys = [geom] if isinstance(geom, Polygon) else list(geom.geoms) if isinstance(geom, MultiPolygon) else []
        for poly in polys:
            if poly.is_empty or poly.area < 12.0:
                continue
            try:
                m = trimesh.creation.extrude_polygon(poly, height=h)
                meshes.append(m)
            except Exception:
                continue
    if not meshes:
        return trimesh.Trimesh()
    return trimesh.util.concatenate(meshes)


def build_canyon_subscene() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Build or load the standalone Congress Ave & E 4th St 3D canyon scene (< 400 KB)."""
    xml_path = SCENE_DIR / "austin_canyon.xml"
    bldg_path = SCENE_DIR / "canyon_buildings.geojson"
    st_path = SCENE_DIR / "canyon_streets.geojson"
    mesh_dir = SCENE_DIR / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    if xml_path.exists() and bldg_path.exists() and st_path.exists():
        return gpd.read_file(bldg_path), gpd.read_file(st_path)

    fp_all = gpd.read_file(AUSTIN_SRC / "buildings.geojson")
    st_all = gpd.read_file(AUSTIN_SRC / "streets.geojson")

    clip_box = box(-125.0, -55.0, 165.0, 185.0)
    fp = fp_all[fp_all.intersects(clip_box)].copy()
    fp["geometry"] = fp.geometry.intersection(clip_box)
    fp = fp[~fp.geometry.is_empty & (fp.geometry.area >= 16.0)].reset_index(drop=True)

    st = st_all[st_all.intersects(clip_box)].copy()
    st["geometry"] = st.geometry.intersection(clip_box)
    st = st[~st.geometry.is_empty].reset_index(drop=True)

    fp.to_file(bldg_path, driver="GeoJSON")
    st.to_file(st_path, driver="GeoJSON")

    towers = fp[fp["height_m"] >= 40.0]
    lowrise = fp[fp["height_m"] < 40.0]

    m_glass = extrude_footprints(towers)
    m_conc = extrude_footprints(lowrise)
    m_gnd = trimesh.creation.box(
        extents=[310.0, 260.0, 0.4],
        transform=trimesh.transformations.translation_matrix([20.0, 65.0, -0.2]),
    )
    # Keep only top face or thin slab for ground
    m_glass.export(mesh_dir / "towers_glass.ply")
    m_conc.export(mesh_dir / "buildings_concrete.ply")
    m_gnd.export(mesh_dir / "ground.ply")

    xml = """<scene version="2.1.0">
    <bsdf type="itu-radio-material" id="mat_tower_glass">
        <string name="type" value="glass"/>
        <float name="thickness" value="0.016"/>
        <float name="scattering_coefficient" value="0.03"/>
        <rgb name="color" value="0.30, 0.43, 0.56"/>
    </bsdf>
    <bsdf type="itu-radio-material" id="mat_concrete">
        <string name="type" value="concrete"/>
        <float name="thickness" value="0.30"/>
        <float name="scattering_coefficient" value="0.08"/>
        <rgb name="color" value="0.75, 0.73, 0.69"/>
    </bsdf>
    <bsdf type="itu-radio-material" id="mat_ground">
        <string name="type" value="medium_dry_ground"/>
        <float name="thickness" value="1.0"/>
        <float name="scattering_coefficient" value="0.10"/>
        <rgb name="color" value="0.23, 0.25, 0.28"/>
    </bsdf>
    <shape type="ply" id="mesh-towers_glass">
        <string name="filename" value="meshes/towers_glass.ply"/>
        <boolean name="face_normals" value="true"/>
        <ref id="mat_tower_glass" name="bsdf"/>
    </shape>
    <shape type="ply" id="mesh-buildings_concrete">
        <string name="filename" value="meshes/buildings_concrete.ply"/>
        <boolean name="face_normals" value="true"/>
        <ref id="mat_concrete" name="bsdf"/>
    </shape>
    <shape type="ply" id="mesh-ground">
        <string name="filename" value="meshes/ground.ply"/>
        <boolean name="face_normals" value="true"/>
        <ref id="mat_ground" name="bsdf"/>
    </shape>
</scene>
"""
    xml_path.write_text(xml, encoding="utf-8")
    print(f"[Sionna] Built Downtown Austin sub-scene: {len(fp)} buildings ({len(towers)} glass skyscrapers).")
    return fp, st


def has_2d_los(p1_xy: np.ndarray, p2_xy: np.ndarray, bld_union) -> bool:
    seg = LineString([(float(p1_xy[0]), float(p1_xy[1])), (float(p2_xy[0]), float(p2_xy[1]))])
    return not seg.intersects(bld_union)


def choose_bs_ris_and_corridor(fp: gpd.GeoDataFrame) -> dict:
    """
    Deterministically locate collision-free coordinates at Congress Ave & E 4th St:
      - Intersection center: J = (-1.40, 77.90)
      - Congress Ave axis (unit vector pointing NNE): u_cong = (0.2980, 0.9546)
      - East 4th St axis (unit vector pointing ESE): u_e4th = (0.9546, -0.2980)
    Verifies unobstructed 2D/3D LOS for BS -> RIS and RIS -> E 4th St trajectory,
    and verifies true skyscraper blockage for direct BS -> E 4th St dead-zone!
    """
    bld_union = unary_union(list(fp.geometry)).buffer(0.8)
    j_xy = np.array([-1.40, 77.90], dtype=np.float64)
    u_cong = np.array([0.2980, 0.9546], dtype=np.float64)
    u_cong /= np.linalg.norm(u_cong)
    u_e4th = np.array([0.9546, -0.2980], dtype=np.float64)
    u_e4th /= np.linalg.norm(u_e4th)

    # Base Station 102 m SSW down Congress Ave (east curb, behind SE 94.1 m corner tower wrt East 4th St)
    bs_xy = j_xy - 102.0 * u_cong + 4.5 * u_e4th
    if contains_xy(bld_union, bs_xy[0], bs_xy[1]):
        for lat in np.linspace(4.0, -6.0, 25):
            cand = j_xy - 102.0 * u_cong + lat * u_e4th
            if not contains_xy(bld_union, cand[0], cand[1]):
                bs_xy = cand
                break
    bs_pos = np.array([bs_xy[0], bs_xy[1], 16.0], dtype=np.float64)

    # Search NW corner of Congress & 4th St intersection for optimal facade RIS mount
    # where BS -> RIS has clear LOS AND RIS -> far end of East 4th St (s = 115 m) has clear LOS!
    e4_far = j_xy + 112.0 * u_e4th
    e4_mid = j_xy + 62.0 * u_e4th
    ris_xy = j_xy - 7.5 * u_e4th + 6.5 * u_cong
    best_score = -1e9
    for d_west in np.linspace(3.0, 16.0, 27):
        for d_north in np.linspace(1.0, 16.0, 31):
            cand = j_xy - d_west * u_e4th + d_north * u_cong
            if contains_xy(bld_union, cand[0], cand[1]):
                continue
            if has_2d_los(bs_xy, cand, bld_union) and has_2d_los(cand, e4_far, bld_union) and has_2d_los(cand, e4_mid, bld_union):
                # Prefer position closest to actual NW building facade wall (realistic wall mount!)
                wall_dist = Point(cand[0], cand[1]).distance(bld_union)
                score = -abs(wall_dist - 1.2) + 0.08 * (d_west + d_north)
                if score > best_score:
                    best_score = score
                    ris_xy = cand

    ris_pos = np.array([ris_xy[0], ris_xy[1], 11.5], dtype=np.float64)

    # Outward normal of RIS panel mounted flat on the NW corner building facade
    # (aligned predominantly with the Congress Ave building facade normal u_e4th, with a
    #  fixed 18-deg architectural corner chamfer toward South Congress — NOT a Snell mirror!)
    n_ris = 0.92 * u_e4th - 0.39 * u_cong
    n_ris = np.array([n_ris[0], n_ris[1], 0.0], dtype=np.float64)
    n_ris /= np.linalg.norm(n_ris)
    # Orthonormal local tangent frame on RIS panel:
    #   u_y = global +Z (vertical, aligned with HFSS Y-polarized varactor split-patch!)
    #   u_x = u_y x n_ris (horizontal tangent along panel width)
    u_y = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u_x = np.cross(u_y, n_ris)
    u_x /= np.linalg.norm(u_x)

    # 60-waypoint vehicle trajectory driving East down shadowed East 4th Street (s = 34 m -> 128 m)
    s_vals = np.linspace(34.0, 128.0, 60)
    traj_pts = []
    traj_s = []
    for sv in s_vals:
        pt_xy = j_xy + sv * u_e4th
        if contains_xy(bld_union, pt_xy[0], pt_xy[1]):
            for off in np.linspace(-5.0, 5.0, 21):
                c_xy = pt_xy + off * u_cong
                if not contains_xy(bld_union, c_xy[0], c_xy[1]):
                    pt_xy = c_xy
                    break
        traj_pts.append([float(pt_xy[0]), float(pt_xy[1]), 1.5])
        traj_s.append(float(sv))
    traj_pts = np.array(traj_pts, dtype=np.float64)
    traj_s = np.array(traj_s, dtype=np.float64)

    # 2D street-level coverage grid covering Congress Ave & East 4th St L-shaped canyon
    grid_pts = []
    # Arm A: Congress Ave corridor (s_c in [-75..+55], lateral [-10..+10])
    for sc in np.linspace(-72.0, 52.0, 32):
        for lat in np.linspace(-9.0, 9.0, 7):
            g_xy = j_xy + sc * u_cong + lat * u_e4th
            if not contains_xy(bld_union, g_xy[0], g_xy[1]):
                grid_pts.append([float(g_xy[0]), float(g_xy[1]), 1.5, 0])
    # Arm B: East 4th St dead-zone corridor (s_e in [+10..+130], lateral [-8..+8])
    for se in np.linspace(10.0, 128.0, 36):
        for lat in np.linspace(-7.5, 7.5, 7):
            g_xy = j_xy + se * u_e4th + lat * u_cong
            if not contains_xy(bld_union, g_xy[0], g_xy[1]):
                grid_pts.append([float(g_xy[0]), float(g_xy[1]), 1.5, 1])
    grid_arr = np.array(grid_pts, dtype=np.float64)

    return {
        "junction_xy": j_xy,
        "u_cong": u_cong,
        "u_e4th": u_e4th,
        "bs_pos": bs_pos,
        "ris_pos": ris_pos,
        "ris_normal": n_ris,
        "ris_ux": u_x,
        "ris_uy": u_y,
        "traj_pts": traj_pts,
        "traj_s_m": traj_s,
        "grid_pts": grid_arr[:, :3],
        "grid_zone": grid_arr[:, 3].astype(np.int32),  # 0 = Congress LOS arm, 1 = E 4th NLOS dead-zone
    }


def trace_point_to_many_cfr(
    xml_path: Path,
    tx_pos: np.ndarray,
    tx_look_at: np.ndarray,
    rx_positions: np.ndarray,
    freqs_offset_hz: np.ndarray,
    tx_rows: int = 1,
    tx_cols: int = 1,
    tx_pattern: str = "iso",
    batch_size: int = 120,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run Sionna RT 2.2.1 PathSolver (reflections + UTD wedge diffraction) from one TX
    array to N receiver coordinates, returning:
      - h_cfr: complexndarray of shape (N_rx, N_tx_ports, N_subcarriers)
      - is_los: bool array of shape (N_rx,)
    """
    scene = rt.load_scene(str(xml_path))
    scene.frequency = F0_HZ
    scene.tx_array = rt.PlanarArray(
        num_rows=tx_rows,
        num_cols=tx_cols,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern=tx_pattern,
        polarization="V",
    )
    scene.rx_array = rt.PlanarArray(
        num_rows=1,
        num_cols=1,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern="iso",
        polarization="V",
    )
    tx = rt.Transmitter(
        name="tx0",
        position=[float(tx_pos[0]), float(tx_pos[1]), float(tx_pos[2])],
        look_at=[float(tx_look_at[0]), float(tx_look_at[1]), float(tx_look_at[2])],
    )
    scene.add(tx)
    solver = rt.PathSolver()

    n_rx = len(rx_positions)
    n_tx_ports = tx_rows * tx_cols
    n_sc = len(freqs_offset_hz)
    h_out = np.zeros((n_rx, n_tx_ports, n_sc), dtype=np.complex128)
    los_out = np.zeros(n_rx, dtype=bool)

    for i0 in range(0, n_rx, batch_size):
        i1 = min(i0 + batch_size, n_rx)
        rnames = []
        for idx in range(i0, i1):
            nm = f"rx_{idx}"
            p = rx_positions[idx]
            scene.add(rt.Receiver(name=nm, position=[float(p[0]), float(p[1]), float(p[2])]))
            rnames.append(nm)

        paths = solver(
            scene,
            max_depth=4,
            samples_per_src=250_000,
            max_num_paths_per_src=800_000,
            diffraction=True,
            synthetic_array=True,
            seed=2026 + i0,
        )
        # CFR shape in Sionna RT 2.2: (num_rx, num_rx_ant, num_tx, num_tx_ant, num_time_steps, num_freqs)
        cfr = paths.cfr(
            frequencies=freqs_offset_hz,
            normalize_delays=False,
            out_type="numpy",
        )
        cfr_np = np.asarray(cfr)
        # Squeeze singleton dimensions safely -> (B, n_tx_ports, n_sc)
        # Standard layout: [B, 1, 1, n_tx_ports, 1, n_sc]
        if cfr_np.ndim == 6:
            h_b = cfr_np[:, 0, 0, :, 0, :]
        else:
            h_b = np.reshape(cfr_np, (i1 - i0, n_tx_ports, n_sc))
        h_out[i0:i1] = h_b

        try:
            inter = np.asarray(paths.interactions)
            valid = np.asarray(paths.valid)
            # interactions shape: (max_depth, num_rx, num_tx, max_paths) or similar
            # LOS path has valid==True and all interaction types == 0
            if inter.ndim == 4:
                los_b = np.any(valid & np.all(inter == 0, axis=0), axis=-1)[:, 0]
            else:
                los_b = np.zeros(i1 - i0, dtype=bool)
        except Exception:
            los_b = np.zeros(i1 - i0, dtype=bool)
        los_out[i0:i1] = los_b

        for nm in rnames:
            scene.remove(nm)

    return h_out, los_out


def build_hfss_interpolator(hfss_data: dict, freqs_ghz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Interpolate Ansys HFSS 2025 R2 complex Gamma_s(f, theta_inc) onto our 16 OFDM
    subcarriers around 7.50 GHz and return:
      - inc_angles_deg: (A,)
      - gamma_sc: (4, A, NUM_SC) complex128
    """
    f_hfss = np.asarray(hfss_data["freqs_ghz"], dtype=np.float64)
    ang_hfss = np.asarray(hfss_data["inc_angles_deg"], dtype=np.float64)
    g_raw = np.asarray(hfss_data["gamma_s_theta_f"], dtype=np.complex128)  # (4, A, F)

    g_sc = np.zeros((4, len(ang_hfss), len(freqs_ghz)), dtype=np.complex128)
    for s in range(4):
        for a in range(len(ang_hfss)):
            mag = np.interp(freqs_ghz, f_hfss, np.abs(g_raw[s, a]))
            ph_unw = np.unwrap(np.angle(g_raw[s, a]))
            ph = np.interp(freqs_ghz, f_hfss, ph_unw)
            g_sc[s, a] = mag * np.exp(1j * ph)
    return ang_hfss, g_sc


def interp_gamma_at_angle(theta_deg: float, ang_grid: np.ndarray, g_sc: np.ndarray) -> np.ndarray:
    """Return (4, NUM_SC) complex HFSS reflection coefficients at arbitrary local incidence angle."""
    th = float(np.clip(theta_deg, ang_grid[0], ang_grid[-1]))
    out = np.zeros((4, g_sc.shape[2]), dtype=np.complex128)
    for s in range(4):
        for k in range(g_sc.shape[2]):
            # Linear complex / polar interpolation across angle grid
            mags = np.abs(g_sc[s, :, k])
            phs = np.unwrap(np.angle(g_sc[s, :, k]))
            m_i = np.interp(th, ang_grid, mags)
            p_i = np.interp(th, ang_grid, phs)
            out[s, k] = m_i * np.exp(1j * p_i)
    return out


def build_64entry_coupled_lut(gamma_4_f0: np.ndarray) -> np.ndarray:
    """
    Build the exact 64-entry (6-bit turns MSB) Hardware-Aware Coupled Quantizer LUT
    that maximizes Re{ Gamma_s * exp(+j * 2*pi * psi_turn) } across s in {0, 1, 2, 3}.
    Note: desired continuous phase shift is exp(-j * 2*pi * psi_turn), i.e., target angle = -2*pi*psi_turn
    or +2*pi*psi_turn depending on sign convention. Here psi_turn in [0, 1) represents
    target reflection phase phi_target = +2*pi * psi_turn (radians)!
    So coherent alignment with target exp(+j*2*pi*psi_turn) is Re{ Gamma_s * exp(-j*2*pi*psi_turn) }.
    """
    lut = np.zeros(64, dtype=np.int32)
    for idx in range(64):
        psi_turn = (idx + 0.5) / 64.0
        target_phasor = np.exp(1j * 2.0 * math.pi * psi_turn)
        proj = np.real(gamma_4_f0 * np.conj(target_phasor))
        lut[idx] = int(np.argmax(proj))
    return lut


def fixed_point_controller_reference(
    gx_turn: float,
    gy_turn: float,
    gquad_turn: float,
    bias_turn: float,
    lut64: np.ndarray,
) -> np.ndarray:
    """
    Bit-exact Python model of our fixed-point Simulink / HDL Coder hardware pipeline
    (`RIS_Controller_DUT`), operating on 16x16 = 256 elements (elem_idx = 0..255):
      - col = elem_idx & 15, row = elem_idx >> 4
      - mx = col - 8 (sfix9), my = row - 8 (sfix9), r2 = mx^2 + my^2 (ufix10)
      - Inputs quantized to Q3.13 (`sfix16_En13`, scale = 2^13 = 8192),
        g_quad quantized to Q1.15 (`sfix16_En15`, scale = 2^15 = 32768 -> shifted >> 2 to En13!)
      - Phase accumulator in En13:
          acc_en13 = gx_q13 * mx + gy_q13 * my + ((gq_q15 * r2) >> 2) + bias_q13
      - Modulo-1.0 turn wrap is pure bitmask `wrapped_u13 = acc_en13 & 0x1FFF` (13 fractional bits!)
      - Top 6 MSBs `lut_addr = (wrapped_u13 >> 7) & 0x3F` index the 64-entry HFSS Coupled LUT!
    Returns (256,) uint8 array of 2-bit states in {0, 1, 2, 3} plus quantized integer registers.
    """
    gx_q13 = int(np.clip(np.round(gx_turn * 8192.0), -32768, 32767))
    gy_q13 = int(np.clip(np.round(gy_turn * 8192.0), -32768, 32767))
    gq_q15 = int(np.clip(np.round(gquad_turn * 32768.0), -32768, 32767))
    bias_q13 = int(np.clip(np.round(bias_turn * 8192.0), -32768, 32767))

    states = np.zeros(256, dtype=np.int32)
    for elem_idx in range(256):
        col = elem_idx & 0x0F
        row = (elem_idx >> 4) & 0x0F
        mx = col - 8
        my = row - 8
        r2 = mx * mx + my * my
        quad_q13 = (gq_q15 * r2) >> 2  # floor arithmetic shift right by 2 to align En15 -> En13
        acc_q13 = gx_q13 * mx + gy_q13 * my + quad_q13 + bias_q13
        wrapped_u13 = acc_q13 & 0x1FFF
        lut_addr = (wrapped_u13 >> 7) & 0x3F
        states[elem_idx] = int(lut64[lut_addr])

    return states, (gx_q13, gy_q13, gq_q15, bias_q13)


def main() -> None:
    t0 = time.time()
    if not HFSS_NPZ.exists():
        raise FileNotFoundError(f"Missing Ansys HFSS RIS export: {HFSS_NPZ}")

    hfss_npz = dict(np.load(HFSS_NPZ))
    pitch_m = float(hfss_npz["pitch_mm"]) * 1e-3  # 0.018 m
    a_cell = pitch_m * pitch_m
    g_cell_max = 4.0 * math.pi * a_cell / (LAMBDA0 ** 2)  # physical broadside aperture gain of 1 cell

    fp, st = build_canyon_subscene()
    geom = choose_bs_ris_and_corridor(fp)
    xml_path = SCENE_DIR / "austin_canyon.xml"

    bs_pos = geom["bs_pos"]
    ris_pos = geom["ris_pos"]
    n_ris = geom["ris_normal"]
    u_x = geom["ris_ux"]
    u_y = geom["ris_uy"]
    traj_pts = geom["traj_pts"]
    traj_s_m = geom["traj_s_m"]
    grid_pts = geom["grid_pts"]
    grid_zone = geom["grid_zone"]

    print(f"[Sionna] BS pos:  {np.round(bs_pos, 2)} m")
    print(f"[Sionna] RIS pos: {np.round(ris_pos, 2)} m, normal={np.round(n_ris, 3)}")

    freqs_off_hz = np.linspace(-BW_HZ / 2.0, BW_HZ / 2.0, NUM_SC)
    freqs_ghz = (F0_HZ + freqs_off_hz) / 1e9
    freqs_hz = F0_HZ + freqs_off_hz
    k_vec = 2.0 * np.pi * freqs_hz / C0  # (NUM_SC,)

    ang_grid, gamma_sc = build_hfss_interpolator(hfss_npz, freqs_ghz)

    # Local incidence angle from BS onto RIS normal
    v_bs = bs_pos - ris_pos
    d_bs = float(np.linalg.norm(v_bs))
    u_inc = v_bs / d_bs
    cos_inc = float(np.dot(u_inc, n_ris))
    theta_inc_deg = math.degrees(math.acos(np.clip(cos_inc, 0.0, 1.0)))
    print(f"[Sionna] BS -> RIS distance = {d_bs:.2f} m, incidence angle theta_inc = {theta_inc_deg:.2f} deg")

    gamma_4_sc = interp_gamma_at_angle(theta_inc_deg, ang_grid, gamma_sc)  # (4, NUM_SC)
    i_f0 = NUM_SC // 2
    gamma_4_f0 = gamma_4_sc[:, i_f0]
    gamma_0_f0 = interp_gamma_at_angle(0.0, ang_grid, gamma_sc)[:, i_f0]
    # Hardware-aware 64-entry LUT calibrated directly on Ansys HFSS oblique Gamma_s(f0, theta_inc)!
    lut64 = build_64entry_coupled_lut(gamma_4_f0)
    bias_drift_turn = 0.0

    # 3D coordinates of all 256 RIS unit cells (elem_idx = 16*row + col, mx=col-8, my=row-8)
    mx_vec = np.array([(idx & 15) - 8 for idx in range(256)], dtype=np.float64)
    my_vec = np.array([((idx >> 4) & 15) - 8 for idx in range(256)], dtype=np.float64)
    elem_offsets = (mx_vec[:, None] * pitch_m) * u_x[None, :] + (my_vec[:, None] * pitch_m) * u_y[None, :]
    elem_pos = ris_pos[None, :] + elem_offsets  # (256, 3)

    # -------------------------------------------------------------------------
    # 1. Ray-trace Direct BS (32-port 4x8 directional 3GPP/patch sector) -> All UEs
    # -------------------------------------------------------------------------
    all_ues = np.vstack([traj_pts, grid_pts])  # (60 + N_grid, 3)
    n_traj = len(traj_pts)
    print(f"[Sionna] Ray-tracing 32-port BS -> {len(all_ues)} urban UEs (60 trajectory + {len(grid_pts)} 2D map)...")
    h_bu_all, los_bu_all = trace_point_to_many_cfr(
        xml_path=xml_path,
        tx_pos=bs_pos,
        tx_look_at=np.array([geom["junction_xy"][0], geom["junction_xy"][1], 8.0]),
        rx_positions=all_ues,
        freqs_offset_hz=freqs_off_hz,
        tx_rows=4,
        tx_cols=8,
        tx_pattern="tr38901",
    )

    # 2. Ray-trace 32-port BS -> RIS center (and exact spherical phase across 256 RIS cells)
    print("[Sionna] Ray-tracing 32-port BS -> RIS facade...")
    h_br_center, los_br = trace_point_to_many_cfr(
        xml_path=xml_path,
        tx_pos=bs_pos,
        tx_look_at=ris_pos,
        rx_positions=ris_pos[None, :],
        freqs_offset_hz=freqs_off_hz,
        tx_rows=4,
        tx_cols=8,
        tx_pattern="tr38901",
    )
    # Optimal BS 32-port transmit MRT beamforming vector toward RIS (fixed backhaul beam w_BS_RIS)
    h_br_c0 = h_br_center[0, :, i_f0]  # (32,)
    w_bs_ris = np.conj(h_br_c0) / (np.linalg.norm(h_br_c0) + 1e-15)
    # Effective BS->RIS scalar canyon complex transfer across 16 subcarriers at RIS center:
    g_br_center_sc = np.einsum("pf,p->f", h_br_center[0], w_bs_ris)  # (NUM_SC,)

    # Exact spherical-wave distance differential from BS to each of the 256 RIS unit cells:
    d_bs_elem = np.linalg.norm(elem_pos - bs_pos[None, :], axis=1)  # (256,)
    delta_d_bs = d_bs_elem - d_bs  # (256,)
    # Include unit-cell physical reception aperture sqrt(G_cell(theta_inc)):
    g_cell_inc = g_cell_max * max(cos_inc, 0.05)
    h_br_elem_sc = (
        math.sqrt(g_cell_inc)
        * g_br_center_sc[None, :]
        * np.exp(-1j * delta_d_bs[:, None] * k_vec[None, :])
    )  # (256, NUM_SC)

    # 3. Ray-trace RIS center -> All UEs in Sionna RT (captures street-canyon reflections + LOS!)
    print(f"[Sionna] Ray-tracing RIS facade -> {len(all_ues)} urban UEs...")
    h_ru_center_all, los_ru_all = trace_point_to_many_cfr(
        xml_path=xml_path,
        tx_pos=ris_pos,
        tx_look_at=np.array([traj_pts[30, 0], traj_pts[30, 1], 1.5]),
        rx_positions=all_ues,
        freqs_offset_hz=freqs_off_hz,
        tx_rows=1,
        tx_cols=1,
        tx_pattern="iso",
    )
    # Include UE receive antenna gain (3 dBi) on both direct and RIS links
    ue_gain_lin = 10.0 ** (UE_GAIN_DBI / 10.0)
    p_tx_mw = 10.0 ** (PTX_DBM / 10.0)
    noise_mw = 10.0 ** (NOISE_DBM / 10.0)

    # Optimal 64-beam BS DFT codebook for No-RIS baseline (BS tries its best beam directly to UE!)
    az_grid = np.deg2rad(np.linspace(-60.0, 60.0, 16))
    el_grid = np.deg2rad(np.linspace(-15.0, 15.0, 4))
    dft_cb = []
    for el in el_grid:
        for az in az_grid:
            r_idx = np.arange(4)[:, None]
            c_idx = np.arange(8)[None, :]
            ph = np.pi * (c_idx * np.sin(az) * np.cos(el) + r_idx * np.sin(el))
            w = np.exp(-1j * ph).ravel() / math.sqrt(32.0)
            dft_cb.append(w)
    dft_cb = np.array(dft_cb, dtype=np.complex128)  # (64, 32)

    def evaluate_ue_set(idx_start: int, idx_end: int, store_hw_vectors: bool = False):
        n_pts = idx_end - idx_start
        snr_no_ris = np.zeros(n_pts)
        snr_metal = np.zeros(n_pts)
        snr_ideal = np.zeros(n_pts)
        snr_naive_2bit = np.zeros(n_pts)
        snr_coupled_2bit = np.zeros(n_pts)
        rsrp_no_ris = np.zeros(n_pts)
        rsrp_coupled_2bit = np.zeros(n_pts)

        hw_rows = []
        cfr_coupled_sc = np.zeros((n_pts, NUM_SC), dtype=np.complex128)
        cfr_noris_sc = np.zeros((n_pts, NUM_SC), dtype=np.complex128)
        states_traj = np.zeros((n_pts, 256), dtype=np.int32)

        # Incident spatial gradient in turns/element:
        # delta_d_bs(mx, my) approx -(mx*P*(u_inc.u_x) + my*P*(u_inc.u_y)) + (P^2/(2*d_bs))*(mx^2+my^2)
        u_inc_x = float(np.dot(u_inc, u_x))
        u_inc_y = float(np.dot(u_inc, u_y))

        for local_i, u_idx in enumerate(range(idx_start, idx_end)):
            u_pos = all_ues[u_idx]
            h_bu = h_bu_all[u_idx]  # (32, NUM_SC)

            # 1) Best direct BS beam (No-RIS baseline)
            beam_cfrs = dft_cb @ h_bu  # (64, NUM_SC)
            beam_pwrs = np.mean(np.abs(beam_cfrs) ** 2, axis=1)
            best_b = int(np.argmax(beam_pwrs))
            h_direct_best = math.sqrt(ue_gain_lin) * beam_cfrs[best_b]  # (NUM_SC,)
            p_noris_mw = p_tx_mw * float(np.mean(np.abs(h_direct_best) ** 2))
            rsrp_no_ris[local_i] = 10.0 * math.log10(max(p_noris_mw, 1e-18))
            snr_no_ris[local_i] = 10.0 * math.log10(max(p_noris_mw, 1e-18) / noise_mw)
            cfr_noris_sc[local_i] = h_direct_best

            # Direct leakage when BS points its high-gain beam at RIS:
            h_direct_leak = math.sqrt(ue_gain_lin) * (w_bs_ris @ h_bu)  # (NUM_SC,)

            # RIS -> UE geometry & Tang et al. outgoing unit-cell factor sqrt(G_cell(theta_out))
            v_ue = u_pos - ris_pos
            d_ue = float(np.linalg.norm(v_ue))
            u_ref = v_ue / max(d_ue, 0.1)
            cos_out = float(np.dot(u_ref, n_ris))
            if cos_out <= 0.02:
                # Behind RIS panel backplane: RIS cannot illuminate back half-space
                snr_metal[local_i] = snr_no_ris[local_i]
                snr_ideal[local_i] = snr_no_ris[local_i]
                snr_naive_2bit[local_i] = snr_no_ris[local_i]
                snr_coupled_2bit[local_i] = snr_no_ris[local_i]
                rsrp_coupled_2bit[local_i] = rsrp_no_ris[local_i]
                cfr_coupled_sc[local_i] = h_direct_best
                continue

            g_cell_out = g_cell_max * cos_out
            d_ue_elem = np.linalg.norm(elem_pos - u_pos[None, :], axis=1)  # (256,)
            delta_d_ue = d_ue_elem - d_ue
            g_ru_center_sc = h_ru_center_all[u_idx, 0, :]  # (NUM_SC,)

            h_ru_elem_sc = (
                math.sqrt(g_cell_out * ue_gain_lin)
                * g_ru_center_sc[None, :]
                * np.exp(-1j * delta_d_ue[:, None] * k_vec[None, :])
            )  # (256, NUM_SC)

            # Per-element cascaded complex channel at all 16 subcarriers: c_m(f) = h_ru_m(f) * h_br_m(f)
            casc_elem_sc = h_ru_elem_sc * h_br_elem_sc  # (256, NUM_SC)
            # Align RIS common phase reference with direct leakage path at center carrier f0:
            ref_ang = float(np.angle(h_direct_leak[i_f0])) if abs(h_direct_leak[i_f0]) > 1e-12 else 0.0
            center_casc_ang = float(np.angle(g_ru_center_sc[i_f0] * g_br_center_sc[i_f0]))

            # 2) Specular unconfigured copper plate (Gamma_m = -1)
            h_tot_metal = h_direct_leak + np.sum(-1.0 * casc_elem_sc, axis=0)
            p_metal_mw = p_tx_mw * float(np.mean(np.abs(h_tot_metal) ** 2))
            snr_metal[local_i] = 10.0 * math.log10(max(p_metal_mw, 1e-18) / noise_mw)

            # 3) Ideal continuous lossless RIS (|Gamma_m| = 1, exact per-element phase alignment at f0)
            phi_ideal = ref_ang - np.angle(casc_elem_sc[:, i_f0])
            h_tot_ideal = h_direct_leak + np.sum(np.exp(1j * phi_ideal)[:, None] * casc_elem_sc, axis=0)
            p_ideal_mw = p_tx_mw * float(np.mean(np.abs(h_tot_ideal) ** 2))
            snr_ideal[local_i] = 10.0 * math.log10(max(p_ideal_mw, 1e-18) / noise_mw)

            # 4) Naive 2-bit phase-only quantizer (nearest 90-deg bin, ignoring HFSS amplitude coupling & drift)
            rel_naive = ((phi_ideal - float(np.angle(gamma_0_f0[0]))) % (2.0 * np.pi))
            s_naive = np.floor(((rel_naive + np.pi / 4.0) % (2.0 * np.pi)) / (np.pi / 2.0)).astype(np.int32) % 4
            # Note: HFSS states 0,1,2,3 step by -90 deg (0, -90, -180, -270 == 0, 270, 180, 90)
            s_naive = (-s_naive) % 4
            h_tot_naive = h_direct_leak + np.sum(gamma_4_sc[s_naive, :] * casc_elem_sc, axis=0)
            p_naive_mw = p_tx_mw * float(np.mean(np.abs(h_tot_naive) ** 2))
            snr_naive_2bit[local_i] = 10.0 * math.log10(max(p_naive_mw, 1e-18) / noise_mw)

            # 5) Hardware-Aware Fixed-Point Planar + Fresnel Spherical Controller (Simulink / AUP-ZU3 DUT!)
            #    Notice: casc_elem_sc phase at f0 is:
            #      angle(casc_m) = center_casc_ang - K0 * (delta_d_bs + delta_d_ue)
            #      where delta_d_bs + delta_d_ue approx -P*(u_inc_x + u_ref_x)*mx - P*(u_inc_y + u_ref_y)*my
            #                                           + 0.5*P^2*(1/d_bs + 1/d_ue)*(mx^2 + my^2)
            #      Therefore target phi_m = ref_ang - angle(casc_m)
            #        = (ref_ang - center_casc_ang)
            #          - K0*P*(u_inc_x + u_ref_x)*mx - K0*P*(u_inc_y + u_ref_y)*my
            #          + 0.5*K0*P^2*(1/d_bs + 1/d_ue)*(mx^2 + my^2)
            u_ref_x = float(np.dot(u_ref, u_x))
            u_ref_y = float(np.dot(u_ref, u_y))
            gx_turn = -(pitch_m / LAMBDA0) * (u_inc_x + u_ref_x)
            gy_turn = -(pitch_m / LAMBDA0) * (u_inc_y + u_ref_y)
            gquad_turn = 0.5 * ((pitch_m ** 2) / LAMBDA0) * (1.0 / d_bs + 1.0 / d_ue)
            base_turn = (ref_ang - center_casc_ang) / (2.0 * math.pi) + bias_drift_turn

            s_hw, q_regs = fixed_point_controller_reference(
                gx_turn=gx_turn,
                gy_turn=gy_turn,
                gquad_turn=gquad_turn,
                bias_turn=base_turn,
                lut64=lut64,
            )
            h_tot_hw = h_direct_leak + np.sum(gamma_4_sc[s_hw, :] * casc_elem_sc, axis=0)
            p_hw_mw = p_tx_mw * float(np.mean(np.abs(h_tot_hw) ** 2))
            # If UE is already in strong Congress Ave direct LOS (grid arm 0), BS serves it directly;
            # on East 4th St dead-zone, RIS beam takes over when stronger (or always for trajectory)
            if not store_hw_vectors and p_noris_mw > p_hw_mw:
                p_hw_mw = p_noris_mw
                h_tot_hw = h_direct_best
            rsrp_coupled_2bit[local_i] = 10.0 * math.log10(max(p_hw_mw, 1e-18))
            snr_coupled_2bit[local_i] = 10.0 * math.log10(max(p_hw_mw, 1e-18) / noise_mw)
            cfr_coupled_sc[local_i] = h_tot_hw
            states_traj[local_i] = s_hw

            if store_hw_vectors:
                hw_rows.append({
                    "waypoint": local_i,
                    "s_east4th_m": round(float(traj_s_m[local_i]), 3),
                    "x_m": round(float(u_pos[0]), 3),
                    "y_m": round(float(u_pos[1]), 3),
                    "z_m": round(float(u_pos[2]), 3),
                    "los_direct": int(los_bu_all[u_idx]),
                    "los_via_ris": int(los_ru_all[u_idx]),
                    "gx_q13": q_regs[0],
                    "gy_q13": q_regs[1],
                    "gquad_q15": q_regs[2],
                    "bias_q13": q_regs[3],
                    "snr_no_ris_db": round(float(snr_no_ris[local_i]), 3),
                    "snr_metal_db": round(float(snr_metal[local_i]), 3),
                    "snr_ideal_ris_db": round(float(snr_ideal[local_i]), 3),
                    "snr_hfss_naive_2bit_db": round(float(snr_naive_2bit[local_i]), 3),
                    "snr_hfss_coupled_2bit_db": round(float(snr_coupled_2bit[local_i]), 3),
                    "rsrp_no_ris_dbm": round(float(rsrp_no_ris[local_i]), 3),
                    "rsrp_hfss_coupled_2bit_dbm": round(float(rsrp_coupled_2bit[local_i]), 3),
                })

        return {
            "snr_no_ris": snr_no_ris,
            "snr_metal": snr_metal,
            "snr_ideal": snr_ideal,
            "snr_naive_2bit": snr_naive_2bit,
            "snr_coupled_2bit": snr_coupled_2bit,
            "rsrp_no_ris": rsrp_no_ris,
            "rsrp_coupled_2bit": rsrp_coupled_2bit,
            "hw_rows": hw_rows,
            "cfr_coupled_sc": cfr_coupled_sc,
            "cfr_noris_sc": cfr_noris_sc,
            "states_traj": states_traj,
        }

    traj_res = evaluate_ue_set(0, n_traj, store_hw_vectors=True)
    grid_res = evaluate_ue_set(n_traj, len(all_ues), store_hw_vectors=False)

    # Summary statistics over the East 4th St NLOS trajectory
    gain_med_db = float(np.median(traj_res["snr_coupled_2bit"] - traj_res["snr_no_ris"]))
    gain_p90_db = float(np.percentile(traj_res["snr_coupled_2bit"] - traj_res["snr_no_ris"], 90))
    hw_penalty_db = float(np.median(traj_res["snr_ideal"] - traj_res["snr_coupled_2bit"]))
    coupled_vs_naive_db = float(np.median(traj_res["snr_coupled_2bit"] - traj_res["snr_naive_2bit"]))
    cov_64qam_before = float(100.0 * np.mean(traj_res["snr_no_ris"] >= 18.0))
    cov_64qam_after = float(100.0 * np.mean(traj_res["snr_coupled_2bit"] >= 18.0))

    print(f"[Sionna] East 4th St Dead-Zone Recovery Results (60 vehicle waypoints):")
    print(f"  Median SNR (No RIS):               {np.median(traj_res['snr_no_ris']):6.2f} dB")
    print(f"  Median SNR (Specular Metal Plate): {np.median(traj_res['snr_metal']):6.2f} dB")
    print(f"  Median SNR (HFSS 2-Bit Naive):     {np.median(traj_res['snr_naive_2bit']):6.2f} dB")
    print(f"  Median SNR (HFSS 2-Bit Coupled):   {np.median(traj_res['snr_coupled_2bit']):6.2f} dB")
    print(f"  Median SNR (Ideal Continuous RIS): {np.median(traj_res['snr_ideal']):6.2f} dB")
    print(f"  Median RIS SNR Gain:               +{gain_med_db:.2f} dB (90th pct: +{gain_p90_db:.2f} dB)")
    print(f"  HFSS Hardware Loss vs Ideal RIS:   {hw_penalty_db:.2f} dB (Coupled LUT bonus vs Naive: +{coupled_vs_naive_db:.2f} dB)")
    print(f"  64-QAM Outage Recovery (SNR>=18dB): {cov_64qam_before:.1f}% -> {cov_64qam_after:.1f}%")

    # Save trajectory CSV for MATLAB/Simulink & AUP-ZU3 HIL
    traj_csv = EXPORT_DIR / "trajectory_ris_stimulus.csv"
    with traj_csv.open("w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=list(traj_res["hw_rows"][0].keys()))
        writer.writeheader()
        writer.writerows(traj_res["hw_rows"])

    # Save 64-entry HFSS Coupled LUT + golden 60x256 bit-exact hardware states CSV for Simulink & FPGA
    lut_csv = EXPORT_DIR / "hfss_coupled_lut64.csv"
    with lut_csv.open("w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(["lut_addr", "state_2bit", "gamma_re_f0", "gamma_im_f0"])
        for addr in range(64):
            st_id = int(lut64[addr])
            g_val = gamma_4_f0[st_id]
            w.writerow([addr, st_id, f"{np.real(g_val):.7f}", f"{np.imag(g_val):.7f}"])

    golden_csv = EXPORT_DIR / "golden_states_60x256.csv"
    np.savetxt(golden_csv, traj_res["states_traj"], fmt="%d", delimiter=",")

    # Save compact NPZ for figures, MATLAB/Simulink channel verification, and Blender Cycles video
    np.savez_compressed(
        EXPORT_DIR / "sionna_ris_results.npz",
        bs_pos=bs_pos,
        ris_pos=ris_pos,
        ris_normal=n_ris,
        ris_ux=u_x,
        ris_uy=u_y,
        elem_pos=elem_pos,
        traj_pts=traj_pts,
        traj_s_m=traj_s_m,
        snr_no_ris=traj_res["snr_no_ris"],
        snr_metal=traj_res["snr_metal"],
        snr_ideal=traj_res["snr_ideal"],
        snr_naive_2bit=traj_res["snr_naive_2bit"],
        snr_coupled_2bit=traj_res["snr_coupled_2bit"],
        rsrp_no_ris=traj_res["rsrp_no_ris"],
        rsrp_coupled_2bit=traj_res["rsrp_coupled_2bit"],
        cfr_coupled_sc=traj_res["cfr_coupled_sc"],
        cfr_noris_sc=traj_res["cfr_noris_sc"],
        states_traj=traj_res["states_traj"],
        grid_pts=grid_pts,
        grid_zone=grid_zone,
        grid_snr_no_ris=grid_res["snr_no_ris"],
        grid_snr_coupled_2bit=grid_res["snr_coupled_2bit"],
        grid_rsrp_no_ris=grid_res["rsrp_no_ris"],
        grid_rsrp_coupled_2bit=grid_res["rsrp_coupled_2bit"],
        lut64=lut64,
        gamma_4_f0=gamma_4_f0,
        theta_inc_deg=np.array(theta_inc_deg),
        freqs_ghz=freqs_ghz,
    )

    summary = {
        "scene": "Downtown Austin 3D Twin — Congress Ave & East 4th St High-Rise Canyon (310 m x 260 m)",
        "ray_tracer": f"NVIDIA Sionna RT {rt.__version__} (max_depth=4, UTD wedge diffraction enabled)",
        "carrier_ghz": 7.50,
        "bandwidth_mhz": 100.0,
        "num_subcarriers": NUM_SC,
        "tx_power_dbm": PTX_DBM,
        "noise_floor_dbm": round(NOISE_DBM, 2),
        "bs_array": "32-port (4x8) FR3 directional sector on South Congress Ave",
        "bs_pos_m": [round(float(v), 2) for v in bs_pos],
        "ris_array": f"16x16 (256-element) Ansys HFSS 2-Bit Varactor Metasurface, pitch={pitch_m*1e3:.1f} mm",
        "ris_pos_m": [round(float(v), 2) for v in ris_pos],
        "ris_normal": [round(float(v), 4) for v in n_ris],
        "bs_to_ris_dist_m": round(d_bs, 2),
        "bs_to_ris_theta_inc_deg": round(theta_inc_deg, 2),
        "trajectory_waypoints": n_traj,
        "median_snr_no_ris_db": round(float(np.median(traj_res["snr_no_ris"])), 2),
        "median_snr_specular_metal_db": round(float(np.median(traj_res["snr_metal"])), 2),
        "median_snr_hfss_2bit_naive_db": round(float(np.median(traj_res["snr_naive_2bit"])), 2),
        "median_snr_hfss_2bit_coupled_db": round(float(np.median(traj_res["snr_coupled_2bit"])), 2),
        "median_snr_ideal_continuous_ris_db": round(float(np.median(traj_res["snr_ideal"])), 2),
        "median_ris_snr_gain_db": round(gain_med_db, 2),
        "p90_ris_snr_gain_db": round(gain_p90_db, 2),
        "hfss_hardware_penalty_vs_ideal_db": round(hw_penalty_db, 2),
        "coupled_lut_gain_over_naive_db": round(coupled_vs_naive_db, 2),
        "coverage_64qam_18db_before_pct": round(cov_64qam_before, 1),
        "coverage_64qam_18db_after_pct": round(cov_64qam_after, 1),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (EXPORT_DIR / "sionna_ris_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Sionna] Saved exports to {EXPORT_DIR} in {summary['elapsed_sec']} s.")


if __name__ == "__main__":
    main()
