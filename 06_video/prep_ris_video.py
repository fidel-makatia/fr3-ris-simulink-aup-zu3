"""
Prepare lightweight JSON + 60 tiny (16x16 px) live AUP-ZU3 silicon state bitmap
textures + street-level SNR recovery overlay PNG for the low-RAM RTX 4070 OptiX
Blender 5.2 Cycles film (`06_video/render_ris_blender.py`).
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from shapely.geometry import MultiPolygon, Polygon


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HFSS_DIR = ROOT / "01_hfss_ris" / "export"
SIONNA_DIR = ROOT / "02_sionna_ris" / "export"
SCENE_DIR = ROOT / "02_sionna_ris" / "scene"
SIM_DIR = ROOT / "03_simulink_rtl" / "export"
FPGA_DIR = ROOT / "04_fpga_hil" / "export"

TEX_DIR = HERE / "ris_state_seq"
TEX_DIR.mkdir(parents=True, exist_ok=True)

# 4 vivid physical 2-bit state RGB colors for RIS varactor glow:
#   00 (0 deg):   Deep Cyan      (12, 195, 235)
#   01 (90 deg):  Emerald Teal   (20, 230, 155)
#   10 (180 deg): Warm Gold      (255, 195, 25)
#   11 (270 deg): Electric Amber (255, 88, 20)
STATE_RGB = np.array([
    [12, 195, 235],
    [20, 230, 155],
    [255, 195, 25],
    [255, 88, 20],
], dtype=np.uint8)


def turbo_like_rgba(snr_db: float, vmin: float = -4.0, vmax: float = 34.0) -> tuple[int, int, int, int]:
    t = float(np.clip((snr_db - vmin) / (vmax - vmin), 0.0, 1.0))
    # Smooth perceptual ramp: crimson/violet (dead-zone) -> cyan -> emerald -> gold/orange (strong)
    stops = [
        (0.00, (130, 20, 65)),
        (0.28, (220, 55, 65)),
        (0.50, (25, 175, 220)),
        (0.74, (35, 225, 135)),
        (1.00, (255, 185, 25)),
    ]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            u = (t - t0) / max(t1 - t0, 1e-6)
            rgb = [int(round(c0[k] * (1.0 - u) + c1[k] * u)) for k in range(3)]
            return (rgb[0], rgb[1], rgb[2], 215)
    return (255, 185, 25, 215)


def main() -> None:
    d_sio = np.load(SIONNA_DIR / "sionna_ris_results.npz")
    sio_meta = json.loads((SIONNA_DIR / "sionna_ris_summary.json").read_text(encoding="utf-8"))
    hfss_meta = json.loads((HFSS_DIR / "ris_unitcell_summary.json").read_text(encoding="utf-8"))
    sim_meta = json.loads((SIM_DIR / "simulink_rtl_summary.json").read_text(encoding="utf-8"))
    hil_meta = json.loads((FPGA_DIR / "hardware_hil_summary.json").read_text(encoding="utf-8"))

    sil_states = np.loadtxt(FPGA_DIR / "fpga_silicon_states_60x256.csv", dtype=np.int32, delimiter=",")

    # 1. Write 60 tiny 16x16 PNGs AND one single 960x16 (60*16 x 16) horizontal atlas PNG
    #    for deterministic zero-RAM UV-shifted Cycles shader playback across any frame chunk!
    atlas_strips = []
    for wp in range(60):
        grid = sil_states[wp].reshape(16, 16)
        # Flip vertically so row 0 is at UV v=0 bottom
        rgb_img = STATE_RGB[np.flipud(grid)]
        atlas_strips.append(rgb_img)
        Image.fromarray(rgb_img, mode="RGB").save(TEX_DIR / f"state_{wp+1:04d}.png")
    atlas_rgb = np.concatenate(atlas_strips, axis=1)  # shape (16, 960, 3)
    Image.fromarray(atlas_rgb, mode="RGB").save(HERE / "ris_state_atlas.png")

    # 2. Generate crisp street-level 2D SNR heatmap texture for Act 4 bird's-eye reveal
    x0, x1, y0, y1 = -90.0, 150.0, -40.0, 160.0
    W, H = 1024, 854
    hm = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    drw = ImageDraw.Draw(hm)
    grid_pts = d_sio["grid_pts"]
    grid_snr = d_sio["grid_snr_coupled_2bit"]
    for pt, snr_v in zip(grid_pts, grid_snr):
        px = int(round((pt[0] - x0) / (x1 - x0) * (W - 1)))
        py = int(round((1.0 - (pt[1] - y0) / (y1 - y0)) * (H - 1)))
        if 0 <= px < W and 0 <= py < H:
            col = turbo_like_rgba(float(snr_v))
            r_px = 18
            drw.ellipse([px - r_px, py - r_px, px + r_px, py + r_px], fill=col)
    hm = hm.filter(ImageFilter.GaussianBlur(radius=9.0))
    hm.save(HERE / "snr_heatmap_ris.png")

    # 3. Extract clean building footprints & heights for single-bmesh procedural architecture
    fp = gpd.read_file(SCENE_DIR / "canyon_buildings.geojson")
    bld_list = []
    for _, row in fp.iterrows():
        h = float(row.height_m)
        geom = row.geometry
        polys = [geom] if isinstance(geom, Polygon) else list(geom.geoms) if isinstance(geom, MultiPolygon) else []
        for poly in polys:
            coords = [[round(float(x), 3), round(float(y), 3)] for x, y in list(poly.exterior.coords)[:-1]]
            if len(coords) >= 3:
                bld_list.append({"h": round(h, 2), "xy": coords})

    st_gdf = gpd.read_file(SCENE_DIR / "canyon_streets.geojson")
    streets_list = []
    for _, row in st_gdf.iterrows():
        geom = row.geometry
        lines = [geom] if geom.geom_type == "LineString" else list(geom.geoms) if hasattr(geom, "geoms") else []
        for ln in lines:
            pts = [[round(float(x), 3), round(float(y), 3)] for x, y in ln.coords]
            if len(pts) >= 2:
                streets_list.append(pts)

    vdata = {
        "bs_pos": [round(float(v), 3) for v in d_sio["bs_pos"]],
        "ris_pos": [round(float(v), 3) for v in d_sio["ris_pos"]],
        "ris_normal": [round(float(v), 5) for v in d_sio["ris_normal"]],
        "ris_ux": [round(float(v), 5) for v in d_sio["ris_ux"]],
        "ris_uy": [round(float(v), 5) for v in d_sio["ris_uy"]],
        "heatmap_extent": [x0, x1, y0, y1],
        "traj_pts": [[round(float(x), 3), round(float(y), 3), round(float(z), 3)] for x, y, z in d_sio["traj_pts"]],
        "traj_s_m": [round(float(v), 2) for v in d_sio["traj_s_m"]],
        "snr_no_ris": [round(float(v), 2) for v in d_sio["snr_no_ris"]],
        "snr_coupled_2bit": [round(float(v), 2) for v in d_sio["snr_coupled_2bit"]],
        "snr_ideal": [round(float(v), 2) for v in d_sio["snr_ideal"]],
        "rsrp_no_ris": [round(float(v), 2) for v in d_sio["rsrp_no_ris"]],
        "rsrp_coupled_2bit": [round(float(v), 2) for v in d_sio["rsrp_coupled_2bit"]],
        "silicon_states": sil_states.tolist(),
        "buildings": bld_list,
        "streets": streets_list,
        "hfss_summary": hfss_meta,
        "sionna_summary": sio_meta,
        "simulink_summary": sim_meta,
        "hil_summary": hil_meta,
    }
    (HERE / "video_data.json").write_text(json.dumps(vdata, indent=2), encoding="utf-8")
    print(f"[VideoPrep] Prepared video_data.json ({len(bld_list)} buildings, 60 silicon 16x16 textures).")


if __name__ == "__main__":
    main()
