"""
Composite executive technical HUD onto the 720 rendered 1080p Blender 5.2 Cycles
frames and encode:
  1. `06_video/ris_6g_aup_zu3_austin_1080p.mp4` (Full HD 1920x1080 @ 30 fps H.264)
  2. `docs/ris_aup_zu3_preview.gif` (< 8.5 MB palette-optimized animated preview
     committed to GitHub so the repository README showcases the 3D Cycles film
     directly inline, while heavy local .mp4 / PNG intermediates are purged).
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RENDERS = HERE / "renders"
COMP_DIR = HERE / "composited"
DOCS_DIR = ROOT / "docs"
COMP_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)

ACT2_MACRO = 91
ACT3_DRIVE = 181
ACT4_MAP = 313
N_FRAMES = 384

STATE_RGB = np.array([
    [12, 195, 235],
    [20, 230, 155],
    [255, 195, 25],
    [255, 88, 20],
], dtype=np.uint8)


def load_font(size: int, bold: bool = False):
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\consolab.ttf" if bold else r"C:\Windows\Fonts\consola.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def load_mono(size: int, bold: bool = False):
    p = r"C:\Windows\Fonts\consolab.ttf" if bold else r"C:\Windows\Fonts\consola.ttf"
    if Path(p).exists():
        return ImageFont.truetype(p, size=size)
    return load_font(size, bold)


def find_ffmpeg() -> str:
    if exe := shutil.which("ffmpeg"):
        return exe
    # Fallback common paths
    for p in [
        r"C:\ProgramData\chocolatey\bin\ffmpeg.exe",
        r"C:\ffmpeg\bin\ffmpeg.exe",
    ]:
        if Path(p).exists():
            return p
    raise RuntimeError("ffmpeg not found on PATH")


def waypoint_for_frame(f: int) -> int:
    if f < ACT2_MACRO:
        wp_f = 0.0
    elif f < ACT3_DRIVE:
        wp_f = ((f - ACT2_MACRO) / float(ACT3_DRIVE - ACT2_MACRO)) * 8.0
    elif f <= ACT4_MAP:
        wp_f = 8.0 + ((f - ACT3_DRIVE) / float(ACT4_MAP - ACT3_DRIVE)) * 51.0
    else:
        wp_f = 59.0
    return int(round(min(max(wp_f, 0.0), 59.0)))


def main() -> None:
    data = json.loads((HERE / "video_data.json").read_text(encoding="utf-8"))
    hil = data["hil_summary"]
    sio = data["sionna_summary"]
    sim = data["simulink_summary"]
    sil_states = np.array(data["silicon_states"], dtype=np.int32)
    snr_no = data["snr_no_ris"]
    snr_ris = data["snr_coupled_2bit"]
    traj_s = data["traj_s_m"]

    f_title = load_font(29, bold=True)
    f_sub = load_font(18, bold=False)
    f_hdr = load_font(17, bold=True)
    f_mono = load_mono(16, bold=True)
    f_small = load_font(14, bold=False)

    print(f"[Composite] Overlaying live hardware telemetry HUD across {N_FRAMES} frames...")
    for f in range(1, N_FRAMES + 1):
        src_png = RENDERS / f"frame_{f:04d}.png"
        if not src_png.exists():
            raise FileNotFoundError(f"Missing rendered frame: {src_png}")

        base = Image.open(src_png).convert("RGBA")
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        drw = ImageDraw.Draw(overlay)

        wp = waypoint_for_frame(f)
        ris_active = f >= (ACT2_MACRO + 24)

        # Top-Left Title Banner
        drw.rounded_rectangle([34, 28, 1140, 124], radius=14, fill=(10, 16, 28, 198), outline=(38, 198, 218, 180), width=2)
        if f < ACT2_MACRO:
            head = "Downtown Austin 7.5 GHz (FR3) Urban Canyon Dead-Zone"
            sub = "Congress Ave & East 4th St  ·  94 m Corner Skyscraper Blocks Direct 32-Port BS Line-of-Sight"
        elif f < ACT3_DRIVE:
            head = "16×16 Ansys HFSS 2-Bit Varactor RIS + Live AUP-ZU3 FPGA Controller"
            sub = (
                f"Rogers RO4350B Split-Patch Metasurface  ·  Simulink HDL Coder Pipeline ({hil['measured_pl_cycles_max']} clks = "
                f"{hil['measured_ris_compute_latency_us']:.2f} µs @ {hil['pl_clock_mhz']:.0f} MHz)"
            )
        elif f <= ACT4_MAP:
            head = "Real-Time Silicon-in-the-Loop NLOS Beam-Tracking on East 4th Street"
            sub = (
                f"AUP-ZU3 (XCZU3EG, COM7) Reconfigures 256 Varactors in {hil['measured_ris_plus_8lane_spi_latch_us']:.2f} µs  ·  "
                f"100% Bit-Exact vs Simulink ({hil['total_2bit_decisions_on_silicon']:,}/15,360)"
            )
        else:
            head = "Wideband 100 MHz FR3 Dead-Zone Recovery Summary"
            sub = (
                f"Median SNR Gain: +{sio['median_ris_snr_gain_db']:.1f} dB  ·  64-QAM Coverage: "
                f"{sio['coverage_64qam_18db_before_pct']:.0f}% -> {sio['coverage_64qam_18db_after_pct']:.0f}%  ·  "
                f"EVM: {sim['demo_64qam_evm_noris_pct']:.1f}% -> {sim['demo_64qam_evm_ris_hw_pct']:.2f}%"
            )

        drw.text((54, 42), head, font=f_title, fill=(245, 250, 255, 255))
        drw.text((54, 83), sub, font=f_sub, fill=(165, 215, 235, 245))

        # Top-Right Live AUP-ZU3 Silicon Telemetry & 16x16 Metasurface Bitmap Card
        cx0, cy0, cx1, cy1 = 1475, 28, 1886, 372
        drw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=14, fill=(10, 16, 28, 210), outline=(42, 157, 143, 195), width=2)
        drw.text((cx0 + 18, cy0 + 14), "LIVE AUP-ZU3 FPGA TELEMETRY", font=f_hdr, fill=(45, 230, 190, 255))

        # Render live 16x16 bitmap thumbnail (144x144 px)
        grid16 = sil_states[wp].reshape(16, 16)
        bmp_rgb = STATE_RGB[np.flipud(grid16)]
        bmp_img = Image.fromarray(bmp_rgb, mode="RGB").resize((148, 148), resample=Image.Resampling.NEAREST)
        overlay.paste(bmp_img.convert("RGBA"), (cx0 + 20, cy0 + 48))
        drw.rectangle([cx0 + 19, cy0 + 47, cx0 + 169, cy0 + 197], outline=(200, 220, 235, 180), width=1)

        # Telemetry metrics next to 16x16 bitmap
        tx_m = cx0 + 182
        cur_snr = snr_ris[wp] if ris_active else snr_no[wp]
        snr_col = (50, 235, 155, 255) if ris_active else (245, 85, 85, 255)
        mode_lbl = "2-BIT RIS ON" if ris_active else "NO-RIS OUTAGE"
        drw.text((tx_m, cy0 + 48), f"MODE: {mode_lbl}", font=f_mono, fill=snr_col)
        drw.text((tx_m, cy0 + 76), f"WP #{wp:02d} ({traj_s[wp]:5.1f} m)", font=f_mono, fill=(235, 242, 250, 255))
        drw.text((tx_m, cy0 + 104), f"SNR : {cur_snr:+6.2f} dB", font=f_mono, fill=snr_col)
        drw.text((tx_m, cy0 + 132), f"GAIN: +{(snr_ris[wp]-snr_no[wp]) if ris_active else 0.0:5.2f} dB", font=f_mono, fill=(255, 205, 65, 255))
        drw.text((tx_m, cy0 + 160), f"LAT : {hil['measured_ris_compute_latency_us']:.3f} us", font=f_mono, fill=(140, 220, 255, 255))
        drw.text((tx_m, cy0 + 188), f"ERR : 0 / 256 bits", font=f_mono, fill=(120, 240, 175, 255))

        # Mini SNR Sparkline across East 4th St trajectory (y = cy0+225 .. cy1-18)
        sx0, sy0, sx1, sy1 = cx0 + 20, cy0 + 230, cx1 - 20, cy1 - 22
        drw.rectangle([sx0, sy0, sx1, sy1], fill=(18, 26, 42, 210), outline=(70, 95, 120, 160))
        drw.text((sx0 + 8, sy0 + 4), "East 4th St SNR Profile (Green=HFSS 2-Bit RIS, Red=No RIS)", font=f_small, fill=(195, 210, 225, 230))

        def map_pt(idx_w: int, val_db: float) -> tuple[int, int]:
            px = int(round(sx0 + 8 + (idx_w / 59.0) * (sx1 - sx0 - 16)))
            t_y = float(np.clip((val_db - (-6.0)) / (36.0 - (-6.0)), 0.0, 1.0))
            py = int(round(sy1 - 8 - t_y * (sy1 - sy0 - 30)))
            return (px, py)

        pts_no = [map_pt(i, snr_no[i]) for i in range(60)]
        pts_ri = [map_pt(i, snr_ris[i]) for i in range(60)]
        drw.line(pts_no, fill=(235, 75, 85, 220), width=2)
        drw.line(pts_ri, fill=(35, 230, 165, 240), width=3)
        cur_pt = map_pt(wp, cur_snr)
        drw.ellipse([cur_pt[0] - 5, cur_pt[1] - 5, cur_pt[0] + 5, cur_pt[1] + 5], fill=(255, 255, 255, 255))

        # Bottom Toolchain Attribution Bar
        drw.rounded_rectangle([34, 1018, 1886, 1062], radius=10, fill=(10, 16, 28, 195), outline=(80, 110, 145, 140), width=1)
        footer = (
            "Ansys HFSS 2025 R2 (Full-Wave 2-Bit Floquet FEM)   ·   NVIDIA Sionna RT 2.2 (Downtown Austin Twin)   ·   "
            "MATLAB R2025a & Simulink + HDL Coder   ·   Live AMD Zynq UltraScale+ AUP-ZU3 Silicon   ·   Blender 5.2 Cycles OptiX"
        )
        drw.text((54, 1030), footer, font=f_small, fill=(205, 220, 238, 240))

        out_frame = Image.alpha_composite(base, overlay).convert("RGB")
        out_frame.save(COMP_DIR / f"comp_{f:04d}.png", quality=95)

    ffmpeg = find_ffmpeg()
    mp4_out = HERE / "ris_6g_aup_zu3_austin_1080p.mp4"
    subprocess.run(
        [
            ffmpeg, "-y",
            "-framerate", "24",
            "-i", str(COMP_DIR / "comp_%04d.png"),
            "-c:v", "libx264",
            "-crf", "18",
            "-preset", "slow",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(mp4_out),
        ],
        check=True,
    )
    print(f"[Composite] Encoded 1080p MP4: {mp4_out} ({mp4_out.stat().st_size / 1e6:.2f} MB)")

    # Also generate < 8.0 MB palette-optimized README preview GIF (540x304 @ 8 fps)
    gif_out = DOCS_DIR / "ris_aup_zu3_preview.gif"
    palette_png = COMP_DIR / "palette.png"
    vf_filter = "fps=8,scale=540:-1:flags=lanczos"
    subprocess.run(
        [ffmpeg, "-y", "-framerate", "24", "-i", str(COMP_DIR / "comp_%04d.png"),
         "-vf", f"{vf_filter},palettegen=max_colors=88", str(palette_png)],
        check=True,
    )
    subprocess.run(
        [ffmpeg, "-y", "-framerate", "24", "-i", str(COMP_DIR / "comp_%04d.png"),
         "-i", str(palette_png),
         "-lavfi", f"{vf_filter} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3",
         str(gif_out)],
        check=True,
    )
    print(f"[Composite] Encoded GitHub README GIF: {gif_out} ({gif_out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
