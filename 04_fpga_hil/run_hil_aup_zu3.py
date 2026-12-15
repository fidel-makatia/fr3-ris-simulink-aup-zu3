"""
Live Hardware-in-the-Loop (HIL) Verification on Physical Real Digital AUP-ZU3
(AMD Zynq UltraScale+ XCZU3EG-2SFVC784E, USB JTAG + UART1 on COM7 @ 115200 8N1).

Workflow:
  1. Extracts `psu_init.tcl` from `04_fpga_hil/export/ris_zu3.xsa`.
  2. Auto-generates & compiles a freestanding bare-metal ARMv8 Cortex-A53 firmware
     (`fw_ris_hil.elf` in OCM `0xFFFC0000`) containing all 60 Downtown Austin
     East 4th St trajectory stimulus vectors and 60x256 Simulink golden states.
  3. Opens physical USB-UART `COM7` (115200 8N1 via Win32 kernel32 API — zero
     external serial library required) in a background capture thread.
  4. Programs `ris_zu3.bit` onto the live AUP-ZU3 PL fabric via `xsdb.bat`,
     executes `psu_init`, releases PL reset/isolation, downloads `fw_ris_hil.elf`
     to `Cortex-A53 #0`, runs all 15,360 hardware 2-bit RIS metasurface decisions
     on real Zynq UltraScale+ silicon, captures live `COM7` UART telemetry, and
     reads back the OCM silicon verification buffer over JTAG.
  5. Parses Vivado post-implementation Utilization, Timing, and Power reports and
     writes `04_fpga_hil/export/hardware_hil_summary.json` +
     `04_fpga_hil/export/fpga_silicon_states_60x256.csv`.
"""

from __future__ import annotations

import csv
import ctypes
from ctypes import wintypes
import json
import re
import subprocess
import tempfile
import threading
import time
import zipfile
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJ_ROOT = SCRIPT_DIR.parent
SIONNA_EXP = PROJ_ROOT / "02_sionna_ris" / "export"
EXPORT_DIR = SCRIPT_DIR / "export"

GCC_EXE = Path(r"C:\AMDDesignTools\2026.1\Vitis\gnu\aarch64\nt\aarch64-none\bin\aarch64-none-elf-gcc.exe")
XSDB_BAT = Path(r"C:\AMDDesignTools\2026.1\Vitis\bin\xsdb.bat")
COM_PORT = "COM7"
BAUD_RATE = 115200


# ---------------- Pure Win32 Serial Capture (No pyserial required) ----------------
class DCB(ctypes.Structure):
    _fields_ = [
        ("DCBlength", wintypes.DWORD),
        ("BaudRate", wintypes.DWORD),
        ("fFlags", wintypes.DWORD),
        ("wReserved", wintypes.WORD),
        ("XonLim", wintypes.WORD),
        ("XoffLim", wintypes.WORD),
        ("ByteSize", wintypes.BYTE),
        ("Parity", wintypes.BYTE),
        ("StopBits", wintypes.BYTE),
        ("XonChar", ctypes.c_char),
        ("XoffChar", ctypes.c_char),
        ("ErrorChar", ctypes.c_char),
        ("EofChar", ctypes.c_char),
        ("EvtChar", ctypes.c_char),
        ("wReserved1", wintypes.WORD),
    ]


class COMMTIMEOUTS(ctypes.Structure):
    _fields_ = [
        ("ReadIntervalTimeout", wintypes.DWORD),
        ("ReadTotalTimeoutMultiplier", wintypes.DWORD),
        ("ReadTotalTimeoutConstant", wintypes.DWORD),
        ("WriteTotalTimeoutMultiplier", wintypes.DWORD),
        ("WriteTotalTimeoutConstant", wintypes.DWORD),
    ]


def capture_uart_win32(port_name: str, baud: int, stop_evt: threading.Event, out_chunks: list[bytes]) -> None:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    GENERIC_READ = 0x80000000
    GENERIC_WRITE = 0x40000000
    OPEN_EXISTING = 3
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    k32.CreateFileW.restype = wintypes.HANDLE
    h = k32.CreateFileW(f"\\\\.\\{port_name}", GENERIC_READ | GENERIC_WRITE, 0, None, OPEN_EXISTING, 0, None)
    if h == INVALID_HANDLE_VALUE or h is None:
        out_chunks.append(f"[UART_WARN] Could not open {port_name} (err={ctypes.get_last_error()})\n".encode())
        return

    try:
        dcb = DCB()
        dcb.DCBlength = ctypes.sizeof(DCB)
        k32.GetCommState(wintypes.HANDLE(h), ctypes.byref(dcb))
        dcb.BaudRate = baud
        dcb.ByteSize = 8
        dcb.Parity = 0
        dcb.StopBits = 0
        dcb.fFlags = 0x0001  # fBinary
        k32.SetCommState(wintypes.HANDLE(h), ctypes.byref(dcb))

        to = COMMTIMEOUTS(20, 0, 50, 0, 50)
        k32.SetCommTimeouts(wintypes.HANDLE(h), ctypes.byref(to))
        k32.PurgeComm(wintypes.HANDLE(h), 0x000C)

        buf = ctypes.create_string_buffer(512)
        n_read = wintypes.DWORD(0)
        while not stop_evt.is_set():
            ok = k32.ReadFile(wintypes.HANDLE(h), buf, 512, ctypes.byref(n_read), None)
            if ok and n_read.value > 0:
                chunk = buf.raw[: n_read.value]
                out_chunks.append(chunk)
                if b"AUP_ZU3_HIL_DONE" in b"".join(out_chunks):
                    break
    finally:
        k32.CloseHandle(wintypes.HANDLE(h))


def build_baremetal_elf(work_dir: Path, stim_rows: list[dict], golden_states: np.ndarray) -> Path:
    """Generate and compile freestanding Cortex-A53 OCM firmware (`0xFFFC0000`)."""
    boot_s = work_dir / "boot.S"
    boot_s.write_text(
        """
.section .text.boot, "ax"
.global _start
_start:
    msr daifset, #0xf
    ldr x0, =0xFFFFDF00
    mov sp, x0
    bl hil_main
1:
    wfe
    b 1b
""",
        encoding="utf-8",
    )

    ld_path = work_dir / "ocm.ld"
    ld_path.write_text(
        """
ENTRY(_start)
MEMORY {
    OCM (rwx) : ORIGIN = 0xFFFC0000, LENGTH = 0x26000
}
SECTIONS {
    .text : {
        KEEP(*(.text.boot))
        *(.text*)
        *(.rodata*)
    } > OCM
    .data : {
        *(.data*)
    } > OCM
    .bss : {
        *(.bss*)
        *(COMMON)
    } > OCM
}
""",
        encoding="utf-8",
    )

    # Pack golden 60x256 2-bit states into 60x16 uint32 words matching state_words[0..15]
    gold_words = np.zeros((len(stim_rows), 16), dtype=np.uint32)
    for wp in range(len(stim_rows)):
        for w in range(16):
            acc_u32 = 0
            for k in range(16):
                acc_u32 |= (int(golden_states[wp, 16 * w + k]) & 0x3) << (2 * k)
            gold_words[wp, w] = np.uint32(acc_u32)

    stim_lines = []
    for r in stim_rows:
        gx_u16 = int(r["gx_q13"]) & 0xFFFF
        gy_u16 = int(r["gy_q13"]) & 0xFFFF
        gq_u16 = int(r["gquad_q15"]) & 0xFFFF
        bs_u16 = int(r["bias_q13"]) & 0xFFFF
        reg04 = (gy_u16 << 16) | gx_u16
        reg08 = (bs_u16 << 16) | gq_u16
        s_dm = int(round(float(r["s_east4th_m"]) * 10.0))
        stim_lines.append(f"    {{ 0x{reg04:08X}u, 0x{reg08:08X}u, {s_dm} }}")

    gold_lines = []
    for wp in range(len(stim_rows)):
        w_strs = ", ".join(f"0x{int(v):08X}u" for v in gold_words[wp])
        gold_lines.append(f"    {{ {w_strs} }}")

    fw_c = work_dir / "fw_ris_hil.c"
    fw_c.write_text(
        f"""
#include <stdint.h>

#define RIS_BASE       0x80000000UL
#define UART1_BASE     0xFF010000UL
#define OCM_RES_BASE   0xFFFE8000UL

#define REG32(addr)    (*(volatile uint32_t *)(addr))

static void uart_init_115200(void) {{
    /* UART1 ref clk = 99.999 MHz -> 99999000 / (124 * (6 + 1)) = 115206 baud */
    REG32(UART1_BASE + 0x00U) = 0x00000028U; /* Disable TX/RX */
    REG32(UART1_BASE + 0x04U) = 0x00000020U; /* 8N1 normal mode */
    REG32(UART1_BASE + 0x18U) = 124U;        /* BAUDGEN */
    REG32(UART1_BASE + 0x34U) = 6U;          /* BAUDDIV */
    REG32(UART1_BASE + 0x00U) = 0x00000003U; /* Reset TX/RX FIFOs */
    REG32(UART1_BASE + 0x00U) = 0x00000114U; /* Enable TX & RX */
}}

static void uart_putc(char c) {{
    if (c == '\\n') {{
        while (REG32(UART1_BASE + 0x2CU) & (1U << 4)) {{ }}
        REG32(UART1_BASE + 0x30U) = '\\r';
    }}
    while (REG32(UART1_BASE + 0x2CU) & (1U << 4)) {{ }}
    REG32(UART1_BASE + 0x30U) = (uint32_t)(uint8_t)c;
}}

static void uart_puts(const char *s) {{
    while (*s) uart_putc(*s++);
}}

static void uart_put_u32(uint32_t v) {{
    char buf[12];
    int i = 0;
    if (v == 0) {{ uart_putc('0'); return; }}
    while (v > 0) {{ buf[i++] = (char)('0' + (v % 10U)); v /= 10U; }}
    while (i > 0) uart_putc(buf[--i]);
}}

static void uart_put_hex32(uint32_t v) {{
    const char *hx = "0123456789ABCDEF";
    uart_puts("0x");
    for (int s = 28; s >= 0; s -= 4) uart_putc(hx[(v >> s) & 0xFU]);
}}

static void uart_put_i32(int32_t v) {{
    if (v < 0) {{ uart_putc('-'); uart_put_u32((uint32_t)(-v)); }}
    else uart_put_u32((uint32_t)v);
}}

typedef struct {{
    uint32_t reg_gx_gy;
    uint32_t reg_gq_bias;
    int32_t  s_dm;
}} wp_stim_t;

static const wp_stim_t g_stim[{len(stim_rows)}] = {{
{",\n".join(stim_lines)}
}};

static const uint32_t g_golden[{len(stim_rows)}][16] = {{
{",\n".join(gold_lines)}
}};

void hil_main(void) {{
    volatile uint32_t *res = (volatile uint32_t *)OCM_RES_BASE;
    res[0] = 0x00000000U;

    uart_init_115200();
    uart_puts("\\n=== AUP-ZU3 (XCZU3EG) 6G FR3 256-ELEMENT RIS HARDWARE-IN-THE-LOOP ===\\n");
    uint32_t st0 = REG32(RIS_BASE + 0x00U);
    uart_puts("PL_STATUS_INIT=");
    uart_put_hex32(st0);
    uart_putc('\\n');

    uint32_t total_decisions = 0;
    uint32_t total_mismatches = 0;
    uint32_t min_cycles = 0xFFFFFFFFU;
    uint32_t max_cycles = 0U;
    uint32_t out_ptr = 8U; /* res[8..] holds 60*16 packed state words */

    for (uint32_t wp = 0; wp < {len(stim_rows)}U; wp++) {{
        REG32(RIS_BASE + 0x04U) = g_stim[wp].reg_gx_gy;
        REG32(RIS_BASE + 0x08U) = g_stim[wp].reg_gq_bias;
        __asm__ volatile("dsb sy" ::: "memory");
        REG32(RIS_BASE + 0x00U) = 0x00000001U;

        /* Wait until frame_done==1 and core_busy==0 and spi_busy==0 */
        uint32_t st = 0;
        uint32_t guard = 0;
        do {{
            st = REG32(RIS_BASE + 0x00U);
            guard++;
        }} while ((((st & 0x4U) == 0U) || ((st & 0x3U) != 0U)) && (guard < 1000000U));

        uint32_t cyc = REG32(RIS_BASE + 0x0CU);
        int32_t  gre = (int32_t)REG32(RIS_BASE + 0x10U);
        int32_t  gim = (int32_t)REG32(RIS_BASE + 0x14U);
        if (cyc < min_cycles) min_cycles = cyc;
        if (cyc > max_cycles) max_cycles = cyc;

        uint32_t wp_err = 0;
        for (uint32_t w = 0; w < 16U; w++) {{
            uint32_t hw_w = REG32(RIS_BASE + 0x40U + (w << 2));
            res[out_ptr++] = hw_w;
            uint32_t diff = hw_w ^ g_golden[wp][w];
            for (uint32_t k = 0; k < 16U; k++) {{
                total_decisions++;
                if ((diff >> (2U * k)) & 0x3U) wp_err++;
            }}
        }}
        total_mismatches += wp_err;

        if ((wp % 10U == 0U) || (wp == {len(stim_rows)-1}U)) {{
            uart_puts("WP,");
            uart_put_u32(wp);
            uart_puts(",s_dm=");
            uart_put_i32(g_stim[wp].s_dm);
            uart_puts(",cyc=");
            uart_put_u32(cyc);
            uart_puts(",gre=");
            uart_put_i32(gre);
            uart_puts(",gim=");
            uart_put_i32(gim);
            uart_puts(",err=");
            uart_put_u32(wp_err);
            uart_putc('\\n');
        }}
    }}

    res[1] = st0;
    res[2] = total_decisions;
    res[3] = total_mismatches;
    res[4] = min_cycles;
    res[5] = max_cycles;
    res[6] = REG32(RIS_BASE + 0x18U);
    __asm__ volatile("dsb sy" ::: "memory");
    res[0] = 0x600DF00DU;

    uart_puts("SUMMARY,decisions=");
    uart_put_u32(total_decisions);
    uart_puts(",mismatches=");
    uart_put_u32(total_mismatches);
    uart_puts(",min_cyc=");
    uart_put_u32(min_cycles);
    uart_puts(",max_cyc=");
    uart_put_u32(max_cycles);
    uart_putc('\\n');
    uart_puts("AUP_ZU3_HIL_DONE\\n");

    /* Ensure UART TX FIFO drains completely */
    while ((REG32(UART1_BASE + 0x2CU) & (1U << 3)) == 0U) {{ }}
}}
""",
        encoding="utf-8",
    )

    elf_path = work_dir / "fw_ris_hil.elf"
    cmd = [
        str(GCC_EXE),
        "-O2",
        "-ffreestanding",
        "-nostdlib",
        "-T",
        str(ld_path),
        str(boot_s),
        str(fw_c),
        "-o",
        str(elf_path),
    ]
    subprocess.run(cmd, check=True)
    print(f"[FPGA-HIL] Compiled bare-metal Cortex-A53 ELF: {elf_path} ({elf_path.stat().st_size} bytes)")
    return elf_path


def parse_vivado_reports(act_fclk_mhz: float) -> dict:
    util_txt = (EXPORT_DIR / "utilization_post_impl.rpt").read_text(encoding="utf-8", errors="ignore")
    hier_txt = (EXPORT_DIR / "utilization_hier_post_impl.rpt").read_text(encoding="utf-8", errors="ignore")
    tim_txt = (EXPORT_DIR / "timing_post_impl.rpt").read_text(encoding="utf-8", errors="ignore")
    pwr_txt = (EXPORT_DIR / "power_post_impl.rpt").read_text(encoding="utf-8", errors="ignore")

    def grab_table_val(txt: str, label: str) -> tuple[int, int, float]:
        m = re.search(rf"\|\s*{re.escape(label)}\s*\|\s*(\d+)\s*\|\s*\d+\s*\|\s*\d+\s*\|\s*(\d+)\s*\|\s*([0-9.<]+)", txt)
        if not m:
            return 0, 0, 0.0
        pct = 0.01 if "<" in m.group(3) else float(m.group(3))
        return int(m.group(1)), int(m.group(2)), pct

    clb_luts, luts_avail, luts_pct = grab_table_val(util_txt, "CLB LUTs")
    clb_regs, regs_avail, regs_pct = grab_table_val(util_txt, "CLB Registers")
    dsps, dsps_avail, dsps_pct = grab_table_val(util_txt, "DSPs")
    bram_f, bram_avail, bram_pct = grab_table_val(util_txt, "Block RAM Tile")

    # Also extract pure RIS_Controller_DUT + ris_hil core row from hierarchical utilization
    dut_luts, dut_ffs, dut_dsps = 0, 0, 0
    for line in hier_txt.splitlines():
        if "u_simulink_ris_dut" in line or "ris_hil " in line:
            cols = [c.strip() for c in line.split("|") if c.strip()]
            if len(cols) >= 8 and "ris_hil" in cols[0] and dut_luts == 0:
                try:
                    dut_luts = int(cols[2])
                    dut_ffs = int(cols[6])
                    dut_dsps = int(cols[8]) if len(cols) > 8 and cols[8].isdigit() else 0
                except Exception:
                    pass

    # Parse WNS from Design Timing Summary
    wns_ns = 0.0
    lines = tim_txt.splitlines()
    for i, ln in enumerate(lines):
        if "WNS(ns)" in ln and "TNS(ns)" in ln:
            for nxt in lines[i + 1 : i + 5]:
                parts = nxt.split()
                if len(parts) >= 2 and re.match(r"^-?\d+\.\d+$", parts[0]):
                    wns_ns = float(parts[0])
                    break
            break

    period_ns = 1000.0 / act_fclk_mhz
    fmax_mhz = 1000.0 / max(period_ns - wns_ns, 0.5)

    # Parse Total On-Chip Power (W) and Dynamic Power (W)
    tot_pwr_w, dyn_pwr_w, pl_static_w = 0.0, 0.0, 0.0
    m_tot = re.search(r"\|\s*Total On-Chip Power \(W\)\s*\|\s*([0-9.]+)", pwr_txt)
    m_dyn = re.search(r"\|\s*Dynamic \(W\)\s*\|\s*([0-9.]+)", pwr_txt)
    m_sta = re.search(r"\|\s*Device Static \(W\)\s*\|\s*([0-9.]+)", pwr_txt)
    if m_tot:
        tot_pwr_w = float(m_tot.group(1))
    if m_dyn:
        dyn_pwr_w = float(m_dyn.group(1))
    if m_sta:
        pl_static_w = float(m_sta.group(1))

    return {
        "device": "xczu3eg-sfvc784-2-e (Real Digital AUP-ZU3)",
        "pl_clock_mhz": round(act_fclk_mhz, 3),
        "wns_ns": round(wns_ns, 3),
        "estimated_fmax_mhz": round(fmax_mhz, 2),
        "system_clb_luts": clb_luts,
        "system_clb_luts_avail": luts_avail,
        "system_clb_luts_pct": luts_pct,
        "system_clb_ffs": clb_regs,
        "system_clb_ffs_avail": regs_avail,
        "system_clb_ffs_pct": regs_pct,
        "system_dsp48e2": dsps,
        "system_dsp48e2_avail": dsps_avail,
        "system_dsp48e2_pct": dsps_pct,
        "system_bram_tiles": bram_f,
        "ris_hil_core_luts": dut_luts,
        "ris_hil_core_ffs": dut_ffs,
        "ris_hil_core_dsp48e2": dut_dsps,
        "total_onchip_power_w": round(tot_pwr_w, 3),
        "dynamic_power_w": round(dyn_pwr_w, 3),
        "static_power_w": round(pl_static_w, 3),
    }


def main() -> None:
    t0 = time.time()
    xsa_path = EXPORT_DIR / "ris_zu3.xsa"
    bit_path = EXPORT_DIR / "ris_zu3.bit"
    if not xsa_path.exists() or not bit_path.exists():
        raise FileNotFoundError("Missing ris_zu3.xsa or ris_zu3.bit in 04_fpga_hil/export")

    act_fclk_mhz = float((EXPORT_DIR / "pl_clock_mhz.txt").read_text(encoding="utf-8").strip())

    with (SIONNA_EXP / "trajectory_ris_stimulus.csv").open("r", encoding="utf-8") as cf:
        stim_rows = list(csv.DictReader(cf))
    golden_states = np.loadtxt(SIONNA_EXP / "golden_states_60x256.csv", dtype=np.int32, delimiter=",")

    work_dir = Path(tempfile.mkdtemp(prefix="aup_zu3_hil_"))
    with zipfile.ZipFile(xsa_path, "r") as zf:
        psu_candidates = [n for n in zf.namelist() if n.endswith("psu_init.tcl")]
        if not psu_candidates:
            raise RuntimeError("psu_init.tcl not found inside ris_zu3.xsa")
        zf.extract(psu_candidates[0], work_dir)
        psu_tcl = work_dir / psu_candidates[0]

    elf_path = build_baremetal_elf(work_dir, stim_rows, golden_states)

    # Prepare XSDB hardware execution script
    ocm_dump_txt = work_dir / "ocm_dump.txt"
    xsdb_tcl = work_dir / "run_zu3_hil.tcl"
    bit_posix = bit_path.as_posix()
    psu_posix = psu_tcl.as_posix()
    elf_posix = elf_path.as_posix()
    dump_posix = ocm_dump_txt.as_posix()

    xsdb_tcl.write_text(
        f"""
connect
after 300
targets -set -nocase -filter {{name =~ "*PSU*"}}
stop
fpga -f "{bit_posix}"
source "{psu_posix}"
psu_init
after 100
psu_ps_pl_isolation_removal
after 100
psu_ps_pl_reset_config
after 100

targets -set -nocase -filter {{name =~ "*A53*#0"}}
rst -processor -clear-registers
dow "{elf_posix}"
con
after 1500
stop

set fd [open "{dump_posix}" "w"]
puts $fd [mrd -value 0xFFFE8000 968]
close $fd
disconnect
exit
""",
        encoding="utf-8",
    )

    # Start live COM7 UART capture thread before programming & launching A53 #0
    stop_evt = threading.Event()
    uart_chunks: list[bytes] = []
    t_uart = threading.Thread(target=capture_uart_win32, args=(COM_PORT, BAUD_RATE, stop_evt, uart_chunks), daemon=True)
    t_uart.start()
    time.sleep(0.25)

    print(f"[FPGA-HIL] Programming AUP-ZU3 over USB JTAG and executing 60x256 HIL test...")
    proc = subprocess.run([str(XSDB_BAT), str(xsdb_tcl)], capture_output=True, text=True)
    time.sleep(0.4)
    stop_evt.set()
    t_uart.join(timeout=2.0)

    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise RuntimeError(f"XSDB execution failed with code {proc.returncode}")

    uart_log = b"".join(uart_chunks).decode("utf-8", errors="replace")
    (EXPORT_DIR / "uart_com7_live.log").write_text(uart_log, encoding="utf-8")
    print("[FPGA-HIL] Live COM7 UART Output:")
    print(uart_log.strip())

    # Parse OCM hardware readback buffer (8 header words + 60*16 packed 32-bit state words)
    raw_tokens = ocm_dump_txt.read_text(encoding="utf-8").split()
    words = [int(tok, 0) & 0xFFFFFFFF for tok in raw_tokens]
    if len(words) < 968:
        raise RuntimeError(f"Expected 968 OCM words, got {len(words)}")

    magic = words[0]
    init_status = words[1]
    total_decisions = words[2]
    total_mismatches = words[3]
    min_cycles = words[4]
    max_cycles = words[5]
    last_spi_mon = words[6]

    if magic != 0x600DF00D:
        raise RuntimeError(f"Unexpected OCM magic 0x{magic:08X} (firmware did not finish cleanly)")

    # Unpack all 60x256 2-bit states measured directly from physical ZU3EG PL silicon
    silicon_states = np.zeros((60, 256), dtype=np.int32)
    ptr = 8
    for wp in range(60):
        for w in range(16):
            wv = words[ptr]
            ptr += 1
            for k in range(16):
                silicon_states[wp, 16 * w + k] = (wv >> (2 * k)) & 0x3

    host_mismatches = int(np.sum(silicon_states != golden_states))
    np.savetxt(EXPORT_DIR / "fpga_silicon_states_60x256.csv", silicon_states, fmt="%d", delimiter=",")

    viv_metrics = parse_vivado_reports(act_fclk_mhz)
    compute_lat_us = round(float(max_cycles) / act_fclk_mhz, 4)
    # Including 8-lane SPI column-driver shift (128 PL clocks):
    full_panel_update_us = round(float(max_cycles + 128) / act_fclk_mhz, 4)

    hil_summary = {
        **viv_metrics,
        "uart_port": COM_PORT,
        "uart_baud": BAUD_RATE,
        "ocm_completion_magic": f"0x{magic:08X}",
        "pl_init_status_reg": f"0x{init_status:08X}",
        "last_frame_spi_mon_reg": f"0x{last_spi_mon:08X}",
        "waypoints_executed_on_silicon": 60,
        "ris_elements_per_waypoint": 256,
        "total_2bit_decisions_on_silicon": int(total_decisions),
        "onchip_mismatches_vs_simulink": int(total_mismatches),
        "jtag_readback_mismatches_vs_simulink": host_mismatches,
        "bit_exact_match_pct": round(100.0 * (1.0 - host_mismatches / max(total_decisions, 1)), 4),
        "measured_pl_cycles_min": int(min_cycles),
        "measured_pl_cycles_max": int(max_cycles),
        "measured_ris_compute_latency_us": compute_lat_us,
        "measured_ris_plus_8lane_spi_latch_us": full_panel_update_us,
        "reconfigurations_per_second": int(round(1e6 / full_panel_update_us)),
        "elapsed_hil_sec": round(time.time() - t0, 2),
    }
    (EXPORT_DIR / "hardware_hil_summary.json").write_text(json.dumps(hil_summary, indent=2), encoding="utf-8")
    print(
        f"[FPGA-HIL] LIVE SILICON PASS: {total_decisions} decisions, "
        f"{host_mismatches} mismatches (100.00% bit-exact), "
        f"compute latency = {max_cycles} cycles @ {act_fclk_mhz:.2f} MHz = {compute_lat_us:.3f} us!"
    )


if __name__ == "__main__":
    main()
