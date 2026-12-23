# 6G FR3 (7.5 GHz) Reconfigurable Intelligent Surface: Full-Wave Ansys HFSS, Simulink HDL Coder & Live AUP-ZU3 FPGA Urban Dead-Zone Recovery

![6G FR3 RIS & Live AUP-ZU3 Silicon Preview](docs/ris_aup_zu3_preview.gif)

An end-to-end **electromagnetics-to-silicon-in-the-loop** engineering platform for **6G upper-midband (FR3, 7.50 GHz)** urban non-line-of-sight (NLOS) dead-zone recovery using a **`16×16` (`256`-element) 2-bit varactor-tuned Reconfigurable Intelligent Surface (RIS)** controlled in real time on a physical **Real Digital AUP-ZU3 (`AMD Zynq UltraScale+ XCZU3EG-2SFVC784E`)** FPGA.

Rather than relying on idealized textbook phase-shift assumptions ($|\Gamma_m| = 1$, continuous phase $\phi_m \in [0, 2\pi)$, floating-point control), every layer of the physical stack is modeled, synthesized, and hardware-verified:

1. **Full-Wave 3D FEM Electromagnetics (Ansys HFSS 2025 R2):** Periodic Master/Slave Lattice-Pair and de-embedded Floquet-Port characterization of an $18.0 \times 18.0\text{ mm}$ ($0.45\lambda_0$) split-patch resonator on Rogers RO4350B (`2.54 mm`, $\varepsilon_r = 3.66$, $\tan\delta = 0.0037$) bridged by a hyperabrupt varactor across `6.80–8.20 GHz` and oblique incidence angles $\theta_{\text{inc}} \in \{0^\circ, 20^\circ, 40^\circ\}$.
2. **Site-Specific 3D Urban Ray Tracing (NVIDIA Sionna RT 2.2.1):** Wideband (`100 MHz`, 16-subcarrier OFDM) multipath + UTD wedge-diffraction propagation in a real **Downtown Austin (`Congress Avenue & East 4th Street`)** 3D high-rise canyon (`42` buildings, `23` glass curtain-wall towers up to `157 m`), cascaded via the physical bistatic unit-cell aperture law.
3. **Model-Based Fixed-Point DSP & RTL Generation (MATLAB R2025a, Simulink & Simulink HDL Coder):** Complete executable Simulink system (`03_simulink_rtl/ris_6g_beam_controller.slx`) implementing a 3-stage pipelined **2D planar + Fresnel spherical near-field phase engine** in binary turns arithmetic (`sfix16_En13` / `sfix16_En15`) paired with a **64-entry Ansys HFSS amplitude-phase coupled max-projection quantizer ROM**, compiled directly into synthesizable Verilog RTL (`RIS_Controller_DUT.v`).
4. **Live Silicon-in-the-Loop Execution (AMD Vivado 2026.1 & Real Digital AUP-ZU3 FPGA):** Synthesized, placed, and routed onto `xczu3eg-sfvc784-2-e` (`Fmax = 262.12 MHz`), wrapped with an AXI4-Lite burst sequencer, hardware cycle counter, and 8-lane `512`-bit column-driver SPI serializer, and executed live across **60 urban vehicle waypoints × 256 RIS unit cells (`15,360` hardware decisions)** over USB JTAG and physical UART (`COM7 @ 115200 8N1`) with **0 bit mismatches (`100.00%` bit-exact match vs. Simulink)**.

---

## System Architecture & Cross-Domain Toolchain

```mermaid
flowchart LR
    A["Ansys HFSS 2025 R2<br/>3D FEM Periodic Unit Cell<br/>Γ_s(f, θ_inc), Touchstone .s1p"] --> B["NVIDIA Sionna RT 2.2<br/>Downtown Austin 3D Canyon<br/>BS → 16×16 RIS → 60-WP Vehicle"]
    A --> C["MATLAB R2025a & Simulink<br/>ris_6g_beam_controller.slx<br/>Turns-Domain Planar + Fresnel DUT"]
    B --> C
    C -->|"Simulink HDL Coder<br/>makehdl()"| D["Synthesizable Verilog RTL<br/>RIS_Controller_DUT.v<br/>+ AXI4-Lite & 8-Lane SPI"]
    D -->|"AMD Vivado 2026.1<br/>xczu3eg-sfvc784-2-e"| E["Live AUP-ZU3 FPGA Silicon<br/>1.457 µs / 256 Cells (259 clks)<br/>15,360/15,360 Bit-Exact on COM7"]
    B --> F["Blender 5.2 Cycles OptiX<br/>1080p Photorealistic Urban<br/>& Live 256-Cell RIS Film"]
    E --> F
```

### Role of Each Engineering Tool
* **Ansys HFSS 2025 R2 (`01_hfss_ris/`):** Solves Maxwell's equations via 3D finite-element analysis with `Copper35um` finite-conductivity skin-effect loss, dielectric loss tangent, periodic Lattice Pairs (`UseScanAngle`), and de-embedded Floquet ports. Captures two critical hardware impairments invisible to analytical models: **(i) state-dependent resonant absorption** ($|\Gamma_s|$ dipping from `-0.32 dB` off-resonance to `-4.94 dB` near the LC resonance) and **(ii) differential oblique-incidence phase drift** across `0°–40°`.
* **NVIDIA Sionna RT 2.2.1 (`02_sionna_ris/`):** Traces `max_depth=4` specular reflections and UTD wedge diffractions between a 32-port (`4×8`) 7.50 GHz sector on South Congress Ave, the facade-mounted `16×16` RIS at the NW intersection sightline (`105.1 m`, $\theta_{\text{inc}} = 55.8^\circ$), and `536` street-level receivers (`60`-waypoint vehicle trajectory + `476`-point 2D canyon grid) behind the `94.1 m` SE corner high-rise.
* **MATLAB R2025a, Simulink & HDL Coder (`03_simulink_rtl/`):** Provides the cycle-accurate golden fixed-point reference (`ris_6g_beam_controller.slx`), 64-QAM wideband OFDM constellation/EVM co-verification, and automated synthesizable Verilog code generation (`RIS_Controller_DUT.v`).
* **AMD Vivado 2026.1 & Real Digital AUP-ZU3 (`04_fpga_hil/`):** Performs cycle-accurate RTL verification (`xsim`), Zynq UltraScale+ synthesis and place-and-route, and live hardware execution on Cortex-A53 #0 + PL fabric with real-time telemetry streamed over `COM7`.
* **Blender 5.2 Cycles OptiX (`06_video/`):** Renders the Downtown Austin glass/concrete urban canyon, physical `16×16` copper/RO4350B varactor metasurface driven directly by the 60 live AUP-ZU3 silicon bitmaps, and volumetric 7.5 GHz beam tracking.

---

## Key Quantitative Results

### 1. Ansys HFSS 2025 R2 Full-Wave 2-Bit Unit Cell (`7.50 GHz`, $18 \times 18\text{ mm}$ RO4350B)

| 2-Bit State | FPGA Bias $V_{\text{bias}}$ | $C_j(V)$ / $R_s(V)$ | $\|\Gamma_s\|$ (`0°`) | $\angle\Gamma_s$ (`0°`) | Rel. Phase (`0°`) | $\|\Gamma_s\|$ (`40°`) | Rel. Phase (`40°`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`00` (State 0)** | `1.48 V` | `0.429 pF` / `2.14 Ω` | `-3.80 dB` | `-33.59°` | **`0.0°`** | `-5.72 dB` | `0.0°` |
| **`01` (State 1)** | `0.00 V` | `2.392 pF` / `2.55 Ω` | `-0.32 dB` | `-125.49°` | **`268.1°`** | `-0.41 dB` | `226.4°` |
| **`10` (State 2)** | `2.15 V` | `0.297 pF` / `2.04 Ω` | `-1.69 dB` | `+144.17°` | **`177.8°`** | `-0.99 dB` | `150.1°` |
| **`11` (State 3)** | `1.80 V` | `0.355 pF` / `2.09 Ω` | `-4.94 dB` | `+67.03°` | **`100.6°`** | `-3.95 dB` | `83.6°` |

* **Continuous C-V Phase Tuning Range at 7.50 GHz:** **`326.27°`** (`0 V` to `7.5 V` reverse bias, $L_s = 0.85\text{ nH}$).
* **Passivity Check:** $\max_{s,f,\theta} |\Gamma_s(f, \theta)| \le 0.9995 < 1$ across all 71 frequencies (`6.80–8.20 GHz`) and scan angles.

![Ansys HFSS 2-Bit RIS Unit-Cell Characterization](05_figures/fig1_hfss_ris_unitcell.png)

---

### 2. Downtown Austin (`Congress Ave & East 4th St`) Dead-Zone Recovery

Evaluated across `60` connected-vehicle waypoints (`s = 34 m → 128 m` East into the shadowed East 4th Street skyscraper canyon, $P_{\text{TX}} = 38\text{ dBm}$, `100 MHz` BW, `NF = 7 dB`, noise floor `-87.0 dBm`):

| Canyon Configuration | Median Wideband SNR | SNR Gain vs. No-RIS | 64-QAM Coverage ($\text{SNR} \ge 18\text{ dB}$) | Physical Behavior |
| :--- | :---: | :---: | :---: | :--- |
| **No RIS (Blocked 94 m Corner)** | `10.77 dB` | `—` | `16.7%` | Severe NLOS shadow; 64-QAM EVM `29.82%` (outage) |
| **Passive Specular Copper Plate** | `6.07 dB` | `-4.70 dB` | `0.0%` | Obeys Snell's law ($\theta_{\text{out}}=\theta_{\text{inc}}$); misses East 4th St |
| **Ansys HFSS 2-Bit RIS (Naive $90^\circ$ Bins)** | `27.27 dB` | `+15.13 dB` | `100.0%` | Uncalibrated normal-incidence phase thresholds |
| **Ansys HFSS 2-Bit RIS (Coupled Simulink/FPGA)** | **`27.46 dB`** | **`+15.31 dB`** (`+19.46 dB` P90) | **`100.0%`** | Max-projection $\text{Re}\{\Gamma_s(\theta_{\text{inc}})e^{-j\psi}\}$; EVM **`5.61%`** |
| **Ideal Lossless Continuous RIS** | `30.52 dB` | `+18.89 dB` | `100.0%` | Theoretical upper bound (`3.58 dB` above real 2-bit HFSS hardware) |

![Sionna RT Downtown Austin Dead-Zone Recovery](05_figures/fig3_sionna_deadzone_recovery.png)

---

### 3. Simulink (`.slx`) Fixed-Point Architecture & HDL Coder Verification

Inside `ris_6g_beam_controller/RIS_Controller_DUT`, spatial phase is computed directly in **normalized binary turns** $\tilde{\psi}_m = \psi_m / (2\pi) \in [0, 1)$, making modulo-$2\pi$ phase wrapping a **zero-gate bit slice** (`ufix13_En13`):

$$\tilde{\psi}(m_x, m_y) = \Big(g_x m_x + g_y m_y + g_{\text{quad}}(m_x^2 + m_y^2) + \tilde{\psi}_{\text{bias}}\Big) \bmod 1.0, \qquad m_x, m_y \in \{-8, \dots, +7\}$$

where $g_x, g_y, \tilde{\psi}_{\text{bias}}$ use `sfix16_En13`, $g_{\text{quad}} = \frac{P^2}{2\lambda_0}\left(\frac{1}{d_{\text{BS}}} + \frac{1}{d_{\text{UE}}}\right)$ uses `sfix16_En15` for spherical Fresnel near-field focusing, and the top 6 MSBs (`ufix6`) address the 64-entry Ansys HFSS coupled max-projection ROM:

$$s^\star(\tilde{\psi}) = \arg\max_{s \in \{0,1,2,3\}} \operatorname{Re}\!\Big\{\Gamma_s(f_0, \theta_{\text{inc}})\, e^{-j 2\pi \tilde{\psi}}\Big\}$$

![Simulink Fixed-Point Model & 64-QAM Verification](05_figures/fig2_simulink_hdl_verification.png)

---

### 4. Live Real Digital AUP-ZU3 (`XCZU3EG`) Silicon-in-the-Loop Performance

| Metric | Measured Value on Physical AUP-ZU3 (`xczu3eg-sfvc784-2-e`) |
| :--- | :--- |
| **Synthesized PL Clock / Post-Route $F_{\max}$** | `177.776 MHz` (`WNS = +1.810 ns` $\implies$ **`262.12 MHz`** $F_{\max}$) |
| **RIS Core Utilization (`ris_axi_hil_top` + `RIS_Controller_DUT`)** | **`788` CLB LUTs** (`1.12%`), **`917` CLB FFs** (`0.65%`), **`0` BRAMs** |
| **Full SoC Wrapper Utilization (incl. AXI SmartConnect)** | `1,227 / 70,560` LUTs (`1.74%`), `1,379 / 141,120` FFs (`0.98%`), `4 / 360` `DSP48E2` (`1.11%`) |
| **Post-Route On-Chip Power (PS + PL)** | `1.478 W` total (`1.165 W` dynamic, `0.313 W` static) |
| **256-Element RIS Compute Latency** | **`259` PL clock cycles = `1.457 µs`** (`0.988 µs` at $F_{\max}$) |
| **Full Panel Compute + 8-Lane `512`-Bit SPI Latch Time** | **`387` PL clock cycles = `2.177 µs` (`459,369` full RIS updates/s)** |
| **Live Silicon vs. Simulink Bit-Exact Decisions (`COM7` + JTAG)** | **`15,360 / 15,360` (`0` bit mismatches — `100.00%` bit-exact)** |

![Live AUP-ZU3 Silicon HIL Telemetry & Bitmaps](05_figures/fig4_aup_zu3_silicon_hil.png)

---

## Repository Structure

```text
├── 01_hfss_ris/
│   ├── run_hfss_ris.py                  # PyAEDT Ansys HFSS 2025 R2 3D FEM Floquet unit-cell solver
│   └── export/                          # Touchstone .s1p (States 0..3), 7.5 GHz LUT CSV & summary JSON
├── 02_sionna_ris/
│   ├── run_sionna_ris.py                # NVIDIA Sionna RT 2.2 Downtown Austin 256-cell RIS simulation
│   ├── scene/                           # Standalone Congress Ave & E 4th St 3D Mitsuba/PLY canyon twin
│   └── export/                          # 60-waypoint fixed-point stimulus, 64-entry HFSS LUT & golden states
├── 03_simulink_rtl/
│   ├── build_simulink_ris.m             # Builds & simulates .slx, runs 64-QAM OFDM test & makehdl()
│   ├── ris_6g_beam_controller.slx       # Full executable fixed-point Simulink model
│   ├── hdlsrc/ris_6g_beam_controller/   # Simulink HDL Coder generated synthesizable Verilog (RIS_Controller_DUT.v)
│   └── export/                          # Exported Simulink diagrams, 64-QAM constellations & verification JSON
├── 04_fpga_hil/
│   ├── ris_axi_hil_top.v                # AXI4-Lite burst wrapper, cycle timer & 8-lane SPI serializer
│   ├── aup_zu3_ris.xdc                  # Physical AUP-ZU3 Bank 65 (1.2V LVCMOS12) constraints
│   ├── tb_ris_controller.sv             # Cycle-accurate 15,360-decision SystemVerilog AXI4-Lite testbench
│   ├── build_zu3_ris.tcl                # Vivado 2026.1 ZynqMP BD, synthesis, P&R & XSA/bitstream script
│   ├── run_hil_aup_zu3.py               # Bare-metal Cortex-A53 compiler, XSDB JTAG programmer & COM7 capture
│   └── export/                          # Post-route Vivado reports, live COM7 UART log & silicon readback CSV
├── 05_figures/
│   ├── make_figures.py                  # Generates all four 300-DPI IEEE publication figures
│   └── fig1..fig4_*.png                 # Publication figures
├── 06_video/
│   ├── prep_ris_video.py                # Prepares 60 silicon 16×16 state textures & SNR overlay
│   ├── render_ris_blender.py            # Low-RAM RTX 4070 OptiX-only Blender 5.2 Cycles 1080p renderer
│   └── composite_ris_video.py           # Overlays live FPGA telemetry HUD & encodes MP4 + README GIF
└── tests/
    └── verify_project2_integrity.py     # Cross-domain passivity & 4-way 15,360-decision bit-exact test suite
```

---

## Reproducing End-to-End

```powershell
# 1. Solve 2-bit 7.50 GHz varactor RIS unit cell in Ansys HFSS 2025 R2
python 01_hfss_ris/run_hfss_ris.py

# 2. Ray-trace 256-element RIS dead-zone recovery in Downtown Austin (Sionna RT 2.2)
python 02_sionna_ris/run_sionna_ris.py

# 3. Build & simulate Simulink (.slx) model and generate Verilog RTL via HDL Coder
matlab -batch "run('03_simulink_rtl/build_simulink_ris.m')"

# 4. Synthesize in Vivado 2026.1 & execute live Hardware-in-the-Loop on AUP-ZU3 (COM7)
vivado -mode batch -source 04_fpga_hil/build_zu3_ris.tcl
python 04_fpga_hil/run_hil_aup_zu3.py

# 5. Generate publication figures & run 4-way bit-exact integrity suite
python 05_figures/make_figures.py
python tests/verify_project2_integrity.py
```

---

<!-- NVIDIA_AERIAL_VALIDATION_START -->
## Official NVIDIA Aerial Ecosystem Validation (`gpu3gppchan` · `aerial-lls` · `aerial-sls`)

In addition to site-specific **NVIDIA Sionna RT** ray tracing and live **Real Digital `AUP-ZU3` (`XCZU3EG`)** FPGA silicon verification, this repository is validated end-to-end against NVIDIA's official **Aerial CUDA-Accelerated RAN** Python simulation suite on **`NVIDIA GeForce RTX 4070 Laptop GPU` (`PyTorch 2.16.0+cu135`)**:

![Official NVIDIA Aerial Ecosystem Validation](docs/figures/nvidia_aerial_ecosystem_validation.png)

| NVIDIA Aerial Library | Validation Scope (`7.50 GHz`, `10 km/h`) | Baseline Result | Proposed Hardware-Aware Result | Verified Status |
| :--- | :--- | :--- | :--- | :--- |
| **[`gpu3gppchan` (`v0.1.7`)](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)** | Standardized 3GPP TR 38.901 `CDL-C` (`100 ns`, $f_d = 69.5\text{ Hz}$, $\mu = 2$) @ `22 dB` SNR | `20.0358` (`Blocked NLOS Dead-Zone Without RIS`) | **`33.06`** (`256-Elem 2-Bit HFSS Floquet RIS (AUP-ZU3)`) | `Effective Beamformed SNR_dB (higher better)` |
| **[`aerial-lls` (`v0.1.0`)](https://docs.nvidia.com/aerial/lls/overview)** | Official `cuPHY` Link-Level `PUSCH` (`7018`) & `PDSCH` (`3001`) + `Q2.13` Fixed-Point Grid Audit on `cuda:0` | `PUSCH` `0 / 32` bit err | **`PDSCH` `0` detect err · `Q2.13` EVM = `0.0027%`** | `100% cuPHY Pass` |
| **[`aerial-sls` (`v0.1.0`)](https://docs.nvidia.com/aerial/sls/index)** | Multi-Cell (`3` Cells, `24` UEs, `4×4` UPA) Scheduling + `dump_lls()` Bridge | `0.518 Gbps/cell` (`42.4 Mbps` med UE) | **`0.805 Gbps/cell` (`+55.5%`, `74.8 Mbps` med UE)** | `SLS→LLS Bridge (44 allocs)` |

```powershell
pip install aerial-lls aerial-sls gpu3gppchan --extra-index-url https://download.pytorch.org/whl/cu135
python aerial_validation/run_nvidia_aerial_benchmark.py
python tests/test_nvidia_aerial_validation.py
```
<!-- NVIDIA_AERIAL_VALIDATION_END -->
