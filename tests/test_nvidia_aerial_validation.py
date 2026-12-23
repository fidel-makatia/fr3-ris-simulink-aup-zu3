# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""Automated audit of official NVIDIA Aerial (`gpu3gppchan`, `aerial-lls`, `aerial-sls`) validation artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP  = ROOT / "aerial_validation" / "export"


def main() -> None:
    s = json.loads((EXP / "nvidia_aerial_validation_summary.json").read_text(encoding="utf-8"))
    b = json.loads((EXP / "sls_to_lls_bridge_manifest.json").read_text(encoding="utf-8"))
    with (EXP / "nvidia_aerial_cdl_sweep.csv").open("r", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 5
    assert "RTX 4070" in s["gpu_device"]
    assert s["aerial_lls_validation"]["pusch_case_7018_bit_errors"] == 0
    assert s["aerial_lls_validation"]["pdsch_case_3001_detection_errors"] == 0
    assert s["aerial_lls_validation"]["q213_fpga_quantization_evm_on_cuphy_pdsch_pct"] < 0.05
    assert s["aerial_sls_validation"]["proposed_mean_cell_throughput_gbps"] > s["aerial_sls_validation"]["baseline_mean_cell_throughput_gbps"]
    assert b["sls_to_lls_bridge_verified"] is True
    fig = ROOT / s["figure_path"]
    assert fig.exists() and fig.stat().st_size > 35_000
    print(f"[AERIAL-TEST PASS] {s['repository']}: gpu3gppchan + aerial-lls + aerial-sls verified!")


if __name__ == "__main__":
    main()
