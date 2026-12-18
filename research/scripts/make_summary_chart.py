"""Generate an executive summary chart showing realistic busy PC VRChat avatar VRAM budgets
(using exact texture_budget.py mip_bytes math) under Conventional BC7+Packing vs. Hybrid NTC+BC7.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.vrc_budget import MIB, TextureSpec, total_vram_bytes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "master_avatar_budget_impact.png"


def main() -> None:
    # Realistic Busy PC VRChat Avatar Scenario:
    #   - Face + Eyes + Lashes + Micro-decals (2K BC7 RGBA): MUST STAY BC7 (Case C!)
    #   - Body Skin + Tattoos (2K BC7 Alb + 2K BC5 Nrm + 1K BC1 ORM): Keep BC7/BC5
    #   - Hair + Alpha Lace Accessory (2K BC7 RGBA): MUST STAY BC7 (Case C!)
    #   - Outfit #1: Heavy 4K PBR Jacket/Armor (11 ch: Alb + Nrm + ORM + Em) -> Case A!
    #   - Outfit #2: 8-Colorway Correlated Techwear Set at 2K (8 variants x 11 ch) -> Case B1!
    #   - Animated Glowing Iris Flipbook (1024 BC7, 16 frames) -> Keep BC7 (Case B2!)

    fixed_bc = [
        TextureSpec("Face_Eyes_2K", 2048, 2048, "BC7"),
        TextureSpec("Body_Alb_2K", 2048, 2048, "BC7"),
        TextureSpec("Body_Nrm_2K", 2048, 2048, "BC5"),
        TextureSpec("Body_ORM_1K", 1024, 1024, "BC1"),
        TextureSpec("Hair_Lace_2K", 2048, 2048, "BC7"),
        TextureSpec("Iris_Flipbook_1K", 1024, 1024, "BC7"),
    ]
    fixed_mib = total_vram_bytes(fixed_bc) / MIB  # ~23.33 MiB

    # Outfit #1 (4K 11-ch PBR)
    o1_bc_opt = total_vram_bytes([
        TextureSpec("O1_Alb", 4096, 4096, "BC7"),
        TextureSpec("O1_Nrm", 4096, 4096, "BC5"),
        TextureSpec("O1_ORM", 4096, 4096, "BC1"),
        TextureSpec("O1_Em", 2048, 2048, "BC1"),
    ]) / MIB  # 56.00 MiB
    o1_tsnc_low = total_vram_bytes([
        TextureSpec("L0", 4096, 4096, "BC1"),
        TextureSpec("L1", 2048, 2048, "BC1"),
        TextureSpec("L2", 1024, 1024, "BC1"),
        TextureSpec("L3", 512, 512, "BC1"),
    ], include_safety_fallback=True) / MIB  # 14.21 MiB
    o1_tsnc_high = total_vram_bytes([
        TextureSpec("L0", 4096, 4096, "BC1"),
        TextureSpec("L1", 4096, 4096, "BC1"),
        TextureSpec("L2", 2048, 2048, "BC1"),
        TextureSpec("L3", 2048, 2048, "BC1"),
    ], include_safety_fallback=True) / MIB  # 26.71 MiB

    # Outfit #2 (8-Variant Correlated 2K Wardrobe)
    o2_bc_opt = total_vram_bytes([
        TextureSpec("O2_Alb", 2048, 2048, "BC7", layers=8),
        TextureSpec("O2_ORM", 2048, 2048, "BC1", layers=8),
        TextureSpec("O2_Em", 1024, 1024, "BC1", layers=8),
        TextureSpec("O2_Nrm", 2048, 2048, "BC5", layers=1),
    ]) / MIB  # 74.67 MiB
    o2_bc_1k = total_vram_bytes([
        TextureSpec("O2_Alb", 1024, 1024, "BC7", layers=8),
        TextureSpec("O2_ORM", 1024, 1024, "BC1", layers=8),
        TextureSpec("O2_Em", 512, 512, "BC1", layers=8),
        TextureSpec("O2_Nrm", 1024, 1024, "BC5", layers=1),
    ]) / MIB  # 18.67 MiB
    o2_ntc_high = total_vram_bytes([
        TextureSpec("L0", 2048, 2048, "BC1"),
        TextureSpec("L1", 2048, 2048, "BC1"),
        TextureSpec("L2", 1024, 1024, "BC1"),
        TextureSpec("L3", 1024, 1024, "BC1"),
    ], include_safety_fallback=True) / MIB  # 6.71 MiB
    o2_ntc_low = total_vram_bytes([
        TextureSpec("L0", 2048, 2048, "BC1"),
        TextureSpec("L1", 1024, 1024, "BC1"),
        TextureSpec("L2", 512, 512, "BC1"),
        TextureSpec("L3", 256, 256, "BC1"),
    ], include_safety_fallback=True) / MIB  # 3.58 MiB

    # Downscaled BC-only comparison (Outfit #1 dropped to 2K BC = 14 MiB + Outfit #2 dropped to 1K BC = 18.67 MiB)
    o1_bc_2k = o1_bc_opt / 4.0  # 14.00 MiB

    scenarios = [
        "Conventional BC\n(Full 4K O1 + 2K O2×8)",
        "Downscaled BC\n(2K O1 + Blurry 1K O2×8)",
        "Hybrid NTC-High + BC7\n(4K TSNC O1 + 2K CondNTC O2×8)",
        "Hybrid NTC-Low + BC7\n(4K TSNC O1 + 2K CondNTC O2×8)",
    ]
    v_fixed = np.array([fixed_mib, fixed_mib, fixed_mib, fixed_mib])
    v_o1 = np.array([o1_bc_opt, o1_bc_2k, o1_tsnc_high, o1_tsnc_low])
    v_o2 = np.array([o2_bc_opt, o2_bc_1k, o2_ntc_high, o2_ntc_low])
    totals = v_fixed + v_o1 + v_o2

    fig, ax = plt.subplots(figsize=(11.2, 5.2), dpi=140)
    x = np.arange(len(scenarios))
    w = 0.52

    ax.bar(x, v_fixed, w, label="Kept BC7/BC5: Face, Body, Hair/Lace, Iris Flipbook", color="#4c78a8")
    ax.bar(x, v_o1, w, bottom=v_fixed, label="Outfit #1: 4K 11-ch PBR Material (Case A)", color="#f58518")
    ax.bar(x, v_o2, w, bottom=v_fixed + v_o1, label="Outfit #2: 2K 8-Colorway Wardrobe (Case B1)", color="#54a24b")

    ax.axhline(75.0, color="#e45756", ls="--", lw=2.0, label="VRChat PC Good Cap (75 MiB)")
    ax.axhline(40.0, color="#2ca02c", ls=":", lw=2.0, label="VRChat PC Excellent Cap (40 MiB)")

    for i, tot in enumerate(totals):
        rank = "PC Excellent" if tot <= 40.0 else ("PC Good" if tot <= 75.0 else "Poor / Very Poor")
        ax.text(i, tot + 3.0, f"{tot:.1f} MiB\n({rank})", ha="center", va="bottom", fontsize=9.2, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=8.8)
    ax.set_ylabel("Exact VRChat Client Texture Memory w/ Mips (MiB)", fontsize=9.8)
    ax.set_ylim(0, max(totals) * 1.18)
    ax.set_title("Busy PC VRChat Avatar Budget Scenario: Conventional BC7+Packing vs. Hybrid NTC+BC7", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.3, loc="upper right")

    plt.tight_layout()
    plt.savefig(OUT, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved summary chart -> {OUT}")
    for s, t in zip(scenarios, totals):
        print(f"  {s.replace(chr(10), ' ')}: {t:.2f} MiB")


if __name__ == "__main__":
    main()
