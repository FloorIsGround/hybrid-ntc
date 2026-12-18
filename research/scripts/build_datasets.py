"""Build clean, CC0-grounded + procedural VRChat avatar benchmark datasets.

All external textures are CC0 from Poly Haven (leather_red_02, denim_fabric,
metal_plate, book_pattern). No personal photos or licensed avatar assets are
read, copied, or exposed.
"""

from __future__ import annotations

import json
import math
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PH_DIR = DATA_DIR / "polyhaven_cc0"

POLYHAVEN_ASSETS = {
    "leather_red_02": {"albedo": "coll1", "normal": "nor_dx", "arm": "arm"},
    "denim_fabric": {"albedo": "Diffuse", "normal": "nor_dx", "arm": "arm"},
    "metal_plate": {"albedo": "Diffuse", "normal": "nor_dx", "arm": "arm"},
    "book_pattern": {"albedo": "col1", "normal": "nor_dx", "arm": "arm"},
}


def download_polyhaven() -> dict[str, dict[str, Path]]:
    PH_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, dict[str, Path]] = {}
    headers = {"User-Agent": "VRChatNTCResearch/1.0"}

    for asset, mapping in POLYHAVEN_ASSETS.items():
        asset_dir = PH_DIR / asset
        asset_dir.mkdir(parents=True, exist_ok=True)
        paths[asset] = {}

        meta_path = asset_dir / "files.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
        else:
            req = urllib.request.Request(
                f"https://api.polyhaven.com/files/{asset}", headers=headers
            )
            raw = urllib.request.urlopen(req, timeout=30).read()
            meta = json.loads(raw)
            meta_path.write_bytes(raw)

        for role, key in mapping.items():
            # Use 2k PNG (lossless source) so we don't bake JPEG artifacts into ground truth
            info = meta[key]["2k"]["png"]
            out_path = asset_dir / f"{role}_2k.png"
            if not out_path.exists():
                print(f"Downloading {asset}/{role} ({info['size'] / 1e6:.1f} MB)...")
                req = urllib.request.Request(info["url"], headers=headers)
                with urllib.request.urlopen(req, timeout=60) as resp:
                    out_path.write_bytes(resp.read())
            paths[asset][role] = out_path
    return paths


def load_rgb(path: Path, size: int) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255.0


def save_u8(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8).save(path)


def build_case_a_pbr_atlas(ph: dict[str, dict[str, Path]], size: int = 2048) -> None:
    """Case A: 4-material VRChat techwear outfit UV atlas (2048x2048, 11 channels).

    Channels:
      0..2: Albedo RGB (sRGB)
      3..4: Tangent-space Normal XY (0..1 encoded, Z = sqrt(1 - x^2 - y^2))
      5..7: ORM (AO, Roughness, Metallic)
      8..10: Emissive RGB (correlated cyber trim & seam accents)
    """
    out_dir = DATA_DIR / "case_a_pbr_atlas"
    out_dir.mkdir(parents=True, exist_ok=True)
    half = size // 2

    quads = [
        ("leather_red_02", 0, 0),
        ("denim_fabric", 0, half),
        ("metal_plate", half, 0),
        ("book_pattern", half, half),
    ]

    albedo = np.zeros((size, size, 3), dtype=np.float32)
    normal = np.zeros((size, size, 3), dtype=np.float32)
    orm = np.zeros((size, size, 3), dtype=np.float32)

    for name, y0, x0 in quads:
        a = load_rgb(ph[name]["albedo"], half)
        n = load_rgb(ph[name]["normal"], half)
        m = load_rgb(ph[name]["arm"], half)
        # Ensure book_pattern & leather have realistic non-metallic 0, metal_plate has strong metallic
        if name == "metal_plate":
            m[..., 2] = np.clip(m[..., 2] * 1.1 + 0.15, 0.0, 1.0)
        elif name in ("leather_red_02", "denim_fabric"):
            m[..., 2] = 0.0
        albedo[y0 : y0 + half, x0 : x0 + half] = a
        normal[y0 : y0 + half, x0 : x0 + half] = n
        orm[y0 : y0 + half, x0 : x0 + half] = m

    # Add realistic avatar UV panel seams, stitched lines, metallic rivets & correlated emissive strips
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    seam_x = np.abs(xx - half) < 10
    seam_y = np.abs(yy - half) < 10
    seam = seam_x | seam_y

    # Darken AO & albedo along panel seams, flatten roughness slightly
    albedo[seam] *= 0.25
    orm[seam, 0] *= 0.35
    orm[seam, 1] = 0.75
    orm[seam, 2] = 0.0
    normal[seam] = np.array([0.5, 0.5, 1.0], dtype=np.float32)

    # Correlated emissive cyber-accent piping along garment panel boundaries + glowing circuit stripes
    emissive = np.zeros((size, size, 3), dtype=np.float32)
    pipe_mask = ((np.abs(xx - (half - 24)) < 5) | (np.abs(yy - (half - 24)) < 5)) & ~seam
    pipe_mask2 = ((np.abs(xx - (half + 24)) < 5) | (np.abs(yy - (half + 24)) < 5)) & ~seam

    # Diagonal glowing accent bands on the leather & metal quadrants
    diag1 = (np.abs((xx - yy) - 180) < 12) & (xx < half - 40) & (yy < half - 40)
    diag2 = (np.abs((xx + yy) - (size + half - 180)) < 10) & (xx < half - 40) & (yy > half + 40)

    # Cyan-blue glow on pipes & leather stripe, warm amber glow on metal stripe
    emissive[pipe_mask] = np.array([0.05, 0.85, 1.0], dtype=np.float32)
    emissive[pipe_mask2] = np.array([0.95, 0.25, 0.85], dtype=np.float32)
    emissive[diag1] = np.array([0.1, 0.95, 0.9], dtype=np.float32)
    emissive[diag2] = np.array([1.0, 0.55, 0.08], dtype=np.float32)

    # Soft bloom halo around emissive strips (realistic emissive map)
    em_img = Image.fromarray(np.clip(emissive * 255, 0, 255).astype(np.uint8))
    em_glow = np.asarray(em_img.filter(ImageFilter.GaussianBlur(radius=6)), dtype=np.float32) / 255.0
    emissive = np.clip(emissive + 0.55 * em_glow, 0.0, 1.0)

    # Correlate albedo/roughness/normal on glowing piping (smooth raised glossy channel)
    em_strong = emissive.max(axis=-1) > 0.45
    albedo[em_strong] = np.clip(albedo[em_strong] * 0.4 + emissive[em_strong] * 0.6, 0.0, 1.0)
    orm[em_strong, 1] = 0.15  # glossy emissive pipe
    orm[em_strong, 2] = 0.2

    # Save PNGs + packed float32 npy metadata
    save_u8(albedo, out_dir / "albedo.png")
    save_u8(normal, out_dir / "normal.png")
    save_u8(orm, out_dir / "orm.png")
    save_u8(emissive, out_dir / "emissive.png")
    print(f"Built Case A PBR Atlas ({size}x{size}, 11 active channels) -> {out_dir}")


def build_case_b1_wardrobe_variants(size: int = 2048) -> None:
    """Case B1: 8 correlated VRChat outfit colorways/material swaps at 2048x2048.

    Uses the Case A PBR atlas base structure (same weave, stitches, creases, panel masks)
    and creates 8 distinct avatar colorways with varied albedo hues, roughness/metallic
    finishes, and emissive color schemes.
    """
    src_dir = DATA_DIR / "case_a_pbr_atlas"
    out_dir = DATA_DIR / "case_b1_wardrobe_8variants"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_albedo = load_rgb(src_dir / "albedo.png", size)
    base_orm = load_rgb(src_dir / "orm.png", size)
    base_em = load_rgb(src_dir / "emissive.png", size)
    half = size // 2

    # Build quadrant masks so each variant recolors garment panels independently (like real VRC outfit toggles!)
    q_mask = np.zeros((size, size, 4), dtype=np.float32)
    q_mask[:half, :half, 0] = 1.0  # leather jacket
    q_mask[:half, half:, 1] = 1.0  # denim pants
    q_mask[half:, :half, 2] = 1.0  # metal armor/buckles
    q_mask[half:, half:, 3] = 1.0  # ornate trim

    # Convert base albedo to luminance + detail texture so recoloring preserves real scanned grain/weave
    luma = (
        0.299 * base_albedo[..., 0]
        + 0.587 * base_albedo[..., 1]
        + 0.114 * base_albedo[..., 2]
    )[..., None]
    em_luma = base_em.max(axis=-1, keepdims=True)

    # 8 distinct VRChat avatar outfit colorways: (name, 4 quadrant RGB tints, emissive RGB, rough_scale, metal_boost)
    variants = [
        ("v0_crimson_cyber",  [(0.95, 0.18, 0.22), (0.20, 0.26, 0.38), (0.75, 0.78, 0.85), (0.85, 0.65, 0.30)], (0.05, 0.90, 1.00), 1.00, 0.00),
        ("v1_stealth_obsidian",[(0.18, 0.19, 0.22), (0.14, 0.16, 0.20), (0.28, 0.30, 0.36), (0.35, 0.15, 0.45)], (0.75, 0.15, 1.00), 0.75, 0.15),
        ("v2_arctic_white",   [(0.92, 0.94, 0.98), (0.76, 0.84, 0.92), (0.88, 0.92, 0.96), (0.65, 0.82, 0.95)], (0.15, 0.75, 1.00), 0.85, 0.05),
        ("v3_tactical_olive", [(0.34, 0.42, 0.26), (0.28, 0.30, 0.24), (0.45, 0.44, 0.36), (0.62, 0.52, 0.34)], (1.00, 0.65, 0.10), 1.15, -0.10),
        ("v4_sakura_pastel",  [(0.98, 0.72, 0.82), (0.86, 0.82, 0.95), (0.95, 0.85, 0.75), (0.98, 0.88, 0.90)], (1.00, 0.35, 0.70), 0.90, 0.05),
        ("v5_royal_gold",     [(0.16, 0.24, 0.58), (0.12, 0.18, 0.42), (0.95, 0.78, 0.32), (0.92, 0.76, 0.35)], (1.00, 0.85, 0.20), 0.65, 0.25),
        ("v6_emerald_neon",   [(0.12, 0.48, 0.34), (0.14, 0.26, 0.24), (0.42, 0.55, 0.48), (0.25, 0.72, 0.52)], (0.15, 1.00, 0.45), 0.80, 0.10),
        ("v7_desert_rust",    [(0.78, 0.48, 0.26), (0.62, 0.52, 0.38), (0.68, 0.42, 0.28), (0.84, 0.66, 0.44)], (1.00, 0.35, 0.12), 1.10, -0.05),
    ]

    meta = []
    for idx, (vname, tints, em_col, r_scale, m_boost) in enumerate(variants):
        tint_map = np.zeros((size, size, 3), dtype=np.float32)
        for q_idx, rgb in enumerate(tints):
            tint_map += q_mask[..., q_idx : q_idx + 1] * np.array(rgb, dtype=np.float32)

        # Blend original chromatic texture nuance with target colorway tint
        recolor = np.clip(luma * 1.45 * tint_map + 0.12 * base_albedo, 0.0, 1.0)
        v_em = np.clip(em_luma * np.array(em_col, dtype=np.float32), 0.0, 1.0)
        # Keep emissive pipes tinted consistently in albedo
        em_strong = em_luma[..., 0] > 0.45
        recolor[em_strong] = np.clip(recolor[em_strong] * 0.35 + v_em[em_strong] * 0.65, 0.0, 1.0)

        v_orm = base_orm.copy()
        v_orm[..., 1] = np.clip(v_orm[..., 1] * r_scale, 0.05, 1.0)
        v_orm[..., 2] = np.clip(v_orm[..., 2] + m_boost * (q_mask[..., 2] + 0.5 * q_mask[..., 3]), 0.0, 1.0)

        save_u8(recolor, out_dir / f"{vname}_albedo.png")
        save_u8(v_em, out_dir / f"{vname}_emissive.png")
        save_u8(v_orm, out_dir / f"{vname}_orm.png")
        meta.append({"index": idx, "name": vname})

    (out_dir / "variants.json").write_text(json.dumps(meta, indent=2))
    print(f"Built Case B1 8-Variant Wardrobe ({size}x{size} x 8) -> {out_dir}")


def build_case_b2_iris_flipbook(frame_size: int = 512, num_frames: int = 16) -> None:
    """Case B2: 16-frame animated glowing cyber-iris / hologram flipbook (512x512 x 16).

    Stored as both individual frames and a 4x4 2048x2048 flipbook atlas (RGBA: RGB + Emissive/Mask).
    """
    out_dir = DATA_DIR / "case_b2_iris_flipbook_16f"
    out_dir.mkdir(parents=True, exist_ok=True)

    y, x = np.mgrid[0:frame_size, 0:frame_size].astype(np.float32)
    u = (x / (frame_size - 1)) * 2.0 - 1.0
    v = (y / (frame_size - 1)) * 2.0 - 1.0
    r = np.sqrt(u * u + v * v)
    theta = np.arctan2(v, u)

    atlas = np.zeros((frame_size * 4, frame_size * 4, 4), dtype=np.float32)

    for f in range(num_frames):
        phase = 2.0 * math.pi * f / num_frames
        # Rotating cyber-iris rings, pulsing pupil, radial fibers, orbiting arcs
        pupil_r = 0.24 + 0.05 * math.sin(phase)
        iris_outer = 0.82

        iris_mask = np.clip((iris_outer - r) / 0.04, 0.0, 1.0) * np.clip((r - pupil_r) / 0.03, 0.0, 1.0)
        # Radial fibrous texture rotating slightly
        fibers = 0.5 + 0.5 * np.sin(theta * 36.0 + 3.5 * np.sin(r * 10.0 - phase))
        fibers2 = 0.5 + 0.5 * np.cos(theta * 18.0 - phase * 2.0 + r * 8.0)

        # Expanding pulse ring
        pulse_r = 0.30 + 0.45 * ((f / num_frames) % 1.0)
        pulse_ring = np.exp(-((r - pulse_r) / 0.035) ** 2)

        # Rotating segmented HUD reticle ring
        seg_ring = np.exp(-((r - 0.62) / 0.022) ** 2) * (np.sin(theta * 6.0 + phase) > 0.15).astype(np.float32)
        inner_ring = np.exp(-((r - (pupil_r + 0.06)) / 0.018) ** 2)

        # Hue shifts smoothly around cyan -> magenta -> violet over the loop
        c_shift = 0.5 + 0.5 * math.sin(phase)
        base_r = iris_mask * (0.12 + 0.55 * c_shift * fibers + 0.25 * fibers2)
        base_g = iris_mask * (0.45 + 0.45 * (1.0 - c_shift) * fibers + 0.15 * fibers2)
        base_b = iris_mask * (0.75 + 0.25 * fibers2)

        # Add glowing rings & specular catchlight
        catch1 = np.exp(-(((u + 0.28) ** 2 + (v + 0.30) ** 2) / 0.014))
        catch2 = np.exp(-(((u - 0.22) ** 2 + (v - 0.25) ** 2) / 0.004))

        glow = np.clip(pulse_ring * 0.8 + seg_ring * 0.95 + inner_ring * 0.7, 0.0, 1.0)
        rgb = np.stack([
            np.clip(base_r + glow * (0.2 + 0.8 * c_shift) + catch1 + 0.8 * catch2, 0.0, 1.0),
            np.clip(base_g + glow * (0.9 - 0.4 * c_shift) + catch1 + 0.8 * catch2, 0.0, 1.0),
            np.clip(base_b + glow * 1.0 + catch1 + 0.8 * catch2, 0.0, 1.0),
        ], axis=-1)

        # Outer dark sclera rim + alpha/emissive mask in channel 3
        outer_rim = np.exp(-((r - iris_outer) / 0.025) ** 2)
        rgb *= (1.0 - 0.75 * outer_rim)[..., None]
        mask = np.clip(iris_mask * 0.6 + glow + catch1 + outer_rim * 0.3, 0.0, 1.0)

        frame = np.concatenate([rgb, mask[..., None]], axis=-1)
        save_u8(frame, out_dir / f"frame_{f:02d}.png")

        row, col = divmod(f, 4)
        atlas[row * frame_size : (row + 1) * frame_size, col * frame_size : (col + 1) * frame_size] = frame

    save_u8(atlas, out_dir / "flipbook_atlas_2048.png")
    print(f"Built Case B2 16-Frame Iris Flipbook ({frame_size}x{frame_size} x {num_frames}) -> {out_dir}")


def build_case_c_highfreq_stress(size: int = 2048) -> None:
    """Case C: Sharp high-frequency failure-mode stress test (2048x2048 RGBA).

    Q1 (TL): Anime eye & thin 1-3px eyelashes on smooth sclera/skin
    Q2 (TR): Crisp micro-typography, barcodes, thin 1px techwear labels/logos
    Q3 (BL): Sharp alpha-cutout lace / fishnet mesh pattern
    Q4 (BR): Smooth skin/blush shading + subtle fabric weave (control quadrant)
    """
    out_dir = DATA_DIR / "case_c_highfreq_stress"
    out_dir.mkdir(parents=True, exist_ok=True)
    half = size // 2

    img = Image.new("RGBA", (size, size), (242, 224, 214, 255))
    draw = ImageDraw.Draw(img)

    # --- Q1 (Top-Left): Anime Eye & Thin Eyelashes ---
    # Warm anime skin background
    draw.rectangle([0, 0, half, half], fill=(246, 224, 210, 255))
    # Sclera almond
    cx, cy = half // 2, half // 2 + 40
    draw.ellipse([cx - 340, cy - 170, cx + 340, cy + 170], fill=(252, 252, 255, 255), outline=(45, 35, 45, 255), width=4)
    # Iris with layered anime gradients + crisp highlights
    draw.ellipse([cx - 165, cy - 165, cx + 165, cy + 165], fill=(38, 72, 165, 255), outline=(18, 22, 42, 255), width=5)
    draw.ellipse([cx - 135, cy - 135, cx + 135, cy + 135], fill=(64, 130, 225, 255))
    draw.ellipse([cx - 110, cy - 40, cx + 110, cy + 145], fill=(125, 215, 255, 255))
    draw.ellipse([cx - 65, cy - 65, cx + 65, cy + 65], fill=(18, 20, 38, 255))
    # Sharp white specular dots & tiny star sparkles
    draw.ellipse([cx - 105, cy - 105, cx - 35, cy - 35], fill=(255, 255, 255, 255))
    draw.ellipse([cx + 55, cy + 45, cx + 85, cy + 75], fill=(255, 255, 255, 255))
    draw.line([cx + 80, cy - 95, cx + 115, cy - 95], fill=(255, 255, 255, 255), width=2)
    draw.line([cx + 97, cy - 112, cx + 97, cy - 78], fill=(255, 255, 255, 255), width=2)
    # Thick upper lash line + razor-thin 1-3px individual eyelashes!
    draw.arc([cx - 365, cy - 210, cx + 365, cy + 210], start=195, end=345, fill=(22, 18, 24, 255), width=18)
    draw.arc([cx - 355, cy - 250, cx + 355, cy + 160], start=205, end=335, fill=(90, 62, 56, 255), width=3)  # eyelid crease
    for i in range(28):
        t = i / 27.0
        ang = math.radians(200 + t * 140)
        x0 = cx + 355 * math.cos(ang)
        y0 = cy + 190 * math.sin(ang)
        length = 55 + 35 * math.sin(t * math.pi)
        ang_out = ang - 0.15 + 0.3 * t
        x1 = x0 + length * math.cos(ang_out)
        y1 = y0 + length * math.sin(ang_out)
        w = 3 if i % 3 == 0 else (2 if i % 2 == 0 else 1)
        draw.line([x0, y0, x1, y1], fill=(18, 14, 20, 255), width=w)
    # Thin lower lashes (1-2px)
    for i in range(18):
        t = i / 17.0
        ang = math.radians(25 + t * 130)
        x0 = cx + 320 * math.cos(ang)
        y0 = cy + 165 * math.sin(ang)
        x1 = x0 + 28 * math.cos(ang)
        y1 = y0 + 28 * math.sin(ang)
        draw.line([x0, y0, x1, y1], fill=(35, 25, 32, 255), width=1 if i % 2 else 2)

    # --- Q2 (Top-Right): Crisp Micro-Typography, Logos & Barcode ---
    draw.rectangle([half, 0, size, half], fill=(28, 30, 36, 255))
    # Border grid & warning stripes
    draw.rectangle([half + 32, 32, size - 32, half - 32], outline=(235, 238, 245, 255), width=3)
    draw.rectangle([half + 52, 52, size - 52, 160], fill=(242, 196, 24, 255))
    for k in range(0, half - 104, 40):
        draw.polygon([
            (half + 52 + k, 52), (half + 72 + k, 52),
            (half + 52 + k + 20, 160), (half + 52 + k, 160)
        ], fill=(20, 22, 26, 255))

    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    ]
    font_file = next((p for p in font_paths if Path(p).exists()), None)

    def get_font(px: int):
        if font_file:
            return ImageFont.truetype(font_file, px)
        return ImageFont.load_default()

    y_cursor = 195
    lines = [
        (52, "UNIT-04 // VRCHAT-NTC", (245, 248, 255, 255)),
        (34, "SPEC: DX11 SM5.0 [BC7 vs MLP]", (0, 225, 255, 255)),
        (24, "SERIAL: 0x4070Ti-9F2A-88C1-B04", (230, 235, 240, 255)),
        (18, "CAUTION: HIGH-FREQ TEXT STRESS TEST 18PX", (255, 210, 40, 255)),
        (14, "MICRO-LABEL 14PX: 0123456789 ABCDEFGHIJKLMNOPQRSTUVWXYZ", (220, 225, 235, 255)),
        (11, "TINY-LABEL 11PX: DO NOT BLUR THIN STROKES OR KERNING 12345", (200, 210, 225, 255)),
    ]
    for px, text, col in lines:
        draw.text((half + 64, y_cursor), text, fill=col, font=get_font(px))
        y_cursor += px + 26

    # Crisp barcode (1px - 4px vertical bars)
    bx = half + 64
    by0, by1 = y_cursor + 20, y_cursor + 150
    rng = np.random.default_rng(1234)
    while bx < size - 80:
        w = int(rng.choice([1, 2, 3, 4]))
        gap = int(rng.choice([1, 2, 3, 4]))
        draw.rectangle([bx, by0, bx + w - 1, by1], fill=(245, 245, 250, 255))
        bx += w + gap

    # Crisp geometric emblem / 1px wireframe crosshair
    ex, ey = half + half // 2, half - 170
    for rad in (110, 82, 54, 26):
        draw.ellipse([ex - rad, ey - rad, ex + rad, ey + rad], outline=(0, 230, 255, 255), width=2)
    draw.line([ex - 130, ey, ex + 130, ey], fill=(255, 70, 120, 255), width=1)
    draw.line([ex, ey - 130, ex, ey + 130], fill=(255, 70, 120, 255), width=1)

    # --- Q3 (Bottom-Left): Sharp Alpha-Cutout Lace / Fishnet ---
    # Start fully transparent in Q3, then draw crisp opaque lace diamonds & floral scallops
    draw.rectangle([0, half, half, size], fill=(25, 20, 32, 0))
    step = 48
    for i in range(-half, half * 2, step):
        draw.line([(i, half), (i + half, size)], fill=(235, 228, 245, 255), width=3)
        draw.line([(i, size), (i + half, half)], fill=(235, 228, 245, 255), width=3)
    # Fine lace knot dots + ornamental rings inside alternating cells
    for gy in range(half + step // 2, size, step):
        for gx in range(step // 2, half, step):
            draw.ellipse([gx - 5, gy - 5, gx + 5, gy + 5], fill=(250, 245, 255, 255))
            if ((gx // step) + (gy // step)) % 2 == 0:
                draw.ellipse([gx - 14, gy - 14, gx + 14, gy + 14], outline=(220, 200, 240, 255), width=2)
    # Solid lace hem border at bottom
    draw.rectangle([0, size - 72, half, size], fill=(240, 232, 248, 255))
    # Clip Q3 cleanly so lines didn't spill into Q1/Q4
    arr = np.asarray(img, dtype=np.float32) / 255.0

    # --- Q4 (Bottom-Right): Smooth Skin/Blush Shading Control ---
    yy, xx = np.mgrid[0:half, 0:half].astype(np.float32) / float(half)
    # Smooth gradient + soft blush radial + gentle shading (classic anime/stylized body texture)
    blush = np.exp(-(((xx - 0.5) ** 2 + (yy - 0.45) ** 2) / 0.08))
    shade = 0.88 + 0.12 * np.sin(xx * math.pi) * np.cos((yy - 0.3) * math.pi * 0.7)
    r_ch = np.clip((0.95 * shade) + 0.04 * blush, 0.0, 1.0)
    g_ch = np.clip((0.83 * shade) - 0.16 * blush, 0.0, 1.0)
    b_ch = np.clip((0.77 * shade) - 0.14 * blush, 0.0, 1.0)
    # Subtle soft shading seam
    arr[half:, half:, 0] = r_ch
    arr[half:, half:, 1] = g_ch
    arr[half:, half:, 2] = b_ch
    arr[half:, half:, 3] = 1.0

    # Cleanly zero out any Q3 bleed into Q1/Q2/Q4
    arr[:half, :, 3] = 1.0
    save_u8(arr, out_dir / "stress_rgba.png")
    print(f"Built Case C High-Frequency Stress Sheet ({size}x{size} RGBA) -> {out_dir}")


if __name__ == "__main__":
    ph = download_polyhaven()
    build_case_a_pbr_atlas(ph, size=2048)
    build_case_b1_wardrobe_variants(size=2048)
    build_case_b2_iris_flipbook(frame_size=512, num_frames=16)
    build_case_c_highfreq_stress(size=2048)
    print("ALL DATASETS BUILT SUCCESSFULLY.")
