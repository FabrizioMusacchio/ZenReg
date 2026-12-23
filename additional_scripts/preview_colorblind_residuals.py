"""Replot signed-residual paper panels without rerunning registration.

Run with ``conda run -n zenreg2 python additional_scripts/preview_colorblind_residuals.py``.
Use ``--gray-zero`` for the blue-gray-yellow variant. Existing panels and
Affinity exports are left alone.

author: Fabrizio Musacchio
date:   Dec 2026
"""
# %% IMPORTS
from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "zenreg-matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "zenreg-xdg-cache"))

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import tifffile

from figure_colormaps import SIGNED_RESIDUAL_CMAP, SIGNED_RESIDUAL_WHITE_ZERO_CMAP
import plot_preprint_benchmarks as plots
from zenreg.synthetic import _apply_zyx_rigid_transform
# %% PATHS AND CONSTANTS
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "papers" / "preprint" / "benchmark_outputs"
FIGURES = ROOT / "papers" / "preprint" / "figures"
CM_TO_INCH = 1.0 / 2.54
# %% FUNCTIONS
def preview_name(name: str, suffix: str = "_cb") -> str:
    return f"{Path(name).stem}{suffix}.png"


def save_benchmark_panel(config: plots.PanelConfig, image: np.ndarray, *, vmax: float, colorbar: bool,
                         cmap=None, suffix: str = "_cb") -> None:
    preview = replace(config, output_name=preview_name(config.output_name, suffix), cmap=cmap or config.cmap)
    plots._plot_image(preview, image, diverging=True, vmax_abs=vmax, colorbar=colorbar)
    print(FIGURES / preview.output_subdir / preview.output_name)


def benchmark_previews(*, cmap=SIGNED_RESIDUAL_WHITE_ZERO_CMAP, suffix: str = "_cb") -> None:
    for data_name, panels in (
        ("representative_2d_phase.npz", plots.FIG2_PANELS),
        ("representative_2d_random_walk_phase.npz", plots.FIGS3_PANELS),
    ):
        with np.load(DATA / data_name) as data:
            raw, registered = data["raw"], data["registered"]
            t = min(25, raw.shape[0] - 1)
            raw_diff = np.max(raw[t, :, 0], axis=0) - np.max(raw[0, :, 0], axis=0)
            reg_diff = np.max(registered[t, :, 0], axis=0) - np.max(registered[0, :, 0], axis=0)
            vmax = max(float(np.nanmax(np.abs(raw_diff))), float(np.nanmax(np.abs(reg_diff))), 1e-6)
            save_benchmark_panel(panels["raw_diff"], raw_diff, vmax=vmax, colorbar=True, cmap=cmap, suffix=suffix)
            save_benchmark_panel(panels["reg_diff"], reg_diff, vmax=vmax, colorbar=True, cmap=cmap, suffix=suffix)

    for data_name, raw_key, reg_key in (
        ("rigid3d_dense_simpleitk.npz", "dense_raw_diff", "dense_reg_diff"),
        ("rigid3d_sparse_points.npz", "sparse_raw_diff", "sparse_reg_diff"),
    ):
        with np.load(DATA / data_name) as data:
            raw, registered = data["raw"], data["registered"]
            t = 1 if raw.shape[0] > 1 else 0
            reference = np.max(raw[0, :, 0], axis=0)
            raw_diff = reference - np.max(raw[t, :, 0], axis=0)
            reg_diff = reference - np.max(registered[t, :, 0], axis=0)
            vmax = max(float(np.nanmax(np.abs(raw_diff))), float(np.nanmax(np.abs(reg_diff))), 1e-6)
            save_benchmark_panel(plots.FIG4_PANELS[raw_key], raw_diff, vmax=vmax, colorbar=False, cmap=cmap, suffix=suffix)
            save_benchmark_panel(plots.FIG4_PANELS[reg_key], reg_diff, vmax=vmax, colorbar=True, cmap=cmap, suffix=suffix)


def read_projection(path: Path, *, time: int, channel: int, channels: int, planes: int) -> np.ndarray:
    projection = None
    with tifffile.TiffFile(path) as tif:
        first = (time * channels + channel) * planes
        for plane in range(planes):
            frame = np.asarray(tif.pages[first + plane].asarray(), dtype=np.float32)
            projection = frame if projection is None else np.maximum(projection, frame)
    assert projection is not None
    return projection


def save_real_panel(folder: str, name: str, title: str, image: np.ndarray, *, vmax: float,
                    colorbar: bool, cmap=SIGNED_RESIDUAL_WHITE_ZERO_CMAP, suffix: str = "_cb") -> None:
    fig, ax = plt.subplots(figsize=(5.2 * CM_TO_INCH, 5.0 * CM_TO_INCH))
    ax.set_title(title, pad=5)
    ax.axis("off")
    im = ax.imshow(image, cmap=cmap, vmin=-vmax, vmax=vmax)
    if colorbar:
        bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        bar.ax.tick_params(labelsize=8, length=2)
    output = FIGURES / folder / preview_name(name, suffix)
    fig.savefig(output, dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(output)


def calcium_previews(*, cmap=SIGNED_RESIDUAL_WHITE_ZERO_CMAP, suffix: str = "_cb") -> None:
    raw_path = ROOT / "example_data" / "CaImAn_example_Ca_file" / "Sue_2x_3000_40_-46.tif"
    reg_path = DATA / "real_calcium_2d_t" / "caiman_sue_2d_t_zenreg_registered.ome.tif"
    t = 250
    with tifffile.TiffFile(raw_path) as tif:
        raw_diff = np.asarray(tif.pages[t].asarray(), dtype=np.float32) - np.asarray(tif.pages[0].asarray(), dtype=np.float32)
    with tifffile.TiffFile(reg_path) as tif:
        reg_diff = np.asarray(tif.pages[t].asarray(), dtype=np.float32) - np.asarray(tif.pages[0].asarray(), dtype=np.float32)
    vmax = max(float(np.nanmax(np.abs(raw_diff))), float(np.nanmax(np.abs(reg_diff))), 1e-6)
    save_real_panel("figure7", "panel_d.png", rf"raw t$_{{{t}}}$-t$_0$", raw_diff, vmax=vmax, colorbar=True, cmap=cmap, suffix=suffix)
    save_real_panel("figure7", "panel_h.png", rf"registered t$_{{{t}}}$-t$_0$", reg_diff, vmax=vmax, colorbar=True, cmap=cmap, suffix=suffix)


def motila_previews(*, cmap=SIGNED_RESIDUAL_WHITE_ZERO_CMAP, suffix: str = "_cb") -> None:
    raw_path = ROOT / "example_data" / "MotilA_example_data" / "TLmerged_2" / "240321_21584_P17_3_merged_1_8.ome.tif"
    reg_path = DATA / "real_3DtCh" / "real_3DtCh_registered.ome.tif"
    for channel, raw_name, reg_name in ((0, "panel_d.png", "panel_e.png"), (1, "panel_i.png", "panel_j.png")):
        raw_ref = read_projection(raw_path, time=0, channel=channel, channels=2, planes=55)
        raw_moving = read_projection(raw_path, time=7, channel=channel, channels=2, planes=55)
        reg_ref = read_projection(reg_path, time=0, channel=channel, channels=2, planes=48)
        reg_moving = read_projection(reg_path, time=7, channel=channel, channels=2, planes=48)
        raw_diff = raw_ref - raw_moving
        reg_diff = reg_ref - reg_moving
        vmax = max(float(np.nanpercentile(np.abs(raw_diff), 99.5)), float(np.nanpercentile(np.abs(reg_diff), 99.5)), 1e-6)
        save_real_panel("figure9", raw_name, f"ch{channel} ref - raw", raw_diff, vmax=vmax, colorbar=False, cmap=cmap, suffix=suffix)
        save_real_panel("figure9", reg_name, f"ch{channel} registered ref - t", reg_diff, vmax=vmax, colorbar=True, cmap=cmap, suffix=suffix)


def three_photon_previews(*, cmap=SIGNED_RESIDUAL_WHITE_ZERO_CMAP, output_suffix: str = "_cb") -> None:
    raw_path = ROOT / "example_data" / "3P_paper_Fuhrmann_Nebeling_Musacchio" / "Supplementary_Video_4.tif"
    t = 4
    center = (47.5, 191.5, 191.5)
    with tifffile.TiffFile(raw_path) as tif:
        for channel in (0, 1):
            base = np.stack([
                np.asarray(tif.pages[2 * z + channel].asarray()[320:704, 320:704], dtype=np.float32)
                for z in range(84, 180)
            ])
            reference = np.max(base, axis=0)
            phase = 2.0 * np.pi * t / 9.0
            for mode, max_shift, rotation, reg_name, raw_name in (
                ("translation", (2.0, 5.0, 5.5), 0.0, "panel_e.png" if channel == 0 else "panel_s.png", "panel_d.png" if channel == 0 else "panel_r.png"),
                ("rigid", (1.5, 4.0, 4.5), 3.0 * np.sin(phase), "panel_j.png" if channel == 0 else "panel_x.png", "panel_i.png" if channel == 0 else "panel_w.png"),
            ):
                mz, my, mx = max_shift
                shift = (mz * np.sin(phase), my * np.sin(phase + 0.45), mx * (np.cos(phase + 0.2) - np.cos(0.2)))
                moving = _apply_zyx_rigid_transform(
                    base,
                    shift_zyx=shift,
                    rotation_z_deg=float(rotation),
                    rotation_y_deg=0.0,
                    rotation_x_deg=0.0,
                    center_zyx=center,
                )
                raw_diff = reference - np.max(moving, axis=0)
                reg_path = DATA / "real_3p_pseudot" / f"real_3p_pseudot_{'translation' if mode == 'translation' else 'translation_rotation'}_registered.ome.tif"
                reg_diff = reference - read_projection(reg_path, time=t, channel=channel, channels=2, planes=96)
                vmax = max(float(np.nanmax(np.abs(raw_diff))), float(np.nanmax(np.abs(reg_diff))), 1e-6)
                prefix = "translation" if mode == "translation" else "rigid"
                suffix = "" if channel == 0 else " ch1"
                save_real_panel("figure8", raw_name, f"{prefix}{suffix} ref - moving", raw_diff, vmax=vmax, colorbar=False, cmap=cmap, suffix=output_suffix)
                save_real_panel("figure8", reg_name, f"{prefix}{suffix} ref - registered", reg_diff, vmax=vmax, colorbar=True, cmap=cmap, suffix=output_suffix)


def gray_zero_previews() -> None:
    suffix = "_cb_grayzero"
    benchmark_previews(cmap=SIGNED_RESIDUAL_CMAP, suffix=suffix)
    calcium_previews(cmap=SIGNED_RESIDUAL_CMAP, suffix=suffix)
    motila_previews(cmap=SIGNED_RESIDUAL_CMAP, suffix=suffix)
    three_photon_previews(cmap=SIGNED_RESIDUAL_CMAP, output_suffix=suffix)
# %% MAIN EXECUTION FUNCTION
def main() -> None:
    if sys.argv[1:] == ["--gray-zero"]:
        gray_zero_previews()
        return
    benchmark_previews()
    calcium_previews()
    motila_previews()
    three_photon_previews()
# %% SCRIPT ENTRY POINT
if __name__ == "__main__":
    main()
# %% END