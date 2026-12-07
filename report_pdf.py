"""
Generator diagram struktur Matplotlib dan laporan teknik otomatis berformat PDF A4
lengkap dengan kop surat resmi J-STA v.1 menggunakan fpdf2.
"""

from __future__ import annotations

from datetime import datetime
import io
import math
import tempfile
from pathlib import Path
from typing import Literal

from fpdf import FPDF
from fpdf.enums import XPos, YPos
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch, Polygon
import numpy as np

from solver import AnalysisResult, ElementResult, LOAD_COMBINATIONS


DiagramKind = Literal["loads", "reactions", "nfd", "sfd", "bmd", "deformed"]

DIAGRAM_TITLES: dict[DiagramKind, str] = {
    "loads": "Skema Struktur & Beban Terfaktor",
    "reactions": "Diagram Reaksi Tumpuan",
    "nfd": "Normal Force Diagram (NFD — Gaya Aksial)",
    "sfd": "Shear Force Diagram (SFD — Gaya Geser)",
    "bmd": "Bending Moment Diagram (BMD — Sisi Tarik)",
    "deformed": "Bentuk Deformasi Struktur (25 Titik/Elemen)",
}


def _theme_palette(theme_mode: str) -> dict[str, str]:
    if theme_mode == "dark":
        return {
            "bg": "#0F172A",
            "ax_bg": "#111827",
            "frame": "#E2E8F0",
            "ghost": "#475569",
            "text": "#F1F5F9",
            "muted": "#94A3B8",
            "grid": "#1E293B",
            "pos": "#38BDF8",
            "neg": "#F87171",
            "load": "#FBBF24",
            "reac": "#34D399",
            "deform": "#60A5FA",
        }
    return {
        "bg": "#FFFFFF",
        "ax_bg": "#F8FAFC",
        "frame": "#0F172A",
        "ghost": "#94A3B8",
        "text": "#0F172A",
        "muted": "#475569",
        "grid": "#E2E8F0",
        "pos": "#0284C7",
        "neg": "#DC2626",
        "load": "#D97706",
        "reac": "#059669",
        "deform": "#1D4ED8",
    }


def _draw_support_symbol(ax: plt.Axes, x: float, y: float, support: str, span_ref: float, color: str) -> None:
    """Menggambar simbol tumpuan Sendi, Roll, atau Jepit di sekitar titik simpul."""
    sz = max(span_ref * 0.042, 0.16)
    sup = support.upper()
    if sup == "FREE":
        return
    if sup == "JEPIT":
        ax.plot([x - sz * 1.1, x + sz * 1.1], [y, y], color=color, linewidth=2.6, zorder=5)
        for dx in np.linspace(-sz * 0.9, sz * 0.9, 5):
            ax.plot([x + dx, x + dx - sz * 0.32], [y, y - sz * 0.42], color=color, linewidth=1.2, zorder=5)
    elif sup == "SENDI":
        tri = Polygon(
            [[x, y], [x - sz * 0.75, y - sz * 0.95], [x + sz * 0.75, y - sz * 0.95]],
            closed=True,
            facecolor="none",
            edgecolor=color,
            linewidth=1.8,
            zorder=5,
        )
        ax.add_patch(tri)
        ax.plot([x - sz * 1.0, x + sz * 1.0], [y - sz * 0.95, y - sz * 0.95], color=color, linewidth=1.6, zorder=5)
    elif sup == "ROLL":
        tri = Polygon(
            [[x, y], [x - sz * 0.7, y - sz * 0.75], [x + sz * 0.7, y - sz * 0.75]],
            closed=True,
            facecolor="none",
            edgecolor=color,
            linewidth=1.8,
            zorder=5,
        )
        ax.add_patch(tri)
        r = sz * 0.17
        for cx in (x - sz * 0.35, x + sz * 0.35):
            circ = plt.Circle((cx, y - sz * 0.75 - r), r, fill=False, edgecolor=color, linewidth=1.4, zorder=5)
            ax.add_patch(circ)
        ax.plot(
            [x - sz * 1.0, x + sz * 1.0],
            [y - sz * 0.75 - 2.1 * r, y - sz * 0.75 - 2.1 * r],
            color=color,
            linewidth=1.6,
            zorder=5,
        )


def _setup_axes(result: AnalysisResult, palette: dict[str, str], title: str, figsize: tuple[float, float]) -> tuple[plt.Figure, plt.Axes, float]:
    """Menyiapkan kanvas Matplotlib dengan rasio aspek 1:1 dan margin proporsional."""
    xs = [n.x for n in result.nodes.values()]
    ys = [n.y for n in result.nodes.values()]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    span_x = max(x_max - x_min, 1.0)
    span_y = max(y_max - y_min, 1.0)
    span_ref = max(span_x, span_y)

    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    fig.patch.set_facecolor(palette["bg"])
    ax.set_facecolor(palette["ax_bg"])

    pad = span_ref * 0.28
    ax.set_xlim(x_min - pad, x_max + pad)
    ax.set_ylim(y_min - pad * 0.95, y_max + pad * 1.08)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", linewidth=0.6, color=palette["grid"], alpha=0.8)
    ax.tick_params(colors=palette["muted"], labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(palette["grid"])

    ax.set_title(title, fontsize=10.5, fontweight="bold", color=palette["text"], pad=9)
    ax.set_xlabel("X (m)", fontsize=8, color=palette["muted"])
    ax.set_ylabel("Y (m)", fontsize=8, color=palette["muted"])
    return fig, ax, span_ref


def _draw_base_structure(
    ax: plt.Axes,
    result: AnalysisResult,
    span_ref: float,
    palette: dict[str, str],
    dashed: bool = False,
    show_labels: bool = True,
) -> None:
    """Menggambar batang, titik simpul, dan simbol tumpuan dasar."""
    line_style = "--" if dashed else "-"
    line_color = palette["ghost"] if dashed else palette["frame"]
    lw = 1.4 if dashed else 2.4

    for er in result.element_results:
        ax.plot([er.x_i, er.x_j], [er.y_i, er.y_j], linestyle=line_style, color=line_color, linewidth=lw, zorder=3)
        if show_labels and not dashed:
            mx = 0.5 * (er.x_i + er.x_j)
            my = 0.5 * (er.y_i + er.y_j)
            nx, ny = -er.sin_a, er.cos_a
            off = span_ref * 0.04
            ax.text(
                mx + nx * off,
                my + ny * off,
                er.elem_id,
                fontsize=7.5,
                fontweight="bold",
                color=palette["muted"],
                ha="center",
                va="center",
                zorder=6,
            )

    for node in result.nodes.values():
        ax.plot(node.x, node.y, marker="o", markersize=4.5, color=palette["frame"], zorder=5)
        if show_labels:
            ax.text(
                node.x - span_ref * 0.035,
                node.y + span_ref * 0.035,
                node.node_id,
                fontsize=7.5,
                color=palette["muted"],
                ha="right",
                va="bottom",
                zorder=6,
            )
        _draw_support_symbol(ax, node.x, node.y, node.support, span_ref, palette["frame"])


def _plot_loads(ax: plt.Axes, result: AnalysisResult, span_ref: float, palette: dict[str, str]) -> None:
    """Menggambar skema beban merata, terpusat, dan beban nodal terfaktor."""
    _draw_base_structure(ax, result, span_ref, palette, dashed=False, show_labels=True)
    factors = LOAD_COMBINATIONS[result.load_combination]
    elem_map = {er.elem_id: er for er in result.element_results}

    # Agregasikan UDL per elemen untuk tampilan ringkas dan rapi
    udl_totals: dict[str, float] = {}
    point_items: list[tuple[str, float, float, str]] = []
    nodal_items: list[tuple[str, str, float]] = []

    for ld in result.loads:
        f = factors.get(ld.load_case, 0.0)
        val = ld.value * f
        if abs(val) < 1e-9:
            continue
        if ld.load_type.startswith("NODAL") or ld.target_id in result.nodes:
            nodal_items.append((ld.target_id, ld.load_type + ":" + ld.direction, val))
        elif ld.load_type in {"UDL", "DISTRIBUTED", "MERATA"}:
            udl_totals[ld.target_id] = udl_totals.get(ld.target_id, 0.0) + val
        elif ld.load_type in {"POINT", "TERPUSAT", "CONCENTRATED"}:
            er = elem_map[ld.target_id]
            pos = er.length_m / 2.0 if ld.position is None else float(ld.position)
            point_items.append((ld.target_id, pos, val, ld.direction))

    h_udl = span_ref * 0.11
    for eid, q_tot in udl_totals.items():
        er = elem_map[eid]
        if abs(er.cos_a) < 0.15:
            # Kolom vertikal: tampilkan label beban sendiri secara ringkas
            mx = 0.5 * (er.x_i + er.x_j)
            my = 0.5 * (er.y_i + er.y_j)
            ax.text(
                mx + span_ref * 0.06,
                my,
                f"q={q_tot:.1f} kN/m",
                fontsize=7.2,
                color=palette["load"],
                ha="left",
                va="center",
                zorder=7,
            )
            continue
        pts = np.linspace(0.0, er.length_m, 7)
        xs_top = [er.x_i + er.cos_a * s for s in pts]
        ys_top = [er.y_i + er.sin_a * s + h_udl for s in pts]
        xs_bot = [er.x_i + er.cos_a * s for s in pts]
        ys_bot = [er.y_i + er.sin_a * s for s in pts]
        ax.plot(xs_top, ys_top, color=palette["load"], linewidth=1.6, zorder=6)
        poly = Polygon(
            list(zip(xs_bot, ys_bot)) + list(zip(reversed(xs_top), reversed(ys_top))),
            closed=True,
            facecolor=palette["load"],
            alpha=0.14,
            edgecolor="none",
            zorder=4,
        )
        ax.add_patch(poly)
        for xb, yb, xt, yt in zip(xs_bot, ys_bot, xs_top, ys_top):
            ax.annotate(
                "",
                xy=(xb, yb),
                xytext=(xt, yt),
                arrowprops=dict(arrowstyle="-|>", color=palette["load"], lw=1.1, mutation_scale=9),
                zorder=6,
            )
        ax.text(
            0.5 * (er.x_i + er.x_j),
            0.5 * (er.y_i + er.y_j) + h_udl + span_ref * 0.03,
            f"q = {q_tot:.2f} kN/m",
            fontsize=8,
            fontweight="bold",
            color=palette["load"],
            ha="center",
            va="bottom",
            zorder=7,
        )

    arr_len = span_ref * 0.17
    for eid, pos, p_val, _ in point_items:
        er = elem_map[eid]
        xp = er.x_i + er.cos_a * pos
        yp = er.y_i + er.sin_a * pos
        ax.annotate(
            "",
            xy=(xp, yp),
            xytext=(xp, yp + arr_len),
            arrowprops=dict(arrowstyle="-|>", color=palette["neg"], lw=2.2, mutation_scale=13),
            zorder=8,
        )
        ax.text(
            xp,
            yp + arr_len + span_ref * 0.025,
            f"P = {p_val:.2f} kN",
            fontsize=8.2,
            fontweight="bold",
            color=palette["neg"],
            ha="center",
            va="bottom",
            zorder=8,
        )

    for nid, kind, val in nodal_items:
        node = result.nodes[nid]
        if "FX" in kind or "GLOBAL_X" in kind:
            dx = math.copysign(arr_len, val)
            ax.annotate(
                "",
                xy=(node.x, node.y),
                xytext=(node.x - dx, node.y),
                arrowprops=dict(arrowstyle="-|>", color=palette["neg"], lw=2.0, mutation_scale=12),
                zorder=8,
            )
            ax.text(node.x - dx, node.y + span_ref * 0.03, f"Fx={val:.1f} kN", fontsize=7.8, color=palette["neg"], zorder=8)
        elif "FY" in kind or "GLOBAL_Y" in kind:
            dy = -arr_len if "DOWN" in kind or "GLOBAL_Y" in kind else arr_len
            ax.annotate(
                "",
                xy=(node.x, node.y),
                xytext=(node.x, node.y - dy),
                arrowprops=dict(arrowstyle="-|>", color=palette["neg"], lw=2.0, mutation_scale=12),
                zorder=8,
            )
            ax.text(node.x, node.y - dy + span_ref * 0.02, f"Fy={val:.1f} kN", fontsize=7.8, color=palette["neg"], zorder=8)


def _plot_reactions(ax: plt.Axes, result: AnalysisResult, span_ref: float, palette: dict[str, str]) -> None:
    """Menggambar vektor reaksi tumpuan Rx, Ry, dan momen Mz."""
    _draw_base_structure(ax, result, span_ref, palette, dashed=False, show_labels=True)
    arr_len = span_ref * 0.17

    for _, row in result.reactions_df.iterrows():
        nid = str(row["Node"])
        node = result.nodes[nid]
        rx = float(row["Rx (kN)"])
        ry = float(row["Ry (kN)"])
        mz = float(row["Mz (kN.m)"])

        if abs(ry) > 1e-4:
            sign_y = 1.0 if ry >= 0 else -1.0
            ax.annotate(
                "",
                xy=(node.x, node.y - sign_y * span_ref * 0.02),
                xytext=(node.x, node.y - sign_y * (arr_len + span_ref * 0.02)),
                arrowprops=dict(arrowstyle="-|>", color=palette["reac"], lw=2.0, mutation_scale=12),
                zorder=7,
            )
            ax.text(
                node.x + span_ref * 0.04,
                node.y - sign_y * arr_len * 0.9,
                f"Ry={ry:.2f} kN",
                fontsize=7.6,
                fontweight="bold",
                color=palette["reac"],
                ha="left",
                va="center",
                zorder=8,
            )

        if abs(rx) > 1e-4:
            sign_x = 1.0 if rx >= 0 else -1.0
            ax.annotate(
                "",
                xy=(node.x - sign_x * span_ref * 0.02, node.y),
                xytext=(node.x - sign_x * (arr_len * 0.9 + span_ref * 0.02), node.y),
                arrowprops=dict(arrowstyle="-|>", color=palette["pos"], lw=1.8, mutation_scale=11),
                zorder=7,
            )
            ax.text(
                node.x - sign_x * arr_len * 0.65,
                node.y + span_ref * 0.045,
                f"Rx={rx:.2f} kN",
                fontsize=7.4,
                color=palette["pos"],
                ha="center",
                va="bottom",
                zorder=8,
            )

        if abs(mz) > 1e-4:
            rad = span_ref * 0.08
            arc = Arc((node.x, node.y), rad * 2, rad * 2, angle=0, theta1=20, theta2=250, color=palette["load"], lw=1.8, zorder=7)
            ax.add_patch(arc)
            ax.text(
                node.x - span_ref * 0.05,
                node.y - span_ref * 0.14,
                f"Mz={mz:.2f} kN.m",
                fontsize=7.3,
                color=palette["load"],
                ha="center",
                va="top",
                zorder=8,
            )


def _plot_internal_diagram(
    ax: plt.Axes,
    result: AnalysisResult,
    span_ref: float,
    palette: dict[str, str],
    diagram_type: Literal["nfd", "sfd", "bmd"],
) -> None:
    """Menggambar poligon NFD, SFD, atau BMD tegak lurus sumbu masing-masing elemen."""
    _draw_base_structure(ax, result, span_ref, palette, dashed=False, show_labels=False)

    col_name = {"nfd": "N (kN)", "sfd": "V (kN)", "bmd": "M (kN.m)"}[diagram_type]
    unit = "kN.m" if diagram_type == "bmd" else "kN"

    all_vals = [float(er.stations_df[col_name].abs().max()) for er in result.element_results]
    max_abs = max(max(all_vals), 1e-6)
    scale = (span_ref * 0.18) / max_abs

    for er in result.element_results:
        nx, ny = -er.sin_a, er.cos_a
        s_vals = er.stations_df["s (m)"].to_numpy()
        f_vals = er.stations_df[col_name].to_numpy()

        # Untuk BMD, plot positif (sagging) ke sisi tarik (-normal) agar sesuai konvensi teknik sipil
        sign_dir = -1.0 if diagram_type == "bmd" else 1.0

        # Bangun segmen poligon berwarna positif/negatif
        x_base = er.x_i + er.cos_a * s_vals
        y_base = er.y_i + er.sin_a * s_vals
        x_off = x_base + sign_dir * f_vals * scale * nx
        y_off = y_base + sign_dir * f_vals * scale * ny

        for idx in range(len(s_vals) - 1):
            v0, v1 = f_vals[idx], f_vals[idx + 1]
            xb0, yb0 = x_base[idx], y_base[idx]
            xb1, yb1 = x_base[idx + 1], y_base[idx + 1]
            xo0, yo0 = x_off[idx], y_off[idx]
            xo1, yo1 = x_off[idx + 1], y_off[idx + 1]

            if (v0 >= 0 and v1 >= 0) or (v0 <= 0 and v1 <= 0):
                color = palette["pos"] if (v0 + v1) >= 0 else palette["neg"]
                poly = Polygon([[xb0, yb0], [xo0, yo0], [xo1, yo1], [xb1, yb1]], closed=True, facecolor=color, alpha=0.28, edgecolor="none", zorder=4)
                ax.add_patch(poly)
            else:
                # Interpolasi titik nol
                t = abs(v0) / (abs(v0) + abs(v1))
                xm = xb0 + t * (xb1 - xb0)
                ym = yb0 + t * (yb1 - yb0)
                c0 = palette["pos"] if v0 >= 0 else palette["neg"]
                c1 = palette["pos"] if v1 >= 0 else palette["neg"]
                ax.add_patch(Polygon([[xb0, yb0], [xo0, yo0], [xm, ym]], closed=True, facecolor=c0, alpha=0.28, edgecolor="none", zorder=4))
                ax.add_patch(Polygon([[xm, ym], [xo1, yo1], [xb1, yb1]], closed=True, facecolor=c1, alpha=0.28, edgecolor="none", zorder=4))

        ax.plot([x_base[0], *x_off, x_base[-1]], [y_base[0], *y_off, y_base[-1]], color=palette["pos"], linewidth=1.35, zorder=5)

        # Anotasi ujung dan nilai puncak ekstrem
        idx_max = int(np.argmax(np.abs(f_vals)))
        annotate_indices = sorted({0, idx_max, len(f_vals) - 1})
        for i_pt in annotate_indices:
            val = f_vals[i_pt]
            if abs(val) < max_abs * 0.03:
                continue
            tx = x_off[i_pt] + sign_dir * math.copysign(span_ref * 0.025, val) * nx
            ty = y_off[i_pt] + sign_dir * math.copysign(span_ref * 0.025, val) * ny
            ax.text(
                tx,
                ty,
                f"{val:.2f}",
                fontsize=7.0,
                fontweight="bold" if i_pt == idx_max else "normal",
                color=palette["pos"] if val >= 0 else palette["neg"],
                ha="center",
                va="center",
                zorder=8,
            )

    ax.text(
        0.02,
        0.97,
        f"Maks |{col_name.split()[0]}| = {max_abs:.2f} {unit}",
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        color=palette["text"],
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=palette["bg"], edgecolor=palette["grid"], alpha=0.88),
        zorder=9,
    )


def _plot_deformed(ax: plt.Axes, result: AnalysisResult, span_ref: float, palette: dict[str, str]) -> None:
    """Menggambar bentuk deformasi 25 titik per elemen terhadap struktur awal."""
    _draw_base_structure(ax, result, span_ref, palette, dashed=True, show_labels=False)

    max_disp_mm = 0.0
    max_pt_coords: tuple[float, float, float, float] | None = None
    for er in result.element_results:
        disp_mag = np.hypot(er.stations_df["ux_glob (mm)"].to_numpy(), er.stations_df["uy_glob (mm)"].to_numpy())
        idx = int(np.argmax(disp_mag))
        if float(disp_mag[idx]) > max_disp_mm:
            max_disp_mm = float(disp_mag[idx])
            max_pt_coords = (
                float(er.stations_df["X (m)"].iloc[idx]),
                float(er.stations_df["Y (m)"].iloc[idx]),
                float(er.stations_df["ux_glob (mm)"].iloc[idx]),
                float(er.stations_df["uy_glob (mm)"].iloc[idx]),
            )

    max_disp_m = max(max_disp_mm / 1000.0, 1e-9)
    amp = (span_ref * 0.13) / max_disp_m

    for er in result.element_results:
        xd = er.stations_df["X (m)"].to_numpy() + (er.stations_df["ux_glob (mm)"].to_numpy() / 1000.0) * amp
        yd = er.stations_df["Y (m)"].to_numpy() + (er.stations_df["uy_glob (mm)"].to_numpy() / 1000.0) * amp
        ax.plot(xd, yd, color=palette["deform"], linewidth=2.5, zorder=6)
        ax.scatter(xd[::4], yd[::4], s=10, color=palette["deform"], zorder=7)

    if max_disp_mm > 0 and max_pt_coords is not None:
        x0, y0, ux_mm, uy_mm = max_pt_coords
        xp = x0 + (ux_mm / 1000.0) * amp
        yp = y0 + (uy_mm / 1000.0) * amp
        ax.plot(xp, yp, marker="o", markersize=6.5, color=palette["neg"], zorder=8)
        ax.text(
            xp,
            yp - span_ref * 0.045,
            f"Delta maks = {max_disp_mm:.3f} mm",
            fontsize=8,
            fontweight="bold",
            color=palette["neg"],
            ha="center",
            va="top",
            zorder=9,
        )

    ax.text(
        0.02,
        0.97,
        f"Skala visual = {amp:.0f}x",
        transform=ax.transAxes,
        fontsize=7.8,
        color=palette["muted"],
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=palette["bg"], edgecolor=palette["grid"], alpha=0.88),
        zorder=9,
    )


def build_diagram_figure(
    result: AnalysisResult,
    kind: DiagramKind,
    theme_mode: str = "light",
    figsize: tuple[float, float] = (5.6, 4.1),
) -> plt.Figure:
    """Membuat satu Figure Matplotlib untuk jenis diagram yang dipilih."""
    palette = _theme_palette(theme_mode)
    fig, ax, span_ref = _setup_axes(result, palette, DIAGRAM_TITLES[kind], figsize=figsize)

    if kind == "loads":
        _plot_loads(ax, result, span_ref, palette)
    elif kind == "reactions":
        _plot_reactions(ax, result, span_ref, palette)
    elif kind in {"nfd", "sfd", "bmd"}:
        _plot_internal_diagram(ax, result, span_ref, palette, kind)
    elif kind == "deformed":
        _plot_deformed(ax, result, span_ref, palette)

    fig.tight_layout()
    return fig


def _build_pdf_diagram_grid_png(result: AnalysisResult) -> bytes:
    """Merender grid 2x3 diagram struktur beresolusi tinggi untuk disisipkan ke PDF A4."""
    palette = _theme_palette("light")
    kinds: list[DiagramKind] = ["loads", "reactions", "nfd", "sfd", "bmd", "deformed"]

    xs = [n.x for n in result.nodes.values()]
    ys = [n.y for n in result.nodes.values()]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    span_ref = max(max(x_max - x_min, 1.0), max(y_max - y_min, 1.0))
    pad = span_ref * 0.28

    fig, axes = plt.subplots(3, 2, figsize=(10.5, 11.2), dpi=170)
    fig.patch.set_facecolor("#FFFFFF")

    for ax, kind in zip(axes.flat, kinds):
        ax.set_facecolor(palette["ax_bg"])
        ax.set_xlim(x_min - pad, x_max + pad)
        ax.set_ylim(y_min - pad * 0.95, y_max + pad * 1.08)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle="--", linewidth=0.5, color=palette["grid"], alpha=0.8)
        ax.tick_params(colors=palette["muted"], labelsize=7)
        for spine in ax.spines.values():
            spine.set_color(palette["grid"])
        ax.set_title(DIAGRAM_TITLES[kind], fontsize=9.5, fontweight="bold", color=palette["text"], pad=6)

        if kind == "loads":
            _plot_loads(ax, result, span_ref, palette)
        elif kind == "reactions":
            _plot_reactions(ax, result, span_ref, palette)
        elif kind in {"nfd", "sfd", "bmd"}:
            _plot_internal_diagram(ax, result, span_ref, palette, kind)
        elif kind == "deformed":
            _plot_deformed(ax, result, span_ref, palette)

    fig.tight_layout(pad=1.3)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170)
    plt.close(fig)
    return buf.getvalue()


def _pdf_safe(text: object) -> str:
    """Membersihkan teks agar aman pada font standar Latin-1 fpdf2."""
    s = str(text)
    replacements = {
        "—": "-",
        "–": "-",
        "φ": "phi",
        "Δ": "Delta",
        "≤": "<=",
        "≥": ">=",
        "·": ".",
        "×": "x",
        "’": "'",
        "“": '"',
        "”": '"',
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    return s.encode("latin-1", errors="replace").decode("latin-1")


class _JstaReportPDF(FPDF):
    """Subclass FPDF A4 dengan kop surat resmi dan footer nomor halaman."""

    def __init__(self, project_name: str, engineer_name: str) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self.project_name = _pdf_safe(project_name)
        self.engineer_name = _pdf_safe(engineer_name)
        self.set_auto_page_break(auto=True, margin=16)

    def header(self) -> None:
        if self.page_no() == 1:
            # Kop Surat Resmi di halaman pertama
            self.set_fill_color(29, 78, 216)
            self.rect(12, 10, 14, 14, style="F")
            # Ikon portal sederhana pada badge logo
            self.set_draw_color(255, 255, 255)
            self.set_line_width(0.8)
            self.line(15.5, 21.5, 15.5, 13.5)
            self.line(15.5, 13.5, 22.5, 13.5)
            self.line(22.5, 13.5, 22.5, 21.5)

            self.set_xy(29, 10)
            self.set_font("Helvetica", "B", 14)
            self.set_text_color(15, 23, 42)
            self.cell(0, 6.5, "J-STA v.1 - JANA STATICA STRUCTURAL ANALYSIS", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

            self.set_x(29)
            self.set_font("Helvetica", "", 9)
            self.set_text_color(71, 85, 105)
            self.cell(
                0,
                4.5,
                "Laporan Teknik Analisis Struktur Portal 2D (DSM) & Evaluasi Kapasitas Beton Bertulang SNI 2847",
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )

            self.set_x(29)
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(100, 116, 139)
            self.cell(
                0,
                4.0,
                f"Proyek: {self.project_name}   |   Perencana: {self.engineer_name}",
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )

            self.set_draw_color(29, 78, 216)
            self.set_line_width(0.7)
            self.line(12, 27, 198, 27)
            self.set_draw_color(203, 213, 225)
            self.set_line_width(0.25)
            self.line(12, 28.2, 198, 28.2)
            self.set_y(32)
        else:
            self.set_y(10)
            self.set_font("Helvetica", "B", 8.5)
            self.set_text_color(71, 85, 105)
            self.cell(120, 5, f"J-STA v.1 | {self.project_name}", align="L")
            self.cell(0, 5, f"Engineer: {self.engineer_name}", align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.set_draw_color(203, 213, 225)
            self.set_line_width(0.25)
            self.line(12, 16, 198, 16)
            self.set_y(20)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_draw_color(226, 232, 240)
        self.set_line_width(0.25)
        self.line(12, self.get_y() - 1, 198, self.get_y() - 1)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(95, 5, "Dihasilkan otomatis oleh J-STA v.1 (Direct Stiffness Method & SNI 2847)", align="L")
        self.cell(0, 5, f"Halaman {self.page_no()}/{{nb}}", align="R")


def _draw_section_heading(pdf: FPDF, title: str) -> None:
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(29, 78, 216)
    pdf.cell(0, 6.5, _pdf_safe(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_draw_color(226, 232, 240)
    pdf.set_line_width(0.3)
    pdf.line(12, pdf.get_y(), 198, pdf.get_y())
    pdf.ln(2)


def _draw_table(pdf: FPDF, headers: list[str], rows: list[list[str]], col_widths: list[float], alignments: list[str]) -> None:
    pdf.set_font("Helvetica", "B", 7.8)
    pdf.set_fill_color(15, 23, 42)
    pdf.set_text_color(255, 255, 255)
    for h, w, align in zip(headers, col_widths, alignments):
        pdf.cell(w, 6.5, _pdf_safe(h), border=1, align=align, fill=True)
    pdf.ln()

    pdf.set_font("Helvetica", "", 7.6)
    for r_idx, row in enumerate(rows):
        fill = (r_idx % 2) == 1
        if fill:
            pdf.set_fill_color(248, 250, 252)
        else:
            pdf.set_fill_color(255, 255, 255)

        for cell_val, w, align in zip(row, col_widths, alignments):
            text = _pdf_safe(cell_val)
            if text == "AMAN":
                pdf.set_text_color(5, 150, 105)
                pdf.set_font("Helvetica", "B", 7.6)
            elif text == "TIDAK AMAN":
                pdf.set_text_color(220, 38, 38)
                pdf.set_font("Helvetica", "B", 7.6)
            else:
                pdf.set_text_color(15, 23, 42)
                pdf.set_font("Helvetica", "", 7.6)
            pdf.cell(w, 5.8, text, border=1, align=align, fill=True)
        pdf.ln()


def generate_pdf_report(result: AnalysisResult) -> bytes:
    """Menghasilkan laporan teknik PDF A4 ber-kop surat dalam bentuk bytes."""
    pdf = _JstaReportPDF(result.project_name, result.engineer_name)
    pdf.alias_nb_pages()
    pdf.set_left_margin(12)
    pdf.set_right_margin(12)
    pdf.add_page()

    # 1. Ringkasan Proyek & Status Kelayakan
    _draw_section_heading(pdf, "1. Identitas Proyek & Ringkasan Analisis")
    timestamp_str = datetime.now().strftime("%d %B %Y, %H:%M WIB")
    meta_rows = [
        ("Nama Proyek", result.project_name, "Tanggal Laporan", timestamp_str),
        ("Engineer / Perencana", result.engineer_name, "Sumber Data", result.source_mode),
        ("Kombinasi Beban SNI", result.load_combination, "Status Struktur", result.overall_status),
        (
            "DCR Lentur Maks",
            f"{result.max_dcr_flexure:.3f}",
            "DCR Geser Maks",
            f"{result.max_dcr_shear:.3f}",
        ),
    ]
    for k1, v1, k2, v2 in meta_rows:
        pdf.set_font("Helvetica", "B", 8.2)
        pdf.set_text_color(71, 85, 105)
        pdf.cell(38, 5.8, _pdf_safe(k1), border=1, fill=False)
        pdf.set_font("Helvetica", "", 8.2)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(55, 5.8, _pdf_safe(v1), border=1)

        pdf.set_font("Helvetica", "B", 8.2)
        pdf.set_text_color(71, 85, 105)
        pdf.cell(38, 5.8, _pdf_safe(k2), border=1)
        if v2 in {"AMAN", "TIDAK AMAN"}:
            pdf.set_font("Helvetica", "B", 8.5)
            pdf.set_text_color(5, 150, 105) if v2 == "AMAN" else pdf.set_text_color(220, 38, 38)
        else:
            pdf.set_font("Helvetica", "", 8.2)
            pdf.set_text_color(15, 23, 42)
        pdf.cell(55, 5.8, _pdf_safe(v2), border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # 2. Visualisasi Diagram Struktur
    _draw_section_heading(pdf, "2. Diagram Struktur (Beban, Reaksi, NFD, SFD, BMD & Deformasi)")
    grid_png = _build_pdf_diagram_grid_png(result)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp.write(grid_png)
        tmp_path = Path(tmp.name)

    try:
        pdf.image(str(tmp_path), x=14, y=pdf.get_y(), w=182)
    finally:
        tmp_path.unlink(missing_ok=True)

    # Halaman 2: Tabel Hasil Numerik & Cek SNI 2847
    pdf.add_page()
    _draw_section_heading(pdf, "3. Evaluasi Kapasitas Beton Bertulang (SNI 2847)")
    sni_headers = [
        "Elemen",
        "bxh (mm)",
        "Mu (kNm)",
        "phi Mn",
        "DCR M",
        "Vu (kN)",
        "phi Vn",
        "DCR V",
        "Delta (mm)",
        "L/240",
        "Status",
    ]
    sni_widths = [16, 20, 17, 17, 14, 16, 16, 14, 18, 16, 22]
    sni_aligns = ["C", "C", "R", "R", "R", "R", "R", "R", "R", "R", "C"]
    sni_rows_fmt = []
    for _, r in result.sni_df.iterrows():
        sni_rows_fmt.append(
            [
                f"{r['Elemen']}",
                str(r["b x h (mm)"]),
                f"{r['Mu (kN.m)']:.2f}",
                f"{r['phi Mn (kN.m)']:.2f}",
                f"{r['DCR Lentur']:.3f}",
                f"{r['Vu (kN)']:.2f}",
                f"{r['phi Vn (kN)']:.2f}",
                f"{r['DCR Geser']:.3f}",
                f"{r['Delta maks (mm)']:.3f}",
                f"{r['Izin L/240 (mm)']:.2f}",
                str(r["Status"]),
            ]
        )
    _draw_table(pdf, sni_headers, sni_rows_fmt, sni_widths, sni_aligns)

    pdf.ln(3)
    _draw_section_heading(pdf, "4. Rekap Gaya Dalam Ekstrem (25 Titik/Elemen)")
    int_headers = ["Elemen", "Peran", "L (m)", "N maks (kN)", "N min (kN)", "V maks (kN)", "V min (kN)", "M maks (kNm)", "M min (kNm)"]
    int_widths = [16, 26, 14, 21, 21, 21, 21, 23, 23]
    int_aligns = ["C", "L", "R", "R", "R", "R", "R", "R", "R"]
    int_rows_fmt = [
        [
            str(r["Elemen"]),
            str(r["Peran"]),
            f"{r['L (m)']:.2f}",
            f"{r['N maks (kN)']:.2f}",
            f"{r['N min (kN)']:.2f}",
            f"{r['V maks (kN)']:.2f}",
            f"{r['V min (kN)']:.2f}",
            f"{r['M maks (kN.m)']:.2f}",
            f"{r['M min (kN.m)']:.2f}",
        ]
        for _, r in result.internal_summary_df.iterrows()
    ]
    _draw_table(pdf, int_headers, int_rows_fmt, int_widths, int_aligns)

    pdf.ln(3)
    _draw_section_heading(pdf, "5. Reaksi Tumpuan & Perpindahan Titik Simpul")
    reac_headers = ["Node", "Tumpuan", "Rx (kN)", "Ry (kN)", "Mz (kN.m)"]
    reac_widths = [30, 36, 40, 40, 40]
    reac_aligns = ["C", "C", "R", "R", "R"]
    reac_rows_fmt = [
        [
            str(r["Node"]),
            str(r["Tumpuan"]),
            f"{r['Rx (kN)']:.3f}",
            f"{r['Ry (kN)']:.3f}",
            f"{r['Mz (kN.m)']:.3f}",
        ]
        for _, r in result.reactions_df.iterrows()
    ]
    _draw_table(pdf, reac_headers, reac_rows_fmt, reac_widths, reac_aligns)

    pdf.ln(3)
    disp_headers = ["Node", "X (m)", "Y (m)", "Tumpuan", "ux (mm)", "uy (mm)", "rz (mrad)"]
    disp_widths = [24, 22, 22, 28, 30, 30, 30]
    disp_aligns = ["C", "R", "R", "C", "R", "R", "R"]
    disp_rows_fmt = [
        [
            str(r["Node"]),
            f"{r['X (m)']:.2f}",
            f"{r['Y (m)']:.2f}",
            str(r["Tumpuan"]),
            f"{r['ux (mm)']:.4f}",
            f"{r['uy (mm)']:.4f}",
            f"{r['rz (mrad)']:.4f}",
        ]
        for _, r in result.displacements_df.iterrows()
    ]
    _draw_table(pdf, disp_headers, disp_rows_fmt, disp_widths, disp_aligns)

    # 6. Kesimpulan & Pengesahan
    pdf.ln(4)
    _draw_section_heading(pdf, "6. Kesimpulan Teknis")
    pdf.set_font("Helvetica", "", 8.8)
    pdf.set_text_color(15, 23, 42)
    conclusion = (
        f"Berdasarkan analisis metode kekakuan langsung 2D pada kombinasi beban {result.load_combination}, "
        f"struktur '{result.project_name}' menghasilkan rasio kapasitas lentur maksimum DCR = {result.max_dcr_flexure:.3f}, "
        f"rasio geser maksimum DCR = {result.max_dcr_shear:.3f}, dan lendutan maksimum {result.max_deflection_mm:.3f} mm "
        f"(batas izin L/240 = {result.max_allow_deflection_mm:.2f} mm). "
        f"Secara keseluruhan struktur dinyatakan {result.overall_status} terhadap persyaratan kekuatan dan layan SNI 2847."
    )
    pdf.multi_cell(0, 5.2, _pdf_safe(conclusion))

    pdf.ln(6)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.cell(125, 5, "")
    pdf.cell(0, 5, "Diperiksa & Disetujui oleh,", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(12)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.cell(125, 5, "")
    pdf.cell(0, 5, _pdf_safe(result.engineer_name), align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 7.8)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(125, 4.5, "")
    pdf.cell(0, 4.5, "Structural Engineer", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    return bytes(pdf.output())
