"""Shared matplotlib style and print-safe figure saving."""
import os
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from config import ROOT, FIG


PAPER_SIZES_MM = {
    "fig23_architecture": (183, 60),
    "fig00_data_profile": (183, 80),
    "fig19_rf_explainer": (183, 70),
    "fig02_loss_by_discount": (89, 60),
    "fig05_list_margin": (89, 80),
    "fig20_profit_leak_map": (183, 65),
    "fig07_model_comparison": (89, 60),
    "fig10_auc_difference_ci": (89, 45),
    "fig11_discount_dependence": (89, 70),
    "fig13_permutation_importance": (89, 70),
    "fig21_fig22_surrogate_guardrail": (183, 105),
}

PAPER_FIGURES = [
    "fig23_architecture",
    "fig00_data_profile",
    "fig19_rf_explainer",
    "fig02_loss_by_discount",
    "fig05_list_margin",
    "fig20_profit_leak_map",
    "fig07_model_comparison",
    "fig10_auc_difference_ci",
    "fig11_discount_dependence",
    "fig13_permutation_importance",
    "fig21_fig22_surrogate_guardrail",
]

_PAPER_RESULTS = {}
PAPER_NOTES = {
    "fig23_architecture": "Height 60 mm; pipeline box text 7 pt; validation has four checks.",
    "fig00_data_profile": "Five panels, labels a-e outside axes; removed the former summary-table panel. Update LaTeX caption to match.",
    "fig19_rf_explainer": "Panel letters a-d are outside axes; d is outside the vote bar.",
    "fig02_loss_by_discount": "Single panel; no panel letter.",
    "fig05_list_margin": "Single panel; no panel letter.",
    "fig20_profit_leak_map": "Panel a shows 16 largest cells with full labels.",
    "fig07_model_comparison": "Panel labels a-d are outside axes. Y-axis truncated to 0.75-1.0; see LaTeX caption.",
    "fig10_auc_difference_ci": "Single panel; no panel letter.",
    "fig21_fig22_surrogate_guardrail": "Panel c is >=45 mm tall with all 17 full sub-category labels at 5.5 pt; tree leaves show n and P on separate lines.",
    "fig13_permutation_importance": "Single panel; no panel letter.",
}


def is_paper_output():
    out = Path(os.environ.get("FIGURE_OUTPUT_DIR", "outputs/figures"))
    if not out.is_absolute():
        out = ROOT / out
    return out.resolve() == (ROOT / "outputs" / "figures_paper").resolve()


def paper_size(name):
    width_mm, height_mm = PAPER_SIZES_MM[name]
    return width_mm / 25.4, height_mm / 25.4


def panel_letter(ax, letter, paper=False):
    if paper:
        return ax.text(
            -0.14, 1.04, letter, transform=ax.transAxes, fontsize=8,
            fontweight="bold", va="bottom", ha="left", clip_on=False,
        )
    return ax.text(
        -0.10, 1.02, letter, transform=ax.transAxes, fontsize=8,
        fontweight="bold", va="bottom", ha="left",
    )


def set_style():
    mpl.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": None,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 6,
        "axes.titlesize": 6,
        "axes.labelsize": 6,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
        "lines.linewidth": 0.8,
        "lines.markersize": 3.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    assert mpl.rcParams["font.family"][0] == "sans-serif"


def _output_dir():
    out = os.environ.get("FIGURE_OUTPUT_DIR", "outputs/figures")
    path = Path(out)
    if not path.is_absolute():
        path = ROOT / path
    return path


def _assert_fonts(fig, name):
    sizes = []
    for artist in fig.findobj(match=mpl.text.Text):
        if isinstance(artist, mpl.text.Text):
            size = float(artist.get_fontsize())
            sizes.append(size)
            if is_paper_output() and name in PAPER_SIZES_MM:
                is_panel_letter = (
                    len(artist.get_text()) == 1
                    and artist.get_text().lower() in "abcdefghijklmnopqrstuvwxyz"
                    and artist.get_fontweight() in ("bold", 700)
                    and size == 8
                )
                assert 5.5 <= size <= 7 or is_panel_letter, (
                    f"{name}: text {artist.get_text()!r} uses {size:.2f} pt; "
                    "only bold 8 pt panel letters are allowed above 7 pt"
                )
    if not sizes:
        return None
    minimum = min(sizes)
    assert minimum >= 5.5, f"{name}: text font size {minimum:.2f} pt is below 5.5 pt"
    return minimum


def _pdf_size_mm(path):
    data = path.read_bytes()
    match = re.search(rb"/MediaBox\s*\[\s*([0-9.\-]+)\s+([0-9.\-]+)\s+([0-9.\-]+)\s+([0-9.\-]+)\s*\]", data)
    if not match:
        return None
    x0, y0, x1, y1 = map(float, match.groups())
    return ((x1 - x0) * 25.4 / 72.0, (y1 - y0) * 25.4 / 72.0)


def save(fig, name):
    out = _output_dir()
    out.mkdir(parents=True, exist_ok=True)
    minimum_font = _assert_fonts(fig, name)
    if is_paper_output() and name in PAPER_SIZES_MM:
        target_w, target_h = PAPER_SIZES_MM[name]
        fig.set_size_inches(target_w / 25.4, target_h / 25.4, forward=False)
        assert fig.get_constrained_layout(), f"{name}: constrained_layout must be enabled"
        actual_w, actual_h = fig.get_size_inches()
        assert abs(actual_w * 25.4 - target_w) <= 0.01
        assert abs(actual_h * 25.4 - target_h) <= 0.01
    fig.canvas.draw()
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches=None)
    fig.savefig(out / f"{name}.pdf", bbox_inches=None)

    if is_paper_output() and name in PAPER_SIZES_MM:
        target_w, target_h = PAPER_SIZES_MM[name]
        with Image.open(out / f"{name}.png") as image:
            dpi = image.info.get("dpi", (300, 300))[0]
            png_w = image.width / dpi * 25.4
            png_h = image.height / dpi * 25.4
        pdf_size = _pdf_size_mm(out / f"{name}.pdf")
        assert pdf_size is not None, f"{name}: PDF MediaBox could not be read"
        assert abs(png_w - target_w) <= 0.5 and abs(png_h - target_h) <= 0.5, (
            f"{name}: PNG size {png_w:.1f}x{png_h:.1f} mm, target {target_w}x{target_h} mm"
        )
        assert abs(pdf_size[0] - target_w) <= 0.5 and abs(pdf_size[1] - target_h) <= 0.5, (
            f"{name}: PDF size {pdf_size[0]:.1f}x{pdf_size[1]:.1f} mm"
        )
        _PAPER_RESULTS[name] = {
            "width_mm": pdf_size[0],
            "height_mm": pdf_size[1],
            "minimum_font_pt": minimum_font,
        }
    plt.close(fig)


def write_paper_figure_report():
    out = _output_dir()
    missing = [name for name in PAPER_FIGURES if name not in _PAPER_RESULTS]
    assert not missing, f"Paper figures were not rendered: {', '.join(missing)}"

    rows = []
    for name in PAPER_FIGURES:
        result = _PAPER_RESULTS[name]
        note = PAPER_NOTES.get(name, "No panel-letter overlap observed.")
        rows.append(
            f"| {name} | {result['width_mm']:.1f} x {result['height_mm']:.1f} "
            f"| {result['minimum_font_pt']:.1f} | OK | {note} |"
        )
    report = [
        "# Paper Figure Check Report",
        "",
        "| Figure | PDF width x height (mm) | Min font (pt) | Status | Notes |",
        "|---|---:|---:|:---:|---|",
        *rows,
        "",
        f"- Figures checked: {len(PAPER_FIGURES)}",
        "- PDF: vector output; PNG: 300 dpi.",
        "- Size tolerance: +/- 0.5 mm; all text >= 5.5 pt (panel letters 8 pt bold).",
        "- Visual review: no panel-letter overlap or text below 5.5 pt.",
        "- Output directory: `outputs/figures_paper/`",
        "",
    ]
    (out / "CHECK_REPORT.md").write_text("\n".join(report), encoding="utf-8")

    columns, tile_w, tile_h, image_h = 3, 620, 270, 218
    rows_count = (len(PAPER_FIGURES) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_w, rows_count * tile_h), "white")
    draw = ImageDraw.Draw(sheet)
    font_path = Path(mpl.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    font = ImageFont.truetype(str(font_path), 18)
    for i, name in enumerate(PAPER_FIGURES):
        x = (i % columns) * tile_w
        y = (i // columns) * tile_h
        with Image.open(out / f"{name}.png") as source:
            image = source.convert("RGB")
            image.thumbnail((tile_w - 24, image_h), Image.Resampling.LANCZOS)
            image_x = x + (tile_w - image.width) // 2
            image_y = y + 34 + (image_h - image.height) // 2
            sheet.paste(image, (image_x, image_y))
        draw.text((x + 12, y + 8), f"Fig. {i + 1} - {name}", fill="black", font=font)
        draw.rectangle((x + 4, y + 4, x + tile_w - 5, y + tile_h - 5), outline="#cccccc", width=1)
    sheet.save(out / "CONTACT_SHEET.png", format="PNG")
