"""Pure-Python ANAVA-branded A4 PDF report generator (ReportLab + Matplotlib Agg).

Strictly descriptive research prototype output. Contains no diagnostic sections,
no fabricated Z-scores or T-scores, and uses de-identified identifiers only.
For research and wellness use. Not a diagnosis. The treating doctor decides.
"""

from __future__ import annotations

import io
import math
import os
import re
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle, Polygon, Wedge  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image as PILImage  # noqa: E402
from scipy.interpolate import RBFInterpolator  # noqa: E402

from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.lib.utils import ImageReader  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.pdfgen import canvas as pdf_canvas  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from . import config  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parent.parent
_IST = timezone(timedelta(hours=5, minutes=30))
_PAGE_W, _PAGE_H = A4
_MARGIN_X = 18 * mm
_MARGIN_TOP = 20 * mm
_MARGIN_BOTTOM = 19 * mm
_CONTENT_W = _PAGE_W - 2 * _MARGIN_X

# Standard 10-20 2D scalp coordinates matching demo/index.html (normalized inside unit head circle)
_ELECTRODE_2D = {
    "Fp1": (-0.28, 0.78),
    "Fp2": (0.28, 0.78),
    "F7": (-0.70, 0.44),
    "F3": (-0.36, 0.41),
    "Fz": (0.00, 0.39),
    "F4": (0.36, 0.41),
    "F8": (0.70, 0.44),
    "T7": (-0.82, 0.00),
    "C3": (-0.42, 0.00),
    "Cz": (0.00, 0.00),
    "C4": (0.42, 0.00),
    "T8": (0.82, 0.00),
    "P7": (-0.70, -0.44),
    "P3": (-0.36, -0.41),
    "Pz": (0.00, -0.39),
    "P4": (0.36, -0.41),
    "P8": (0.70, -0.44),
    "O1": (-0.28, -0.78),
    "O2": (0.28, -0.78),
}

_ALPHA_CMAP = LinearSegmentedColormap.from_list(
    "anava_alpha",
    ["#fff7e6", "#fed976", "#fd8d3c", "#e31a1c", "#800026"],
)
_THETA_CMAP = LinearSegmentedColormap.from_list(
    "anava_theta",
    ["#f0f9e8", "#bae4bc", "#7bccc4", "#2b8cbe", "#084081"],
)
_DIFF_CMAP = LinearSegmentedColormap.from_list(
    "anava_diff",
    ["#1d4ed8", "#60a5fa", "#f8fafc", "#f87171", "#b91c1c"],
)

_PSD_BANDS = (
    ("Delta", 1.0, 4.0, "#cbd5e1", 0.25),
    ("Theta", 4.0, 8.0, "#7bccc4", 0.22),
    ("Alpha", 8.0, 13.0, "#fd8d3c", 0.20),
    ("Beta", 13.0, 30.0, "#4a8774", 0.14),
    ("Low Gamma", 30.0, 40.0, "#94a3b8", 0.16),
)

_BIOMARKER_META = (
    ("frontal_alpha_asymmetry", "Frontal Alpha Asymmetry", "ln(F4) - ln(F3) alpha", ""),
    ("theta_alpha_ratio", "Theta / Alpha Ratio", "Mean frontal (Fz, F3, F4)", ""),
    ("alpha_power", "Posterior Alpha Power", "Mean relative (O1, O2, Pz)", ""),
    ("beta_power", "Frontal Beta Power", "Mean relative (F3, F4, Fz)", ""),
    ("peak_alpha_frequency", "Peak Alpha Frequency", "Posterior peak (7–13 Hz)", " Hz"),
)

_C = {k: colors.HexColor(v) for k, v in config.REPORT_COLORS.items()}
_FONTS_REGISTERED = False
_FONT_SANS = "Helvetica"
_FONT_SANS_BOLD = "Helvetica-Bold"
_FONT_SERIF = "Times-Roman"
_FONT_SERIF_BOLD = "Times-Bold"


def _ensure_fonts() -> None:
    """Register optional local Lato/Gelasio TTFs if installed; fall back cleanly to built-ins."""
    global _FONTS_REGISTERED, _FONT_SANS, _FONT_SANS_BOLD, _FONT_SERIF, _FONT_SERIF_BOLD
    if _FONTS_REGISTERED:
        return
    _FONTS_REGISTERED = True
    font_dir = _REPO_ROOT / "demo" / "assets" / "fonts"
    candidates = [
        ("Lato", "Lato-Regular.ttf", "Lato-Bold.ttf", True),
        ("Gelasio", "Gelasio-Regular.ttf", "Gelasio-Bold.ttf", False),
    ]
    for fam, reg_file, bold_file, is_sans in candidates:
        reg_path = font_dir / reg_file
        bold_path = font_dir / bold_file
        if reg_path.is_file() and bold_path.is_file():
            try:
                pdfmetrics.registerFont(TTFont(fam, str(reg_path)))
                pdfmetrics.registerFont(TTFont(f"{fam}-Bold", str(bold_path)))
                if is_sans:
                    _FONT_SANS, _FONT_SANS_BOLD = fam, f"{fam}-Bold"
                else:
                    _FONT_SERIF, _FONT_SERIF_BOLD = fam, f"{fam}-Bold"
            except Exception:
                pass


def _resolve_logo_path(logo_path: str | Path | None = None) -> Path | None:
    if logo_path:
        p = Path(logo_path)
        return p if p.is_file() else None
    env_val = os.environ.get(config.LOGO_PATH_ENV_VAR)
    if env_val:
        p = Path(env_val)
        if p.is_file():
            return p
    default_p = _REPO_ROOT / config.DEFAULT_LOGO_PATH
    return default_p if default_p.is_file() else None


def _make_faint_watermark_png(logo_path: Path, alpha: float = 0.06) -> bytes | None:
    try:
        with PILImage.open(logo_path).convert("RGBA") as img:
            arr = np.array(img, dtype=np.float32)
            arr[:, :, 3] = arr[:, :, 3] * float(alpha)
            out = PILImage.fromarray(arr.astype(np.uint8), mode="RGBA")
            buf = io.BytesIO()
            out.save(buf, format="PNG")
            return buf.getvalue()
    except Exception:
        return None


def _draw_brand_bar(c: pdf_canvas.Canvas, x: float, y: float, width: float, height: float) -> None:
    cur_x = x
    for frac, hex_col in config.REPORT_BRAND_BAR:
        seg_w = width * frac
        c.setFillColor(colors.HexColor(hex_col))
        c.rect(cur_x, y, seg_w, height, stroke=0, fill=1)
        cur_x += seg_w


def _draw_spaced_text(c: pdf_canvas.Canvas, text: str, x: float, y: float, font_name: str, font_size: float, char_space: float, align: str = "left") -> None:
    c.saveState()
    c.setFont(font_name, font_size)
    t_obj = c.beginText()
    t_obj.setFont(font_name, font_size)
    t_obj.setCharSpace(char_space)
    total_w = pdfmetrics.stringWidth(text, font_name, font_size) + char_space * max(0, len(text) - 1)
    if align == "right":
        tx = x - total_w
    elif align == "center":
        tx = x - total_w / 2.0
    else:
        tx = x
    t_obj.setTextOrigin(tx, y)
    t_obj.textOut(text)
    t_obj.setCharSpace(0.0)
    c.drawText(t_obj)
    c.restoreState()


def _ist_now_str() -> str:
    return datetime.now(_IST).strftime("%Y-%m-%d %H:%M IST")


def _safe_text(value: Any, fallback: str = "—") -> str:
    if value is None or value == "":
        return fallback
    txt = str(value)
    # Minimal XML escaping for ReportLab Paragraph
    return txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _fmt_num(val: Any, decimals: int = 4, suffix: str = "") -> str:
    if val is None or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        return "n/a"
    return f"{float(val):.{decimals}f}{suffix}"


def _build_styles() -> dict[str, ParagraphStyle]:
    _ensure_fonts()
    return {
        "eyebrow": ParagraphStyle(
            "eyebrow",
            fontName=_FONT_SANS_BOLD,
            fontSize=7.0,
            leading=9.2,
            textColor=_C["pine"],
            spaceAfter=2,
        ),
        "title": ParagraphStyle(
            "title",
            fontName=_FONT_SERIF,
            fontSize=21.0,
            leading=24.2,
            textColor=_C["navy"],
            spaceAfter=2,
        ),
        "subtitle": ParagraphStyle(
            "subtitle",
            fontName=_FONT_SANS,
            fontSize=9.0,
            leading=12.5,
            textColor=_C["pine"],
            spaceAfter=6,
        ),
        "meta_label": ParagraphStyle(
            "meta_label",
            fontName=_FONT_SANS_BOLD,
            fontSize=6.6,
            leading=8.2,
            textColor=_C["slate"],
        ),
        "meta_value": ParagraphStyle(
            "meta_value",
            fontName=_FONT_SANS_BOLD,
            fontSize=8.8,
            leading=11.4,
            textColor=_C["navy"],
        ),
        "sec_num": ParagraphStyle(
            "sec_num",
            fontName=_FONT_SANS_BOLD,
            fontSize=9.2,
            leading=11.5,
            textColor=_C["pine"],
        ),
        "sec_title": ParagraphStyle(
            "sec_title",
            fontName=_FONT_SERIF_BOLD,
            fontSize=10.5,
            leading=13.0,
            textColor=_C["navy"],
        ),
        "body": ParagraphStyle(
            "body",
            fontName=_FONT_SANS,
            fontSize=8.4,
            leading=11.6,
            textColor=_C["ink"],
        ),
        "body_sm": ParagraphStyle(
            "body_sm",
            fontName=_FONT_SANS,
            fontSize=7.3,
            leading=9.6,
            textColor=_C["ink"],
        ),
        "th": ParagraphStyle(
            "th",
            fontName=_FONT_SANS_BOLD,
            fontSize=6.6,
            leading=8.4,
            textColor=_C["slate"],
        ),
        "disclaimer": ParagraphStyle(
            "disclaimer",
            fontName=_FONT_SANS_BOLD,
            fontSize=7.6,
            leading=10.4,
            textColor=_C["brass_ink"],
        ),
        "end": ParagraphStyle(
            "end",
            fontName=_FONT_SANS,
            fontSize=7.0,
            leading=9.5,
            textColor=_C["slate_2"],
            alignment=1,
        ),
        "clinic_name": ParagraphStyle(
            "clinic_name",
            fontName=_FONT_SERIF_BOLD,
            fontSize=11.0,
            leading=13.5,
            textColor=_C["navy"],
        ),
        "clinic_contact": ParagraphStyle(
            "clinic_contact",
            fontName=_FONT_SANS,
            fontSize=8.4,
            leading=11.0,
            textColor=_C["pine"],
        ),
    }


def _make_numbered_canvas(
    *,
    report_title: str,
    record_label: str,
    report_id: str,
    report_date_ist: str,
    logo_path: Path | None,
):
    watermark_bytes = _make_faint_watermark_png(logo_path, alpha=0.06) if logo_path else None
    watermark_reader = ImageReader(io.BytesIO(watermark_bytes)) if watermark_bytes else None
    watermark_size = watermark_reader.getSize() if watermark_reader else None

    class _AnavaCanvas(pdf_canvas.Canvas):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._saved_page_states: list[dict[str, Any]] = []

        def showPage(self):
            self._saved_page_states.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            num_pages = len(self._saved_page_states)
            for state in self._saved_page_states:
                self.__dict__.update(state)
                self._draw_chrome(num_pages)
                super().showPage()
            super().save()

        def _draw_chrome(self, total_pages: int) -> None:
            _ensure_fonts()
            page_num = self._pageNumber

            # Faint centered watermark behind content on every page
            self.saveState()
            if watermark_reader is not None and watermark_size is not None:
                wm_w = 92 * mm
                aspect = watermark_size[1] / max(1, watermark_size[0])
                wm_h = wm_w * aspect
                self.drawImage(
                    watermark_reader,
                    (_PAGE_W - wm_w) / 2.0,
                    (_PAGE_H - wm_h) / 2.0,
                    width=wm_w,
                    height=wm_h,
                    preserveAspectRatio=True,
                    mask="auto",
                )
            else:
                self.setFillColor(colors.Color(0.106, 0.169, 0.267, alpha=0.045))
                self.translate(_PAGE_W / 2.0, _PAGE_H / 2.0)
                self.rotate(28)
                _draw_spaced_text(self, "ANAVA CLINICS", 0, 0, _FONT_SERIF_BOLD, 30, 3.0, align="center")
            self.restoreState()

            # Page 1 Letterhead vs Pages 2+ Running Header (matching final-report.template.html)
            if page_num == 1:
                _draw_brand_bar(self, _MARGIN_X, _PAGE_H - 11.5 * mm, _CONTENT_W, 2.6)
                header_bottom_y = _PAGE_H - 35.5 * mm
                if logo_path is not None:
                    try:
                        with PILImage.open(logo_path) as im:
                            lw = 26 * mm
                            lh = min(20.5 * mm, lw * (im.height / max(1, im.width)))
                        self.drawImage(
                            str(logo_path),
                            _MARGIN_X,
                            header_bottom_y + 2.4 * mm,
                            width=lw,
                            height=lh,
                            preserveAspectRatio=True,
                            mask="auto",
                        )
                    except Exception:
                        _draw_typographic_logo(self, _MARGIN_X, header_bottom_y + 8.5 * mm)
                else:
                    _draw_typographic_logo(self, _MARGIN_X, header_bottom_y + 8.5 * mm)

                right_x = _PAGE_W - _MARGIN_X
                self.setFillColor(_C["navy"])
                _draw_spaced_text(
                    self,
                    config.REPORT_ORG_NAME,
                    right_x,
                    header_bottom_y + 13.0 * mm,
                    _FONT_SERIF_BOLD,
                    11.2,
                    2.0,
                    align="right",
                )
                self.setFillColor(_C["pine"])
                self.setFont(_FONT_SANS, 8.0)
                self.drawRightString(right_x, header_bottom_y + 7.6 * mm, config.REPORT_CONTACT_LINE)

                self.setStrokeColor(_C["pine"])
                self.setLineWidth(0.9)
                self.line(_MARGIN_X, header_bottom_y + 0.6 * mm, right_x, header_bottom_y + 0.6 * mm)
            else:
                _draw_brand_bar(self, _MARGIN_X, _PAGE_H - 7.5 * mm, _CONTENT_W, 2.0)
                hy = _PAGE_H - 16 * mm
                if logo_path is not None:
                    try:
                        self.drawImage(
                            str(logo_path),
                            _MARGIN_X,
                            hy + 1.0 * mm,
                            width=18 * mm,
                            height=7 * mm,
                            preserveAspectRatio=True,
                            mask="auto",
                        )
                    except Exception:
                        self.setFillColor(_C["navy"])
                        _draw_spaced_text(self, "ANAVA CLINICS", _MARGIN_X, hy + 2.8 * mm, _FONT_SERIF_BOLD, 7.6, 1.0)
                else:
                    self.setFillColor(_C["navy"])
                    _draw_spaced_text(self, "ANAVA CLINICS", _MARGIN_X, hy + 2.8 * mm, _FONT_SERIF_BOLD, 7.6, 1.0)

                self.setFillColor(_C["slate"])
                self.setFont(_FONT_SANS, 7.0)
                self.drawRightString(_PAGE_W - _MARGIN_X, hy + 2.6 * mm, f"{report_title}  ·  {record_label}")
                self.setStrokeColor(_C["sage_100"])
                self.setLineWidth(0.6)
                self.line(_MARGIN_X, hy + 0.2 * mm, _PAGE_W - _MARGIN_X, hy + 0.2 * mm)

            # Running Footer (every page) — clean 2-line layout, zero overlap
            fy = 11.2 * mm
            self.setStrokeColor(_C["sage_100"])
            self.setLineWidth(0.6)
            self.line(_MARGIN_X, fy + 4.4 * mm, _PAGE_W - _MARGIN_X, fy + 4.4 * mm)

            self.setFont(_FONT_SANS, 6.2)
            self.setFillColor(_C["slate"])
            self.drawString(_MARGIN_X, fy + 0.8 * mm, f"{config.REPORT_ORG_NAME}  ·  {config.REPORT_WEBSITE}")
            self.drawRightString(
                _PAGE_W - _MARGIN_X,
                fy + 0.8 * mm,
                f"Page {page_num} of {total_pages}  ·  {report_id}",
            )
            self.setFont(_FONT_SANS, 6.0)
            self.setFillColor(_C["pine_ink"])
            self.drawString(_MARGIN_X, fy - 2.6 * mm, config.REPORT_NOTICE)
            self.setFillColor(_C["slate_2"])
            self.drawRightString(_PAGE_W - _MARGIN_X, fy - 2.6 * mm, report_date_ist)

    return _AnavaCanvas


def _draw_typographic_logo(c: pdf_canvas.Canvas, x: float, y: float) -> None:
    c.setFillColor(_C["pine"])
    c.rect(x, y - 0.5 * mm, 2.0 * mm, 8.2 * mm, stroke=0, fill=1)
    c.setFillColor(_C["navy"])
    _draw_spaced_text(c, "ANAVA", x + 3.6 * mm, y + 3.6 * mm, _FONT_SERIF_BOLD, 12.0, 1.8)
    c.setFillColor(_C["pine"])
    _draw_spaced_text(c, "CLINICS", x + 3.8 * mm, y + 0.0 * mm, _FONT_SANS_BOLD, 6.4, 2.2)


def _section_heading(num: str, title: str, styles: dict[str, ParagraphStyle]) -> Table:
    tbl = Table(
        [[Paragraph(num, styles["sec_num"]), Paragraph(title.upper(), styles["sec_title"])]],
        colWidths=[8.5 * mm, _CONTENT_W - 8.5 * mm],
    )
    tbl.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
                ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
                ("LINEBELOW", (0, 0), (-1, 0), 0.6, _C["sage_100"]),
            ]
        )
    )
    return tbl


def _metadata_panel(rows: list[tuple[str, str]], styles: dict[str, ParagraphStyle]) -> Table:
    # Render 4 columns matching .patient-panel / .kv in final-report.template.html
    data = []
    for i in range(0, len(rows), 4):
        chunk = rows[i : i + 4]
        while len(chunk) < 4:
            chunk.append(("", ""))
        cell_row = []
        for label, val in chunk:
            if label:
                cell_row.append(
                    Paragraph(
                        f"<font name='{_FONT_SANS_BOLD}' size='6.4' color='{config.REPORT_COLORS['slate']}'>"
                        f"{_safe_text(label.upper())}</font><br/>"
                        f"<font name='{_FONT_SANS_BOLD}' size='8.7' color='{config.REPORT_COLORS['navy']}'>"
                        f"{_safe_text(val)}</font>",
                        styles["meta_value"],
                    )
                )
            else:
                cell_row.append(Paragraph("", styles["meta_value"]))
        data.append(cell_row)

    tbl = Table(data, colWidths=[_CONTENT_W / 4.0] * 4)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _C["bone"]),
                ("LINEBEFORE", (0, 0), (0, -1), 2.6, _C["pine"]),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return tbl


def _disclaimer_callout(styles: dict[str, ParagraphStyle]) -> Table:
    tbl = Table(
        [[Paragraph(
            f"<b>NON-DIAGNOSTIC NOTICE:</b>  {config.REPORT_NOTICE}. "
            "Output contains descriptive spectral metrics and signal-quality checks only. "
            "No clinical classification, normative Z-score, or T-score is computed without an active validated reference. "
            f"{config.DISCLAIMER}",
            styles["disclaimer"],
        )]],
        colWidths=[_CONTENT_W],
    )
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _C["brass_tint"]),
                ("LINEBEFORE", (0, 0), (0, -1), 2.2, _C["brass"]),
                ("BOX", (0, 0), (-1, -1), 0.4, _C["hair"]),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def _closing_clinic_card(styles: dict[str, ParagraphStyle]) -> list:
    tbl = Table(
        [[Paragraph(
            f"<font name='{_FONT_SANS_BOLD}' size='6.4' color='{config.REPORT_COLORS['pine']}'>REPORT ISSUED BY</font><br/>"
            f"<font name='{_FONT_SERIF_BOLD}' size='10.0' color='{config.REPORT_COLORS['navy']}'>{config.REPORT_ORG_NAME}</font><br/>"
            f"<font name='{_FONT_SANS}' size='7.4' color='{config.REPORT_COLORS['pine']}'>{config.REPORT_CONTACT_LINE}</font>",
            styles["body"],
        )]],
        colWidths=[_CONTENT_W],
    )
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _C["bone"]),
                ("LINEBEFORE", (0, 0), (0, -1), 2.6, _C["pine"]),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return [Spacer(1, 4 * mm), tbl, Spacer(1, 3 * mm), Paragraph("END OF REPORT", styles["end"])]


def _extract_ch_metric_dict(map_values: dict | None, metric: str) -> dict[str, float]:
    out: dict[str, float] = {}
    if not isinstance(map_values, dict):
        return out
    for ch, entry in map_values.items():
        if isinstance(entry, dict) and metric in entry and entry[metric] is not None:
            v = float(entry[metric])
            if math.isfinite(v):
                out[ch] = v
    return out


def _draw_scalp_ax(ax, values: dict[str, float], cmap, vmin: float, vmax: float, title: str, subtitle: str, ticks: tuple[float, float, float]) -> None:
    ax.set_aspect("equal")
    ax.axis("off")

    pts = []
    vals = []
    for ch, val in values.items():
        if ch in _ELECTRODE_2D and math.isfinite(val):
            pts.append(_ELECTRODE_2D[ch])
            vals.append(val)

    # Head rim, nose, ears
    nose = Polygon([(-0.12, 0.99), (0.0, 1.15), (0.12, 0.99)], closed=True, facecolor="#f8fafc", edgecolor="#334155", linewidth=1.3, zorder=1)
    ax.add_patch(nose)
    ax.add_patch(Wedge((-0.99, 0.0), 0.14, 90, 270, facecolor="#f8fafc", edgecolor="#334155", linewidth=1.1, zorder=1))
    ax.add_patch(Wedge((0.99, 0.0), 0.14, -90, 90, facecolor="#f8fafc", edgecolor="#334155", linewidth=1.1, zorder=1))

    if len(pts) >= 3:
        grid_n = 160
        gx = np.linspace(-1.02, 1.02, grid_n)
        gy = np.linspace(-1.02, 1.02, grid_n)
        GX, GY = np.meshgrid(gx, gy)
        mask = (GX ** 2 + GY ** 2) <= 1.0

        pts_arr = np.asarray(pts, dtype=float)
        vals_arr = np.asarray(vals, dtype=float)
        rbf = RBFInterpolator(pts_arr, vals_arr, kernel="thin_plate_spline", smoothing=0.02)
        ZI = rbf(np.column_stack([GX.ravel(), GY.ravel()])).reshape(GX.shape)
        # Strictly clamp spline overshoot to active [vmin, vmax]
        ZI = np.clip(ZI, vmin, vmax)
        ZI[~mask] = np.nan

        im = ax.imshow(
            ZI,
            extent=[-1.02, 1.02, -1.02, 1.02],
            origin="lower",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            interpolation="bilinear",
            zorder=2,
        )
        try:
            levels = np.linspace(vmin, vmax, 8)[1:-1]
            ax.contour(GX, GY, ZI, levels=levels, colors="#0f172a", linewidths=0.45, alpha=0.35, zorder=3)
        except Exception:
            pass
    else:
        im = None
        ax.text(0, 0, "Insufficient\nchannels", ha="center", va="center", fontsize=8, color=config.REPORT_COLORS["slate"])

    head = Circle((0, 0), 1.0, facecolor="none", edgecolor="#334155", linewidth=1.4, zorder=4)
    ax.add_patch(head)

    for ch, (ex, ey) in _ELECTRODE_2D.items():
        if ch in values:
            ax.scatter([ex], [ey], s=14, color="#ffffff", edgecolor="#0f172a", linewidth=0.8, zorder=5)
            ax.text(ex, ey + 0.08, ch, ha="center", va="bottom", fontsize=5.2, color="#0f172a", zorder=6)
        else:
            ax.scatter([ex], [ey], s=8, color="none", edgecolor="#94a3b8", linewidth=0.6, linestyle="--", zorder=5)

    ax.set_xlim(-1.22, 1.22)
    ax.set_ylim(-1.12, 1.24)
    ax.set_title(title, fontsize=8.8, fontweight="bold", color=config.REPORT_COLORS["navy"], pad=5)
    if subtitle:
        ax.text(0, -1.16, subtitle, ha="center", va="top", fontsize=6.4, color=config.REPORT_COLORS["slate"])

    if im is not None:
        cbar = plt.colorbar(im, ax=ax, fraction=0.044, pad=0.03, shrink=0.78)
        cbar.set_ticks(list(ticks))
        cbar.set_ticklabels([f"{t:+.2f}" if vmin < 0 else f"{t:.2f}" for t in ticks])
        cbar.ax.tick_params(labelsize=6.0, colors=config.REPORT_COLORS["ink"])
        cbar.outline.set_edgecolor(config.REPORT_COLORS["hair"])


def _render_single_topomaps_png(map_values: dict | None) -> bytes:
    alpha_vals = _extract_ch_metric_dict(map_values, "rel_alpha")
    theta_vals = _extract_ch_metric_dict(map_values, "rel_theta")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), dpi=200)
    fig.patch.set_facecolor("white")
    a_lo, a_hi = config.TOPOMAP_ALPHA_RANGE
    t_lo, t_hi = config.TOPOMAP_THETA_RANGE
    _draw_scalp_ax(axes[0], alpha_vals, _ALPHA_CMAP, a_lo, a_hi, "Relative Alpha (8–13 Hz)", "1–40 Hz ratio", (a_lo, (a_lo + a_hi) / 2, a_hi))
    _draw_scalp_ax(axes[1], theta_vals, _THETA_CMAP, t_lo, t_hi, "Relative Theta (4–8 Hz)", "1–40 Hz ratio", (t_lo, (t_lo + t_hi) / 2, t_hi))
    fig.tight_layout(w_pad=2.0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _render_compare_topomaps_png(payload: dict) -> bytes:
    comp = payload.get("comparison") or payload
    mv = comp.get("map_values") or {}
    base_mv = mv.get("baseline") or {}
    post_mv = mv.get("post") or {}
    delta_mv = mv.get("delta") or {}
    n_common = len(comp.get("common_channels") or [])

    d_lim_a = float((comp.get("delta_limits") or config.COMPARE_DELTA_LIMITS).get("rel_alpha", 0.30))
    d_lim_t = float((comp.get("delta_limits") or config.COMPARE_DELTA_LIMITS).get("rel_theta", 0.25))
    a_lo, a_hi = config.TOPOMAP_ALPHA_RANGE
    t_lo, t_hi = config.TOPOMAP_THETA_RANGE

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.7), dpi=200)
    fig.patch.set_facecolor("white")

    # Row 0: Alpha
    _draw_scalp_ax(axes[0, 0], _extract_ch_metric_dict(base_mv, "rel_alpha"), _ALPHA_CMAP, a_lo, a_hi, "Alpha · Baseline", "1–40 Hz ratio", (a_lo, 0.40, a_hi))
    _draw_scalp_ax(axes[0, 1], _extract_ch_metric_dict(post_mv, "rel_alpha"), _ALPHA_CMAP, a_lo, a_hi, "Alpha · Post", "1–40 Hz ratio", (a_lo, 0.40, a_hi))
    _draw_scalp_ax(axes[0, 2], _extract_ch_metric_dict(delta_mv, "rel_alpha"), _DIFF_CMAP, -d_lim_a, d_lim_a, f"Alpha Δ (Post−Base)", f"{n_common}/19 common ch", (-d_lim_a, 0.0, d_lim_a))

    # Row 1: Theta
    _draw_scalp_ax(axes[1, 0], _extract_ch_metric_dict(base_mv, "rel_theta"), _THETA_CMAP, t_lo, t_hi, "Theta · Baseline", "1–40 Hz ratio", (t_lo, 0.25, t_hi))
    _draw_scalp_ax(axes[1, 1], _extract_ch_metric_dict(post_mv, "rel_theta"), _THETA_CMAP, t_lo, t_hi, "Theta · Post", "1–40 Hz ratio", (t_lo, 0.25, t_hi))
    _draw_scalp_ax(axes[1, 2], _extract_ch_metric_dict(delta_mv, "rel_theta"), _DIFF_CMAP, -d_lim_t, d_lim_t, f"Theta Δ (Post−Base)", f"{n_common}/19 common ch", (-d_lim_t, 0.0, d_lim_t))

    fig.tight_layout(w_pad=1.0, h_pad=1.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _shade_psd_bands(ax, lp_hz: float | None = None) -> None:
    for name, lo, hi, col, alpha in _PSD_BANDS:
        ax.axvspan(lo, hi, color=col, alpha=alpha, zorder=0)
        ax.text((lo + hi) / 2.0, 0.96, name, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.0, color=config.REPORT_COLORS["slate"])
    if isinstance(lp_hz, (int, float)) and 0 < float(lp_hz) < 40.0:
        ax.axvspan(float(lp_hz), 40.0, facecolor="#f6efe2", edgecolor="#b98a3e", alpha=0.55, hatch="///", linewidth=0.6, zorder=1)
        ax.text(39.4, 0.84, f"Pre-applied LP: {float(lp_hz):.1f} Hz", transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=6.0, fontweight="bold", color=config.REPORT_COLORS["brass_ink"])


def _render_single_psd_png(result: dict) -> bytes | None:
    psd = result.get("psd")
    if not isinstance(psd, dict) or not psd.get("freqs_hz"):
        return None
    freqs = np.asarray(psd["freqs_hz"], dtype=float)
    uv2_map = psd.get("power_uv2_hz") or {}
    if not uv2_map and isinstance(psd.get("channels"), dict):
        factor = 1.0 if "uV" in str(psd.get("units", "")) or "µV" in str(psd.get("units", "")) else 1e12
        uv2_map = {ch: [v * factor for v in arr] for ch, arr in psd["channels"].items()}
    if not uv2_map:
        return None

    show_chs = [c for c in ("F3", "F4", "O1", "O2") if c in uv2_map]
    if not show_chs:
        show_chs = list(uv2_map.keys())[:4]

    palette = ["#4A8774", "#1B2B44", "#B98A3E", "#9A5266"]
    fig, ax = plt.subplots(figsize=(7.0, 2.55), dpi=200)
    fig.patch.set_facecolor("white")
    lp_hz = psd.get("pre_applied_lp_hz")
    _shade_psd_bands(ax, lp_hz)

    mask = (freqs >= 1.0) & (freqs <= 40.0)
    for idx, ch in enumerate(show_chs):
        arr = np.asarray(uv2_map[ch], dtype=float)
        if arr.size == freqs.size:
            ax.plot(freqs[mask], arr[mask], label=ch, color=palette[idx % len(palette)], linewidth=1.4, zorder=3)

    paf = (result.get("measures") or {}).get("peak_alpha_frequency")
    if isinstance(paf, (int, float)) and 1.0 <= float(paf) <= 40.0:
        ax.axvline(float(paf), color=config.REPORT_COLORS["brass_ink"], linestyle="--", linewidth=1.1, zorder=4)
        ax.text(float(paf) + 0.35, 0.72, f"PAF {float(paf):.1f} Hz", transform=ax.get_xaxis_transform(), fontsize=6.2, fontweight="bold", color=config.REPORT_COLORS["brass_ink"])

    ax.set_xlim(1, 40)
    peak_y = max((float(np.nanmax(np.asarray(uv2_map[c], dtype=float)[mask])) for c in show_chs if np.asarray(uv2_map[c]).size == freqs.size), default=1.0)
    ax.set_ylim(0, max(1.0, peak_y * 1.18))
    ax.set_xlabel("Frequency (Hz)", fontsize=7.5, color=config.REPORT_COLORS["ink"])
    ax.set_ylabel("PSD (µV²/Hz)", fontsize=7.5, color=config.REPORT_COLORS["ink"])
    ax.tick_params(labelsize=6.8, colors=config.REPORT_COLORS["slate"])
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5, color=config.REPORT_COLORS["hair"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(config.REPORT_COLORS["hair"])
    ax.spines["bottom"].set_color(config.REPORT_COLORS["hair"])
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.88), fontsize=6.5, frameon=True, facecolor="white", edgecolor=config.REPORT_COLORS["hair"], ncol=len(show_chs))

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _render_compare_psd_png(payload: dict) -> bytes | None:
    comp = payload.get("comparison") or payload
    pc = comp.get("psd_comparison")
    if not isinstance(pc, dict) or not pc.get("freqs_hz") or not pc.get("channels"):
        return None
    freqs = np.asarray(pc["freqs_hz"], dtype=float)
    chs = pc["channels"]

    def _mean_pair(names):
        valid = [c for c in names if c in chs]
        if not valid:
            return None, None
        b = np.mean([np.asarray(chs[c]["baseline"], dtype=float) * 1e12 for c in valid], axis=0)
        p = np.mean([np.asarray(chs[c]["post"], dtype=float) * 1e12 for c in valid], axis=0)
        return b, p

    post_b, post_p = _mean_pair(["O1", "O2"])
    front_b, front_p = _mean_pair(["F3", "F4"])
    if post_b is None and front_b is None:
        first_ch = next(iter(chs))
        post_b = np.asarray(chs[first_ch]["baseline"], dtype=float) * 1e12
        post_p = np.asarray(chs[first_ch]["post"], dtype=float) * 1e12
        panel_label = f"{first_ch}"
    else:
        panel_label = "Posterior (O1/O2 mean)" if post_b is not None else "Frontal (F3/F4 mean)"
        if post_b is None:
            post_b, post_p = front_b, front_p

    base_lp = (payload.get("baseline") or {}).get("provenance", {}).get("pre_applied_lp_hz")
    post_lp = (payload.get("post") or {}).get("provenance", {}).get("pre_applied_lp_hz")
    lps = [float(x) for x in (base_lp, post_lp) if isinstance(x, (int, float)) and 0 < float(x) < 40.0]
    min_lp = min(lps) if lps else None

    fig, ax = plt.subplots(figsize=(7.0, 2.55), dpi=200)
    fig.patch.set_facecolor("white")
    _shade_psd_bands(ax, min_lp)

    mask = (freqs >= 1.0) & (freqs <= 40.0)
    ax.plot(freqs[mask], post_b[mask], label=f"Baseline · {panel_label}", color=config.REPORT_COLORS["slate"], linestyle="--", linewidth=1.4, zorder=3)
    ax.plot(freqs[mask], post_p[mask], label=f"Post · {panel_label}", color=config.REPORT_COLORS["pine"], linewidth=1.6, zorder=4)

    ax.set_xlim(1, 40)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Frequency (Hz)", fontsize=7.5, color=config.REPORT_COLORS["ink"])
    ax.set_ylabel("PSD (µV²/Hz)", fontsize=7.5, color=config.REPORT_COLORS["ink"])
    ax.tick_params(labelsize=6.8, colors=config.REPORT_COLORS["slate"])
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5, color=config.REPORT_COLORS["hair"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(config.REPORT_COLORS["hair"])
    ax.spines["bottom"].set_color(config.REPORT_COLORS["hair"])
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.88), fontsize=6.5, frameon=True, facecolor="white", edgecolor=config.REPORT_COLORS["hair"])

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _render_timeline_trends_png(visits: list[dict]) -> bytes:
    xs = list(range(len(visits)))
    x_labels = [str(v.get("visit_label") or f"V{v.get('visit_index', i)}")[:10] for i, v in enumerate(visits)]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.1), dpi=200)
    fig.patch.set_facecolor("white")
    flat_axes = axes.ravel()

    for ax, (key, title, _, unit) in zip(flat_axes, _BIOMARKER_META):
        ys = []
        valid_x = []
        valid_y = []
        flag_x = []
        flag_y = []
        for i, v in enumerate(visits):
            m = v.get("measures") or (v.get("summary_json") or {}).get("measures") or {}
            val = m.get(key)
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                ys.append(float(val))
                valid_x.append(i)
                valid_y.append(float(val))
                is_flagged = (v.get("simultaneous_clean_epochs") or 999) < config.COMPARE_LOW_CLEAN_EPOCHS or bool(v.get("drift_flags"))
                if is_flagged:
                    flag_x.append(i)
                    flag_y.append(float(val))
        if valid_x:
            ax.plot(valid_x, valid_y, color=config.REPORT_COLORS["pine"], linewidth=1.3, zorder=2)
            ax.scatter(valid_x, valid_y, s=16, color=config.REPORT_COLORS["pine"], zorder=3)
            if flag_x:
                ax.scatter(flag_x, flag_y, s=26, facecolor="white", edgecolor=config.REPORT_COLORS["brass"], linewidth=1.2, zorder=4)
        ax.set_title(title, fontsize=7.6, fontweight="bold", color=config.REPORT_COLORS["navy"])
        ax.set_xticks(xs[:: max(1, len(xs) // 5)])
        ax.set_xticklabels([x_labels[j] for j in xs[:: max(1, len(xs) // 5)]], fontsize=5.8, rotation=20, ha="right")
        ax.tick_params(axis="y", labelsize=6.0, colors=config.REPORT_COLORS["slate"])
        ax.grid(True, axis="y", linestyle=":", linewidth=0.5, color=config.REPORT_COLORS["hair"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if unit:
            ax.set_ylabel(unit.strip(), fontsize=6.0, color=config.REPORT_COLORS["slate"])

    flat_axes[5].axis("off")
    flat_axes[5].text(0.05, 0.55, "Legend:\n● Valid visit\n○ Flagged / low-QC or\n   protocol-drift visit", fontsize=6.8, color=config.REPORT_COLORS["ink"], va="center")
    fig.tight_layout(h_pad=1.3, w_pad=1.0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _qc_warning_pills(result: dict, styles: dict[str, ParagraphStyle]) -> Table | None:
    warnings = list(result.get("warnings") or [])
    qc_global = (result.get("qc") or {}).get("global") or {}
    prov = result.get("provenance") or {}
    tags: list[tuple[str, str]] = []
    if qc_global.get("car_applied") is False:
        tags.append(("CAR Skipped", "brass"))
    if qc_global.get("interpolated_channels"):
        tags.append((f"Interpolated: {', '.join(qc_global['interpolated_channels'])}", "brass"))
    if qc_global.get("omitted_channels"):
        tags.append((f"Partial Montage ({len(prov.get('channels_present') or [])}/19)", "brass"))
    if prov.get("metadata_mains_hz") is not None and prov.get("detected_mains_hz") is not None:
        if abs(float(prov["metadata_mains_hz"]) - float(prov["detected_mains_hz"])) >= 5:
            tags.append((f"Mains Mismatch (meta {prov['metadata_mains_hz']} vs det {prov['detected_mains_hz']} Hz)", "brass"))
    for w in warnings:
        if re.search(r"LP\s*[:=]\s*([0-2]?\d|3\d)", str(w), re.IGNORECASE):
            tags.append(("Pre-applied LP < 40 Hz", "brass"))
            break
    if (qc_global.get("simultaneous_clean_epochs") or 999) < config.COMPARE_LOW_CLEAN_EPOCHS:
        tags.append((f"Low Clean Epochs ({qc_global.get('simultaneous_clean_epochs')})", "rose"))

    if not tags:
        tags.append(("All QC checks within prototype bounds", "mint"))

    row_cells = []
    for txt, tone in tags[:5]:
        bg_hex = config.REPORT_COLORS[f"{tone}_tint" if tone != "mint" else "mint"]
        fg_hex = config.REPORT_COLORS["pine_ink" if tone == "mint" else f"{tone}_ink"]
        row_cells.append(
            Paragraph(
                f"<font name='{_FONT_SANS_BOLD}' size='6.4' color='{fg_hex}'>{_safe_text(txt)}</font>",
                styles["body_sm"],
            )
        )
    col_w = _CONTENT_W / len(row_cells)
    tbl = Table([row_cells], colWidths=[col_w] * len(row_cells))
    t_style = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("BOX", (0, 0), (-1, -1), 0.4, _C["hair"]),
    ]
    for i, (_, tone) in enumerate(tags[:5]):
        bg = _C["mint"] if tone == "mint" else _C[f"{tone}_tint"]
        t_style.append(("BACKGROUND", (i, 0), (i, 0), bg))
    tbl.setStyle(TableStyle(t_style))
    return tbl


def _qc_channel_table(result: dict, styles: dict[str, ParagraphStyle]) -> Table:
    per_ch = (result.get("qc") or {}).get("per_channel") or []
    headers = ["CHANNEL", "STATUS", "BAD %", "CLEAN / TOTAL", "STD (µV)", "MAX |µV|", "FLATLINE"]
    rows = [[Paragraph(h, styles["th"]) for h in headers]]
    t_style = [
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, _C["pine"]),
        ("TOPPADDING", (0, 0), (-1, -1), 1.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, 1), (-1, -1), 0.45, _C["hair"]),
    ]
    for idx, ch_row in enumerate(per_ch, start=1):
        status = str(ch_row.get("status") or "clean")
        if status == "clean":
            bg, fg = config.REPORT_COLORS["mint"], config.REPORT_COLORS["pine_ink"]
        elif status in ("interpolated", "omitted"):
            bg, fg = config.REPORT_COLORS["brass_tint"], config.REPORT_COLORS["brass_ink"]
        else:
            bg, fg = config.REPORT_COLORS["rose_tint"], config.REPORT_COLORS["rose_ink"]
        rows.append(
            [
                Paragraph(f"<b>{_safe_text(ch_row.get('channel'))}</b>", styles["body_sm"]),
                Paragraph(f"<font name='{_FONT_SANS_BOLD}' size='6.2' color='{fg}'>{_safe_text(status)}</font>", styles["body_sm"]),
                Paragraph(_fmt_num(ch_row.get("bad_segment_pct"), 1, "%") if ch_row.get("bad_segment_pct") is not None else "—", styles["body_sm"]),
                Paragraph(f"{ch_row.get('clean_epochs', 0)} / {ch_row.get('total_epochs', 0)}", styles["body_sm"]),
                Paragraph(_fmt_num(ch_row.get("std_uv"), 2) if ch_row.get("std_uv") is not None else "—", styles["body_sm"]),
                Paragraph(_fmt_num(ch_row.get("max_abs_uv"), 2) if ch_row.get("max_abs_uv") is not None else "—", styles["body_sm"]),
                Paragraph("yes" if ch_row.get("flatline_flag") else "no", styles["body_sm"]),
            ]
        )
        t_style.append(("BACKGROUND", (1, idx), (1, idx), colors.HexColor(bg)))
        if status in ("bad_high_noise", "flatline"):
            t_style.append(("BACKGROUND", (0, idx), (-1, idx), _C["rose_tint"]))
        elif status == "interpolated":
            t_style.append(("BACKGROUND", (0, idx), (-1, idx), _C["brass_tint"]))

    col_w = [18 * mm, 28 * mm, 18 * mm, 26 * mm, 22 * mm, 22 * mm, _CONTENT_W - 134 * mm]
    tbl = Table(rows, colWidths=col_w, repeatRows=1)
    tbl.setStyle(TableStyle(t_style))
    return tbl


def _provenance_table(prov: dict, styles: dict[str, ParagraphStyle]) -> Table:
    keys = (
        "pipeline_version",
        "timestamp_utc",
        "filename",
        "format",
        "sample_rate_hz",
        "original_filter_settings",
        "bandpass_hz",
        "notch_mode",
        "metadata_mains_hz",
        "detected_mains_hz",
        "applied_notch_hz",
        "mains_snr_50_60",
        "reference_method",
        "car_applied",
        "epoch_length_s",
        "rejection_ptp_uv",
        "trimmed_startup_s",
        "artifact_repair_method",
        "ica_removed_components",
        "channels_present",
        "channels_missing",
    )

    def _fmt_prov(v: Any) -> str:
        if v is None:
            return "—"
        if isinstance(v, list):
            return ", ".join(str(x) for x in v) if v else "none"
        if isinstance(v, dict):
            return ", ".join(f"{k}:{val}" for k, val in v.items())
        return str(v)

    rows = []
    for i in range(0, len(keys), 2):
        k1 = keys[i]
        v1 = _fmt_prov(prov.get(k1))
        if i + 1 < len(keys):
            k2 = keys[i + 1]
            v2 = _fmt_prov(prov.get(k2))
        else:
            k2, v2 = "", ""
        rows.append([
            Paragraph(f"<b>{_safe_text(k1)}</b>", styles["th"]),
            Paragraph(_safe_text(v1), styles["body_sm"]),
            Paragraph(f"<b>{_safe_text(k2)}</b>" if k2 else "", styles["th"]),
            Paragraph(_safe_text(v2) if k2 else "", styles["body_sm"]),
        ])

    cw = _CONTENT_W
    tbl = Table(rows, colWidths=[cw * 0.22, cw * 0.28, cw * 0.22, cw * 0.28])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, _C["hair"]),
                ("BOX", (0, 0), (-1, -1), 0.5, _C["hair"]),
                ("TOPPADDING", (0, 0), (-1, -1), 1.8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return tbl


def _render_doc(story: list, *, report_title: str, record_label: str, report_id: str, report_date_ist: str, logo_path: Path | None) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=_MARGIN_X,
        rightMargin=_MARGIN_X,
        topMargin=_MARGIN_TOP,
        bottomMargin=_MARGIN_BOTTOM,
        title=report_title,
        author=config.REPORT_ORG_NAME,
    )
    doc.topMargin = 38 * mm  # breathing room on page 1 under full-size letterhead
    canvas_cls = _make_numbered_canvas(
        report_title=report_title,
        record_label=record_label,
        report_id=report_id,
        report_date_ist=report_date_ist,
        logo_path=logo_path,
    )
    doc.build(story, canvasmaker=canvas_cls)
    return buf.getvalue()


def build_single_scan_pdf(result: dict, *, logo_path: str | Path | None = None, report_id: str | None = None) -> bytes:
    styles = _build_styles()
    resolved_logo = _resolve_logo_path(logo_path)
    rid = report_id or f"RPT-{uuid.uuid4().hex[:8].upper()}"
    date_ist = _ist_now_str()
    prov = result.get("provenance") or {}
    qc_global = (result.get("qc") or {}).get("global") or {}
    filename = prov.get("filename") or result.get("recording_id") or "EEG Recording"
    ch_present = len(prov.get("channels_present") or result.get("map_values") or [])
    clean_ep = qc_global.get("simultaneous_clean_epochs")
    total_ep = qc_global.get("total_epochs")
    clean_pct = qc_global.get("clean_epoch_pct")
    ep_str = f"{clean_ep}/{total_ep} ({clean_pct}%)" if clean_ep is not None and total_ep is not None else f"{result.get('quality_pct', 'n/a')}%"

    story: list = [
        Paragraph("QEEG ANALYSIS REPORT", styles["eyebrow"]),
        Paragraph("Quantitative EEG Spectral Report", styles["title"]),
        Paragraph(f"Single Scan  ·  {result.get('condition', 'EC')}  ·  1–40 Hz Descriptive Biomarkers", styles["subtitle"]),
        _metadata_panel(
            [
                ("Recording / File", str(filename)),
                ("De-identified ID / Visit", f"{result.get('recording_id') or 'unassigned'} / {result.get('visit', 'baseline')}"),
                ("Condition", str(result.get("condition", "EC"))),
                ("Sample Rate", f"{prov.get('sample_rate_hz', '—')} Hz"),
                ("Channels Present", f"{ch_present} / 19"),
                ("Clean Epochs", ep_str),
                ("Report Date (IST)", date_ist),
                ("Report ID", rid),
            ],
            styles,
        ),
        Spacer(1, 3.5 * mm),
        _disclaimer_callout(styles),
        Spacer(1, 2.5 * mm),
        _section_heading("01", "Signal Quality & Warnings", styles),
        Spacer(1, 2 * mm),
        _qc_warning_pills(result, styles),
        Spacer(1, 2.5 * mm),
        _qc_channel_table(result, styles),
        Spacer(1, 3 * mm),
        _section_heading("02", "Descriptive Spectral Biomarkers", styles),
        Spacer(1, 2 * mm),
    ]

    measures = result.get("measures") or {}
    bm_rows = [[Paragraph(h.upper(), styles["th"]) for h in ("Biomarker", "Definition", "Value", "Reference Status")]]
    for key, label, desc, unit in _BIOMARKER_META:
        bm_rows.append([
            Paragraph(f"<b>{_safe_text(label)}</b>", styles["body"]),
            Paragraph(_safe_text(desc), styles["body_sm"]),
            Paragraph(f"<b>{_fmt_num(measures.get(key), 4, unit)}</b>", styles["body"]),
            Paragraph(_safe_text(result.get("reference_status") or "Reference being built"), styles["body_sm"]),
        ])
    story.append(Spacer(1, 2.5 * mm))
    bm_tbl = Table(bm_rows, colWidths=[46 * mm, 46 * mm, 32 * mm, _CONTENT_W - 124 * mm])
    bm_tbl.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, _C["pine"]),
        ("LINEBELOW", (0, 1), (-1, -1), 0.45, _C["hair"]),
        ("TOPPADDING", (0, 0), (-1, -1), 2.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    # Replace the last heading+spacer with KeepTogether so Section 02 stays intact on Page 1
    sec2_spacer = story.pop()
    sec2_sp2 = story.pop()
    sec2_head = story.pop()
    story.append(KeepTogether([sec2_head, sec2_sp2, bm_tbl]))
    story.append(PageBreak())

    story.append(_section_heading("03", "Topographic Scalp Maps", styles))
    story.append(Spacer(1, 1.5 * mm))
    topo_png = _render_single_topomaps_png(result.get("map_values"))
    story.append(RLImage(io.BytesIO(topo_png), width=_CONTENT_W, height=58 * mm, kind="proportional"))
    story.append(Spacer(1, 1.5 * mm))

    story.append(_section_heading("04", "Power Spectral Density (1–40 Hz)", styles))
    story.append(Spacer(1, 1.2 * mm))
    psd_png = _render_single_psd_png(result)
    if psd_png:
        story.append(RLImage(io.BytesIO(psd_png), width=_CONTENT_W, height=48 * mm, kind="proportional"))
    else:
        story.append(Paragraph("PSD arrays are not present in this result payload.", styles["body"]))
    story.append(Spacer(1, 2 * mm))

    story.append(_section_heading("05", "Analysis Provenance & Pipeline Recipe", styles))
    story.append(Spacer(1, 1.5 * mm))
    story.append(_provenance_table(prov, styles))
    story.extend(_closing_clinic_card(styles))

    return _render_doc(
        story,
        report_title="Quantitative EEG Spectral Report",
        record_label=str(filename),
        report_id=rid,
        report_date_ist=date_ist,
        logo_path=resolved_logo,
    )


def build_compare_pdf(payload: dict, *, logo_path: str | Path | None = None, report_id: str | None = None) -> bytes:
    styles = _build_styles()
    resolved_logo = _resolve_logo_path(logo_path)
    rid = report_id or f"CMP-{uuid.uuid4().hex[:8].upper()}"
    date_ist = _ist_now_str()
    comp = payload.get("comparison") or payload
    b_sum = comp.get("baseline_summary") or {}
    p_sum = comp.get("post_summary") or {}
    b_name = b_sum.get("filename") or b_sum.get("recording_id") or "Baseline"
    p_name = p_sum.get("filename") or p_sum.get("recording_id") or "Post"
    common_n = len(comp.get("common_channels") or [])

    story: list = [
        Paragraph("QEEG ANALYSIS REPORT", styles["eyebrow"]),
        Paragraph("Within-Subject qEEG Comparison Report", styles["title"]),
        Paragraph(f"Post − Baseline  ·  {common_n}/19 Common Channels  ·  1–40 Hz Descriptive Biomarkers", styles["subtitle"]),
        _metadata_panel(
            [
                ("Baseline File", str(b_name)),
                ("Post File", str(p_name)),
                ("Conditions", f"{b_sum.get('condition', 'EC')} → {p_sum.get('condition', 'EC')}"),
                ("Common Channels", f"{common_n} / 19"),
                ("Baseline Clean Ep.", str(b_sum.get("clean_epochs", "—"))),
                ("Post Clean Ep.", str(p_sum.get("clean_epochs", "—"))),
                ("Report Date (IST)", date_ist),
                ("Report ID", rid),
            ],
            styles,
        ),
        Spacer(1, 3.5 * mm),
        _disclaimer_callout(styles),
        Spacer(1, 2.5 * mm),
        _section_heading("01", "Comparability Warnings", styles),
        Spacer(1, 2 * mm),
    ]

    warns = list(comp.get("comparability_warnings") or [])
    if warns:
        w_rows = [[Paragraph(f"•  {_safe_text(w)}", styles["body_sm"])] for w in warns]
        w_tbl = Table(w_rows, colWidths=[_CONTENT_W])
        w_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), _C["brass_tint"]),
            ("LINEBEFORE", (0, 0), (0, -1), 2.0, _C["brass"]),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(w_tbl)
    else:
        story.append(Paragraph("No comparability mismatches detected across Baseline and Post.", styles["body"]))

    story.append(Spacer(1, 3 * mm))
    story.append(_section_heading("02", "Biomarker Comparison (Post − Baseline)", styles))
    story.append(Spacer(1, 2 * mm))
    bms = comp.get("biomarkers") or {}
    rows = [[Paragraph(h.upper(), styles["th"]) for h in ("Biomarker", "Baseline", "Post", "Delta", "% Change", "Descriptive Hint")]]
    for key, label, _, unit in _BIOMARKER_META:
        entry = bms.get(key) or {}
        d_val = entry.get("abs_delta")
        d_str = f"{d_val:+.4f}{unit}" if isinstance(d_val, (int, float)) else "n/a"
        pct = entry.get("pct_change")
        pct_str = f"{pct:+.1f}%" if isinstance(pct, (int, float)) else "n/a"
        rows.append([
            Paragraph(f"<b>{_safe_text(label)}</b>", styles["body_sm"]),
            Paragraph(_fmt_num(entry.get("baseline"), 4, unit), styles["body_sm"]),
            Paragraph(_fmt_num(entry.get("post"), 4, unit), styles["body_sm"]),
            Paragraph(f"<b>{_safe_text(d_str)}</b>", styles["body_sm"]),
            Paragraph(_safe_text(pct_str), styles["body_sm"]),
            Paragraph(_safe_text(entry.get("direction") or "—"), styles["body_sm"]),
        ])
    tbl = Table(rows, colWidths=[37 * mm, 21 * mm, 21 * mm, 23 * mm, 19 * mm, _CONTENT_W - 121 * mm])
    tbl.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), 1.0, _C["pine"]),
        ("LINEBELOW", (0, 1), (-1, -1), 0.4, _C["hair"]),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 3 * mm))

    story.append(_section_heading("03", "Topographic Scalp Maps (Baseline | Post | Delta)", styles))
    story.append(Spacer(1, 2 * mm))
    topo_png = _render_compare_topomaps_png(payload)
    story.append(RLImage(io.BytesIO(topo_png), width=_CONTENT_W, height=106 * mm, kind="proportional"))
    story.append(Spacer(1, 3 * mm))

    story.append(_section_heading("04", "Overlaid Power Spectral Density (1–40 Hz)", styles))
    story.append(Spacer(1, 2 * mm))
    psd_png = _render_compare_psd_png(payload)
    if psd_png:
        story.append(RLImage(io.BytesIO(psd_png), width=_CONTENT_W, height=58 * mm, kind="proportional"))
    else:
        story.append(Paragraph("Aligned PSD comparison data is not present in one or both inputs.", styles["body"]))
    story.append(Spacer(1, 3 * mm))

    story.append(_section_heading("05", "Analysis Provenance", styles))
    story.append(Spacer(1, 2 * mm))
    p_prov = (payload.get("post") or {}).get("provenance") or (payload.get("baseline") or {}).get("provenance") or {"pipeline_version": comp.get("pipeline_version")}
    story.append(_provenance_table(p_prov, styles))
    story.extend(_closing_clinic_card(styles))

    return _render_doc(
        story,
        report_title="Within-Subject qEEG Comparison Report",
        record_label=f"{b_name} vs {p_name}",
        report_id=rid,
        report_date_ist=date_ist,
        logo_path=resolved_logo,
    )


def build_timeline_pdf(patient: dict, visits: list[dict], *, logo_path: str | Path | None = None, report_id: str | None = None) -> bytes:
    styles = _build_styles()
    resolved_logo = _resolve_logo_path(logo_path)
    rid = report_id or f"TL-{uuid.uuid4().hex[:8].upper()}"
    date_ist = _ist_now_str()
    pid = patient.get("patient_id") or "ANV-PATIENT"

    story: list = [
        Paragraph("QEEG ANALYSIS REPORT", styles["eyebrow"]),
        Paragraph("Longitudinal qEEG Timeline Summary", styles["title"]),
        Paragraph(f"De-identified ID: {pid}  ·  {len(visits)} Recorded Visit(s)  ·  Descriptive Trends Only", styles["subtitle"]),
        _metadata_panel(
            [
                ("De-identified ID", str(pid)),
                ("Total Visits", str(len(visits))),
                ("Pipeline Version", config.PIPELINE_VERSION),
                ("Report Date (IST)", date_ist),
                ("First Visit", str((visits[0].get("recorded_at") or visits[0].get("visit_label") or "V0") if visits else "—")),
                ("Latest Visit", str((visits[-1].get("recorded_at") or visits[-1].get("visit_label") or "—") if visits else "—")),
                ("Storage Mode", "Local de-identified summary"),
                ("Report ID", rid),
            ],
            styles,
        ),
        Spacer(1, 3.5 * mm),
        _disclaimer_callout(styles),
        Spacer(1, 2.5 * mm),
        _section_heading("01", "Biomarker Trends Across Visits", styles),
        Spacer(1, 2 * mm),
    ]
    if visits:
        trend_png = _render_timeline_trends_png(visits)
        story.append(RLImage(io.BytesIO(trend_png), width=_CONTENT_W, height=96 * mm, kind="proportional"))
    else:
        story.append(Paragraph("No visits recorded for this de-identified ID.", styles["body"]))

    story.append(Spacer(1, 3 * mm))
    story.append(_section_heading("02", "Ordered Visits Summary", styles))
    story.append(Spacer(1, 2 * mm))
    headers = ["#", "Label", "Date", "Cond", "Ch", "Clean Ep", "Alpha", "TAR", "FAA", "PAF"]
    rows = [[Paragraph(h.upper(), styles["th"]) for h in headers]]
    for v in visits:
        m = v.get("measures") or (v.get("summary_json") or {}).get("measures") or {}
        rows.append([
            Paragraph(str(v.get("visit_index", "")), styles["body_sm"]),
            Paragraph(_safe_text(v.get("visit_label") or "—"), styles["body_sm"]),
            Paragraph(_safe_text(str(v.get("recorded_at") or "—")[:10]), styles["body_sm"]),
            Paragraph(_safe_text(v.get("condition") or "—"), styles["body_sm"]),
            Paragraph(str(v.get("channel_count") or "—"), styles["body_sm"]),
            Paragraph(str(v.get("simultaneous_clean_epochs") if v.get("simultaneous_clean_epochs") is not None else "—"), styles["body_sm"]),
            Paragraph(_fmt_num(m.get("alpha_power"), 3), styles["body_sm"]),
            Paragraph(_fmt_num(m.get("theta_alpha_ratio"), 3), styles["body_sm"]),
            Paragraph(_fmt_num(m.get("frontal_alpha_asymmetry"), 3), styles["body_sm"]),
            Paragraph(_fmt_num(m.get("peak_alpha_frequency"), 1), styles["body_sm"]),
        ])
    col_w = [8 * mm, 29 * mm, 21 * mm, 13 * mm, 10 * mm, 17 * mm, 19 * mm, 19 * mm, 19 * mm, _CONTENT_W - 155 * mm]
    tbl = Table(rows, colWidths=col_w, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), 1.0, _C["pine"]),
        ("LINEBELOW", (0, 1), (-1, -1), 0.4, _C["hair"]),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(tbl)
    story.extend(_closing_clinic_card(styles))

    return _render_doc(
        story,
        report_title="Longitudinal qEEG Timeline Summary",
        record_label=str(pid),
        report_id=rid,
        report_date_ist=date_ist,
        logo_path=resolved_logo,
    )


def generate_report_pdf(mode: str, payload: dict, *, logo_path: str | Path | None = None, report_id: str | None = None) -> bytes:
    norm = (mode or "single").strip().lower()
    if norm == "compare":
        return build_compare_pdf(payload, logo_path=logo_path, report_id=report_id)
    if norm == "timeline":
        return build_timeline_pdf(
            payload.get("patient") or {"patient_id": payload.get("patient_id", "ANV-PATIENT")},
            list(payload.get("visits") or []),
            logo_path=logo_path,
            report_id=report_id,
        )
    inner = payload.get("result") if isinstance(payload.get("result"), dict) else payload
    return build_single_scan_pdf(inner, logo_path=logo_path, report_id=report_id)
