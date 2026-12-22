from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .config import StrategyConfig

NAVY = colors.HexColor("#0F2537")
SLATE = colors.HexColor("#334E68")
ACCENT = colors.HexColor("#1D6FA5")
GREEN = colors.HexColor("#1B7F4C")
RED = colors.HexColor("#C0392B")
AMBER = colors.HexColor("#B9770E")
LIGHT_BG = colors.HexColor("#F4F7FA")
BORDER = colors.HexColor("#D5DFE8")
MUTED = colors.HexColor("#627D98")

CONTENT_WIDTH = A4[0] - 72  # 36pt left & right margins (~523pt)


def _fmt_pct(val: float | None, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    if signed:
        return f"{val * 100:+.2f}%"
    return f"{val * 100:.2f}%"


def _fmt_num(val: float | None, decimals: int = 2, suffix: str = "", signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and np.isinf(val)):
        return "Inf"
    if isinstance(val, float) and np.isnan(val):
        return "N/A"
    if signed:
        return f"{val:+.{decimals}f}{suffix}"
    return f"{val:.{decimals}f}{suffix}"


def _build_insights(metrics: dict, config: StrategyConfig) -> list[str]:
    """Generate concrete, data-driven strategy improvement diagnostics."""

    insights: list[str] = []
    n = metrics.get("trades", 0)
    if n == 0:
        insights.append(
            "No trades were triggered under the current parameters. Try lowering --rvol, "
            "shortening --lookback, or testing --no-vwap on a multi-session dataset."
        )
        return insights

    if n < 30:
        insights.append(
            f"Sample size is small ({n} trade{'s' if n != 1 else ''}). Treat metrics as a "
            "pipeline/setup sanity check only; expand across 30+ trades and multiple sessions "
            "with a strict out-of-sample holdout before locking parameters."
        )

    tp1_rate = metrics.get("tp1_hit_rate", 0.0)
    win_rate = metrics.get("win_rate", 0.0)
    stop_rate = metrics.get("stop_rate", 0.0)
    shakeout_cnt = metrics.get("stopped_then_tp1_count", 0)
    shakeout_rate = metrics.get("stopped_then_tp1_rate", 0.0)
    capture_eff = metrics.get("capture_efficiency", 0.0)
    avg_mfe_r = metrics.get("avg_mfe_r", 0.0)
    avg_mae_r = metrics.get("avg_mae_r", 0.0)
    cost_drag = metrics.get("cost_drag_total", 0.0)
    total_gross = metrics.get("total_gross_return", 0.0)

    if shakeout_cnt > 0:
        insights.append(
            f"Stop-loss shakeout alert: {shakeout_cnt} stopped-out trade(s) "
            f"({shakeout_rate * 100:.1f}% of SL exits) went on to reach TP1 later in the same session. "
            f"Test widening --sl-buffer above {config.sl_buffer_pct * 100:.2f}% (e.g. 0.05%-0.15%)."
        )
    elif stop_rate > 0.45:
        insights.append(
            f"High initial stop-out rate ({stop_rate * 100:.1f}%). Consider tightening entry quality "
            "(higher --rvol or --breakout-buffer) or testing a slightly wider --sl-buffer."
        )

    if avg_mfe_r > 0 and capture_eff < 0.45:
        insights.append(
            f"Low profit capture efficiency ({capture_eff * 100:.1f}% of avg MFE {avg_mfe_r:.2f}R). "
            f"Trades move favorably before giving back gains; test tuning --tp1-partial "
            f"(currently {config.tp1_partial_pct * 100:.0f}%) or trailing EMA period (--trail-ema)."
        )
    elif avg_mfe_r > config.tp1_rr * 1.3 and config.tp1_partial_pct >= 0.5:
        insights.append(
            f"Strong runner extension (avg MFE {avg_mfe_r:.2f}R vs TP1 {config.tp1_rr:.1f}R). "
            f"Compare lower --tp1-partial (e.g. 0.0 or 0.25) so more size rides the EMA{config.trail_ema_period} trend."
        )

    if abs(avg_mae_r) < 0.35 and win_rate >= 0.5:
        insights.append(
            f"Clean entries with shallow drawdown (avg MAE {avg_mae_r:.2f}R). "
            f"Current candle-low SL ({config.sl_buffer_pct * 100:.2f}% buffer) is well-aligned with breakout momentum."
        )

    if tp1_rate >= 0.5:
        insights.append(
            f"Strong TP1 (1:{config.tp1_rr:g}) hit rate at {tp1_rate * 100:.1f}% "
            f"(net win rate {win_rate * 100:.1f}%). Compare --be-after-tp1 to see if locking "
            "breakeven on the runner improves risk-adjusted return without cutting trends early."
        )
    else:
        insights.append(
            f"TP1 (1:{config.tp1_rr:g}) accuracy is {tp1_rate * 100:.1f}%. Consider sweeping "
            "--tp1-rr (e.g. 1.5, 2.0, 2.5) and filtering weak time windows or lower RVOL tiers."
        )

    if total_gross > 0 and cost_drag / total_gross > 0.25:
        insights.append(
            f"Transaction cost drag is material ({cost_drag * 100:.2f}% vs gross {total_gross * 100:.2f}%). "
            "Focus on higher-RVOL, higher-expectancy setups to reduce turnover."
        )

    windows = metrics.get("by_session_window", [])
    if len(windows) >= 2:
        best_w = max(windows, key=lambda r: r["avg_net_return"])
        worst_w = min(windows, key=lambda r: r["avg_net_return"])
        insights.append(
            f"Session timing edge: strongest window is {best_w['bucket']} "
            f"(avg {_fmt_pct(best_w['avg_net_return'], True)}, win {best_w['win_rate'] * 100:.0f}%, n={best_w['trades']}); "
            f"weakest is {worst_w['bucket']} (avg {_fmt_pct(worst_w['avg_net_return'], True)}, n={worst_w['trades']})."
        )

    rvols = metrics.get("by_rvol_bucket", [])
    if len(rvols) >= 2:
        best_r = max(rvols, key=lambda r: r["avg_net_return"])
        insights.append(
            f"RVOL tier edge: {best_r['bucket']} performed best "
            f"(avg {_fmt_pct(best_r['avg_net_return'], True)}, TP1 {best_r['tp1_hit_rate'] * 100:.0f}%, n={best_r['trades']})."
        )

    years = metrics.get("by_year", [])
    if len(years) >= 2:
        pos_years = sum(1 for y in years if y["total_net_return"] > 0)
        best_y = max(years, key=lambda r: r["total_net_return"])
        worst_y = min(years, key=lambda r: r["total_net_return"])
        insights.append(
            f"Multi-year consistency: {pos_years}/{len(years)} calendar years were net profitable "
            f"(best: {best_y['bucket']} {_fmt_pct(best_y['total_net_return'], True)}, n={best_y['trades']}; "
            f"weakest: {worst_y['bucket']} {_fmt_pct(worst_y['total_net_return'], True)}, n={worst_y['trades']})."
        )

    return insights


def _make_equity_and_returns_chart(trades_df: pd.DataFrame) -> io.BytesIO:
    """Create a 2-panel chart: cumulative equity curve + per-trade Net Return / Net R bars."""

    df = trades_df.sort_values("entry_time").reset_index(drop=True)
    x = np.arange(1, len(df) + 1)
    use_additive = len(df) > 40
    if use_additive:
        cum_net = df["net_return"].cumsum() * 100.0
        cum_gross = df["gross_return"].cumsum() * 100.0
        eq_title = "Cumulative Return Curve — Fixed Notional (Net vs Gross)"
    else:
        cum_net = ((1.0 + df["net_return"]).cumprod() - 1.0) * 100.0
        cum_gross = ((1.0 + df["gross_return"]).cumprod() - 1.0) * 100.0
        eq_title = "Compounded Equity Curve (Net vs Gross)"
    net_pct = df["net_return"] * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.1), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel 1: Cumulative Equity Curve
    x_eq = np.concatenate(([0], x))
    y_net = np.concatenate(([0.0], cum_net.to_numpy()))
    y_gross = np.concatenate(([0.0], cum_gross.to_numpy()))
    ax1.plot(x_eq, y_gross, linestyle="--", color="#7B8FA1", linewidth=1.3, label="Gross Cumulative %")
    marker_style = "o" if len(df) <= 35 else None
    ax1.plot(x_eq, y_net, color="#1D6FA5", marker=marker_style, markersize=3.5, linewidth=1.9, label="Net Cumulative %")
    ax1.fill_between(x_eq, 0, y_net, where=(y_net >= 0), color="#1B7F4C", alpha=0.12)
    ax1.fill_between(x_eq, 0, y_net, where=(y_net < 0), color="#C0392B", alpha=0.12)
    ax1.axhline(0, color="#627D98", linewidth=0.8)
    ax1.set_title(eq_title, fontsize=9.2, fontweight="bold", color="#0F2537", pad=8)
    ax1.set_xlabel("Trade #", fontsize=8, color="#334E68")
    ax1.set_ylabel("Cumulative Return (%)", fontsize=8, color="#334E68")
    if len(df) <= 12:
        ax1.set_xticks(x_eq)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=7.5, frameon=True, loc="best")
    ax1.tick_params(labelsize=7.5)

    # Panel 2: Per-Trade Net Return (%) — bar chart for <=25 trades, histogram for larger multi-year runs
    if len(df) <= 25:
        bar_colors = ["#1B7F4C" if v > 0 else "#C0392B" for v in net_pct]
        bar_w = 0.45 if len(df) <= 3 else 0.6
        ax2.bar(x, net_pct, color=bar_colors, width=bar_w, edgecolor="#0F2537", linewidth=0.4)
        ax2.axhline(0, color="#627D98", linewidth=0.8)
        ax2.set_title("Per-Trade Net Return (%)", fontsize=9.5, fontweight="bold", color="#0F2537", pad=8)
        ax2.set_xlabel("Trade #", fontsize=8, color="#334E68")
        ax2.set_ylabel("Net Return (%)", fontsize=8, color="#334E68")
        if len(df) <= 12:
            ax2.set_xticks(x)
        y_min = min(0.0, float(net_pct.min()))
        y_max = max(0.0, float(net_pct.max()))
        span = max(abs(y_max - y_min), 1.0)
        ax2.set_ylim(y_min - (0.24 * span if y_min < 0 else 0.05 * span), y_max + 0.28 * span)
        ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
        ax2.tick_params(labelsize=7.5)
        if len(df) <= 15:
            for xi, val, r_val in zip(x, net_pct, df["net_r"]):
                va = "bottom" if val >= 0 else "top"
                offset = 0.04 * span if val >= 0 else -0.04 * span
                ax2.text(xi, val + offset, f"{val:+.1f}%\n({r_val:+.1f}R)", ha="center", va=va, fontsize=6.5, color="#0F2537")
    else:
        bins = min(24, max(10, int(np.sqrt(len(df)))))
        ax2.hist(net_pct, bins=bins, color="#1D6FA5", alpha=0.82, edgecolor="#0F2537", linewidth=0.4)
        ax2.axvline(0, color="#C0392B", linewidth=1.1, linestyle="--", label="Breakeven (0%)")
        mean_val = float(net_pct.mean())
        ax2.axvline(mean_val, color="#1B7F4C", linewidth=1.4, label=f"Mean ({mean_val:+.2f}%)")
        ax2.set_title(f"Trade Net Return Distribution (n={len(df)})", fontsize=9.5, fontweight="bold", color="#0F2537", pad=8)
        ax2.set_xlabel("Net Return (%)", fontsize=8, color="#334E68")
        ax2.set_ylabel("Trade Count", fontsize=8, color="#334E68")
        ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
        ax2.legend(fontsize=7.2, frameon=True, loc="best")
        ax2.tick_params(labelsize=7.5)

    plt.tight_layout(pad=1.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _make_accuracy_and_excursion_chart(trades_df: pd.DataFrame, metrics: dict) -> io.BytesIO:
    """Create a 2-panel chart: Accuracy/Exit rates + MFE vs Realized vs MAE (in R-multiples)."""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.1), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel 1: Accuracy & Exit Mix Rates (%)
    labels = ["Net Win\nRate", "TP1 (1:2)\nAccuracy", "Dir. Acc.\n(>=0.5R)", "EMA Trail\nExits", "EOD\nExits", "SL\nExits"]
    values = [
        metrics["win_rate"] * 100.0,
        metrics["tp1_hit_rate"] * 100.0,
        metrics["directional_accuracy"] * 100.0,
        metrics["ema9_trail_rate"] * 100.0,
        metrics["eod_rate"] * 100.0,
        metrics["stop_rate"] * 100.0,
    ]
    bar_cols = ["#1B7F4C", "#1D6FA5", "#2E86AB", "#5C6BC0", "#B9770E", "#C0392B"]
    bars = ax1.bar(labels, values, color=bar_cols, width=0.58, edgecolor="#0F2537", linewidth=0.4)
    ax1.set_ylim(0, 115)
    ax1.set_title("Strategy Accuracy & Exit Mix (%)", fontsize=9.5, fontweight="bold", color="#0F2537")
    ax1.set_ylabel("Percentage (%)", fontsize=8, color="#334E68")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.tick_params(labelsize=7.0)
    for b, v in zip(bars, values):
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F2537")

    # Panel 2: MFE vs Realized Net R vs MAE per trade (most recent 25 trades if large dataset)
    sorted_all = trades_df.sort_values("entry_time").reset_index(drop=True)
    df = sorted_all.tail(25).reset_index(drop=True)
    x = np.arange(1, len(df) + 1)
    width = 0.26
    ax2.bar(x - width, df["mfe_r"], width=width, color="#2ECC71", alpha=0.85, label="MFE (Max Gain R)")
    ax2.bar(x, df["net_r"], width=width, color="#1D6FA5", alpha=0.95, label="Realized Net R")
    ax2.bar(x + width, df["mae_r"], width=width, color="#E74C3C", alpha=0.85, label="MAE (Max Dip R)")
    ax2.axhline(0, color="#627D98", linewidth=0.8)
    exc_title = (
        f"Trade Excursion (Last 25 of {len(sorted_all)} Trades)"
        if len(sorted_all) > 25
        else "Trade Excursion: MFE vs Realized vs MAE (R)"
    )
    ax2.set_title(exc_title, fontsize=9.5, fontweight="bold", color="#0F2537", pad=8)
    ax2.set_xlabel("Trade #", fontsize=8, color="#334E68")
    ax2.set_ylabel("R-Multiple", fontsize=8, color="#334E68")
    if len(df) <= 12:
        ax2.set_xticks(x)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=7.0, frameon=True, loc="best")
    ax2.tick_params(labelsize=7.5)

    plt.tight_layout(pad=1.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _styled_table(
    data: list[list],
    col_widths: list[float],
    align_right_cols: set[int] | None = None,
    font_size: float = 8.0,
) -> Table:
    align_right_cols = align_right_cols or set()
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), font_size),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), font_size),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    for col in align_right_cols:
        cmds.append(("ALIGN", (col, 0), (col, -1), "RIGHT"))
    tbl.setStyle(TableStyle(cmds))
    return tbl


def _breakdown_table(rows: list[dict], first_col_label: str) -> Table:
    header = [first_col_label, "Trades", "Share", "Win Rate", "TP1 Acc.", "Avg Net %", "Total Net %", "Avg Net R"]
    body = [
        [
            r["bucket"],
            str(r["trades"]),
            _fmt_pct(r["share_pct"]),
            _fmt_pct(r["win_rate"]),
            _fmt_pct(r["tp1_hit_rate"]),
            _fmt_pct(r["avg_net_return"], True),
            _fmt_pct(r["total_net_return"], True),
            _fmt_num(r["avg_net_r"], 2, "R", True),
        ]
        for r in rows
    ]
    widths = [125, 42, 48, 56, 56, 66, 68, 62]
    return _styled_table([header] + body, widths, align_right_cols={1, 2, 3, 4, 5, 6, 7}, font_size=7.8)


def generate_pdf_report(
    trades_df: pd.DataFrame,
    metrics: dict,
    config: StrategyConfig,
    out_path: str | Path,
    dataset_label: str = "",
    timeframe: str = "5m",
    optimization_df: pd.DataFrame | None = None,
) -> Path:
    """Generate a comprehensive multi-page PDF backtest & optimization report."""

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "BannerTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=15.5,
        leading=19,
        textColor=colors.white,
        alignment=0,
        spaceAfter=2,
    )
    subtitle_style = ParagraphStyle(
        "BannerSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#D9E2EC"),
    )
    section_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        textColor=NAVY,
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "BodySmall",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.3,
        leading=11.5,
        textColor=colors.HexColor("#1F2933"),
    )
    bullet_style = ParagraphStyle(
        "BulletSmall",
        parent=body_style,
        leftIndent=12,
        firstLineIndent=-8,
        spaceAfter=3.5,
    )
    kpi_label_style = ParagraphStyle(
        "KpiLabel",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.2,
        leading=9,
        textColor=MUTED,
    )
    kpi_val_style = ParagraphStyle(
        "KpiVal",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=15.5,
        textColor=NAVY,
    )
    kpi_sub_style = ParagraphStyle(
        "KpiSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.0,
        leading=9,
        textColor=SLATE,
    )
    cell_hdr_style = ParagraphStyle(
        "CellHdr",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=6.3,
        leading=7.6,
        textColor=colors.white,
    )
    cell_txt_style = ParagraphStyle(
        "CellTxt",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=6.2,
        leading=7.5,
        textColor=colors.HexColor("#1F2933"),
    )

    # Derive date range & symbols summary
    if len(trades_df) > 0:
        min_dt = pd.to_datetime(trades_df["entry_time"]).min().strftime("%Y-%m-%d %H:%M")
        max_dt = pd.to_datetime(trades_df["exit_time"]).max().strftime("%Y-%m-%d %H:%M")
        syms = sorted(trades_df["symbol"].astype(str).unique().tolist())
        sym_str = ", ".join(syms[:6]) + (f" (+{len(syms) - 6} more)" if len(syms) > 6 else "")
        scope_line = f"Symbols: {sym_str}  |  Timeframe: {timeframe}  |  Trade Span: {min_dt} to {max_dt} IST"
    else:
        scope_line = f"Timeframe: {timeframe}  |  No executed trades in selected range"

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M UTC")
    subtitle = (
        f"Dataset: {dataset_label or 'OHLCV CSV'}  |  Generated: {generated_at}<br/>"
        f"{scope_line}<br/>"
        "Alert-only research backtest report — not an order or investment advice."
    )

    story: list = []

    # --- Header Banner ---
    banner = Table(
        [[Paragraph("NSE Massive Volume Breakout — Strategy Backtest Report", title_style)],
         [Paragraph(subtitle, subtitle_style)]],
        colWidths=[CONTENT_WIDTH],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("TOPPADDING", (0, 0), (-1, 0), 10),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 10),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 10))

    # --- KPI Summary Cards (4x2 grid) ---
    def kpi_cell(label: str, val: str, sub: str, val_color=NAVY) -> list:
        v_style = ParagraphStyle("KV", parent=kpi_val_style, textColor=val_color)
        return [
            Paragraph(label.upper(), kpi_label_style),
            Paragraph(val, v_style),
            Paragraph(sub, kpi_sub_style),
        ]

    net_col = GREEN if metrics["total_net_return"] > 0 else (RED if metrics["total_net_return"] < 0 else NAVY)
    wr_col = GREEN if metrics["win_rate"] >= 0.5 else (AMBER if metrics["win_rate"] >= 0.35 else RED)
    tp1_col = GREEN if metrics["tp1_hit_rate"] >= 0.5 else (AMBER if metrics["tp1_hit_rate"] >= 0.3 else RED)
    pf_raw = metrics["profit_factor"]
    pf_val = "Inf (0 loss)" if (pf_raw is None or (isinstance(pf_raw, float) and np.isinf(pf_raw))) else _fmt_num(pf_raw, 2)

    card_w = CONTENT_WIDTH / 4.0
    comp_sub = (
        f"Compounded {_fmt_pct(metrics['compounded_net_return'], True)}"
        if metrics["compounded_net_return"] is not None
        else f"Total Net R: {_fmt_num(metrics['total_net_r'], 1, 'R', True)}"
    )
    kpi_rows = [
        [
            kpi_cell("Net Win Rate", _fmt_pct(metrics["win_rate"]), f"{metrics['wins']}W / {metrics['losses']}L (Gross {_fmt_pct(metrics['gross_win_rate'])})", wr_col),
            kpi_cell(f"TP1 (1:{config.tp1_rr:g}) Accuracy", _fmt_pct(metrics["tp1_hit_rate"]), f"{metrics['tp1_hits']}/{metrics['trades']} reached TP1 | Dir {_fmt_pct(metrics['directional_accuracy'])}", tp1_col),
            kpi_cell("Total Net Return", _fmt_pct(metrics["total_net_return"], True), comp_sub, net_col),
            kpi_cell("Expectancy / Trade", _fmt_num(metrics["expectancy_r"], 2, "R", True), f"Avg Net {_fmt_pct(metrics['avg_net_return'], True)}", net_col),
        ],
        [
            kpi_cell("Profit Factor", pf_val, f"Payoff Ratio: {_fmt_num(metrics['payoff_ratio'], 2) if metrics['payoff_ratio'] is not None else 'Inf'}", ACCENT),
            kpi_cell("Max Drawdown", _fmt_pct(metrics["max_drawdown"]), f"Worst Trade {_fmt_pct(metrics['worst_net_return'], True)}", RED if metrics["max_drawdown"] > 0.05 else NAVY),
            kpi_cell("Trades / Signals", f"{metrics['trades']} / {metrics['total_signals']}", f"Conv {_fmt_pct(metrics['signal_conversion_rate'])} | Hold {metrics['avg_holding_bars']:.1f} bars", NAVY),
            kpi_cell("Capture Efficiency", _fmt_pct(metrics["capture_efficiency"]), f"Avg MFE {_fmt_num(metrics['avg_mfe_r'], 2, 'R')} | MAE {_fmt_num(metrics['avg_mae_r'], 2, 'R')}", ACCENT),
        ],
    ]
    kpi_table = Table(kpi_rows, colWidths=[card_w] * 4)
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.7, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(kpi_table)
    story.append(Spacer(1, 8))

    # --- Strategy Rules & Configuration Table ---
    story.append(Paragraph("1. Strategy & Execution Configuration", section_style))
    is_multiday_tf = str(timeframe).lower() in {"1d", "1wk", "1mo", "d", "daily"}
    trail_mode = (
        f"After TP1 hit, exit on {timeframe} close < EMA{config.trail_ema_period}"
        if config.trail_after_tp1_only
        else f"Any {timeframe} close < EMA{config.trail_ema_period} (before or after TP1)"
    )
    eod_label = "End of dataset (multi-day swing)" if is_multiday_tf else (config.eod_time or "Session last bar close")
    turnover_label = (
        f"Rs.{config.min_turnover / 1e5:.1f}L / {int(config.min_volume):,} sh"
        if (config.min_turnover > 0 or config.min_volume > 0)
        else "None"
    )
    window_label = (
        "All day (multi-day)"
        if is_multiday_tf
        else f"{config.entry_start_time or '09:15'} - {config.entry_end_time or '15:30'} IST"
    )
    body_cap = f"-{config.max_body_pct * 100:.1f}%" if getattr(config, "max_body_pct", None) else "+"
    b2r_note = f", B/R>={config.min_body_to_range * 100:.0f}%" if getattr(config, "min_body_to_range", None) else ""
    patr_note = f", pATR>={config.min_prior_atr_pct * 100:.2f}%" if getattr(config, "min_prior_atr_pct", None) else ""
    candle_label = (
        f"Body {config.min_body_pct * 100:.1f}{body_cap}{b2r_note}, Pos>={config.min_close_pos * 100:.0f}%, "
        f"ATR>={config.min_atr_mult:g}x{patr_note}, SL {config.min_risk_pct * 100:.1f}-{config.max_risk_pct * 100:.1f}%"
    )
    trend_parts = []
    if getattr(config, "require_first_cross_all3", False):
        fc_k = int(getattr(config, "first_cross_max_bars", 1))
        trend_parts.append("1stCross(9/15/VWAP)" if fc_k == 1 else f"Cross<={fc_k}b(9/15/VWAP)")
    else:
        if config.require_above_vwap:
            trend_parts.append("VWAP")
        if getattr(config, "require_above_ema9_ema15", True):
            trend_parts.append("EMA9&15")
    if config.require_session_high_break and not is_multiday_tf:
        dhi_cap = (
            f"<=+{config.max_session_high_ext_pct * 100:.1f}%"
            if getattr(config, "max_session_high_ext_pct", None)
            else ""
        )
        trend_parts.append(f"DayHi{dhi_cap}")
    if config.require_ema_trend:
        trend_parts.append("9>=20")
    if getattr(config, "min_prior_10d_return_pct", None) is not None:
        trend_parts.append(f"Core10d>={config.min_prior_10d_return_pct * 100:g}%")
    trend_label = "+".join(trend_parts) if trend_parts else "Disabled"
    base_mode = str(getattr(config, "volume_baseline_mode", "median"))
    rvol_range = (
        f"{config.rvol_threshold:g}-{config.max_rvol:g}x"
        if getattr(config, "max_rvol", None)
        else f">={config.rvol_threshold:g}x"
    )
    rvol_label = (
        f"{rvol_range} {base_mode}({config.baseline_bars})"
        + (
            f" | Dry<={config.max_prior_vol_ratio:.2f}x ({config.dry_days}d)"
            if getattr(config, "max_prior_vol_ratio", None)
            else ""
        )
    )
    entry_mode_lbl = {
        "confirm_high": f"Next {timeframe} bar breaks signal high",
        "pullback_mid": f"Pullback to signal mid ({timeframe})",
        "close": f"Completed {timeframe} breakout close",
    }.get(str(getattr(config, "entry_mode", "close")), f"Completed {timeframe} breakout close")
    be_lbl = (
        f"Net breakeven @ +{config.be_trigger_r:g}R"
        if getattr(config, "be_trigger_r", None)
        else ("At TP1" if config.move_sl_to_breakeven_after_tp1 else "No (keep initial SL)")
    )
    lunch_note = " (no 12:30-13:30)" if (not is_multiday_tf and getattr(config, "skip_lunch_window", False)) else ""
    vwap_cap_note = f", VWAP<={config.max_vwap_ext_pct * 100:.1f}%" if getattr(config, "max_vwap_ext_pct", None) else ""
    coil_note = f", Coil<={config.max_coil_spread_pct * 100:.1f}%" if getattr(config, "max_coil_spread_pct", None) else ""
    window_label = (
        "All day (multi-day)"
        if is_multiday_tf
        else f"{config.entry_start_time or '09:15'}-{config.entry_end_time or '15:30'}{lunch_note}"
    )
    tp1_lbl = (
        f"1:{config.tp1_rr:g} arms 100% EMA{config.trail_ema_period} trail"
        if config.tp1_partial_pct == 0.0
        else f"1:{config.tp1_rr:g} R:R (book {config.tp1_partial_pct * 100:.0f}% partial)"
    )
    timeout_lbl = (
        f"Exit if < +{config.momentum_min_r:g}R in {config.momentum_timeout_bars}b"
        if getattr(config, "momentum_timeout_bars", None)
        else eod_label
    )
    cap_lbl = (
        f" | Max {config.max_trades_per_day}/day"
        if getattr(config, "max_trades_per_day", None)
        else ""
    )
    sl_cap_note = (
        f" (capped <= {config.max_sl_pct * 100:.1f}%)"
        if getattr(config, "max_sl_pct", None)
        else ""
    )
    cfg_rows = [
        ["Rule / Parameter", "Setting", "Rule / Parameter", "Setting"],
        ["Entry Rule", entry_mode_lbl, "Volume / Dryness", rvol_label],
        ["Stop Loss (SL)", f"Signal {getattr(config, 'sl_mode', 'candle_low')} - {config.sl_buffer_pct * 100:.2f}%{sl_cap_note}", "Min Turnover / Vol", turnover_label],
        ["TP1 & Runner", tp1_lbl, "Breakout & Coil", f"{config.breakout_lookback}b (+{config.breakout_buffer_pct * 100:.1f}%{coil_note}{vwap_cap_note})"],
        ["Trailing Target", trail_mode, "Candle Quality", candle_label],
        ["Fast-Move / EOD", f"{timeout_lbl} | EOD {eod_label}", "Trend & Window", f"{trend_label} | {window_label}{cap_lbl}"],
        ["Breakeven Lock", be_lbl, "Round-Trip Cost", f"{config.round_trip_cost_bps:g} bps ({config.round_trip_cost_bps / 100:.2f}%)"],
    ]
    story.append(_styled_table(cfg_rows, [86, 162, 96, 179], font_size=7.3))
    story.append(Spacer(1, 6))

    # --- Detailed Performance & Accuracy Diagnostics Table ---
    story.append(Paragraph("2. Detailed Performance, Accuracy & Risk Diagnostics", section_style))
    stat_rows = [
        ["Metric", "Value", "Metric", "Value"],
        ["Total Signals / Executed Trades", f"{metrics['total_signals']} / {metrics['trades']}", "Net Win Rate / Gross Win Rate", f"{_fmt_pct(metrics['win_rate'])} / {_fmt_pct(metrics['gross_win_rate'])}"],
        ["Wins / Losses / Breakeven", f"{metrics['wins']} / {metrics['losses']} / {metrics['breakeven']}", f"TP1 (1:{config.tp1_rr:g}) Hit Accuracy", f"{_fmt_pct(metrics['tp1_hit_rate'])} ({metrics['tp1_hits']} {'trade' if metrics['tp1_hits'] == 1 else 'trades'})"],
        ["Directional Accuracy (MFE >= 0.5R)", _fmt_pct(metrics["directional_accuracy"]), "Profit Factor / Payoff Ratio", f"{pf_val} / {_fmt_num(metrics['payoff_ratio'], 2) if metrics['payoff_ratio'] is not None else 'Inf'}"],
        ["Total Gross / Total Net Return", f"{_fmt_pct(metrics['total_gross_return'], True)} / {_fmt_pct(metrics['total_net_return'], True)}", "Compounded Net / Cost Drag", f"{_fmt_pct(metrics['compounded_net_return'], True)} / {_fmt_pct(metrics['cost_drag_total'])}"],
        ["Avg Net Return / Median Net", f"{_fmt_pct(metrics['avg_net_return'], True)} / {_fmt_pct(metrics['median_net_return'], True)}", "Avg Net R / Total Net R", f"{_fmt_num(metrics['avg_net_r'], 2, 'R', True)} / {_fmt_num(metrics['total_net_r'], 2, 'R', True)}"],
        ["Avg Win / Avg Loss (Net)", f"{_fmt_pct(metrics['avg_win_return'], True)} / {_fmt_pct(metrics['avg_loss_return'], True)}", "Best Trade / Worst Trade", f"{_fmt_pct(metrics['best_net_return'], True)} / {_fmt_pct(metrics['worst_net_return'], True)}"],
        ["Max Drawdown (Seq. Equity)", _fmt_pct(metrics["max_drawdown"]), "Sharpe / Sortino (Per-Trade)", f"{_fmt_num(metrics['sharpe_trade'], 2)} / {_fmt_num(metrics['sortino_trade'], 2)}"],
        ["Max Consec. Wins / Losses", f"{metrics['max_consecutive_wins']} / {metrics['max_consecutive_losses']}", "Avg Risk % / Avg Holding Bars", f"{_fmt_pct(metrics['avg_risk_pct'])} / {metrics['avg_holding_bars']:.1f}"],
        ["Avg MFE (% / R)", f"{_fmt_pct(metrics['avg_mfe_pct'], True)} / {_fmt_num(metrics['avg_mfe_r'], 2, 'R', True)}", "Avg MAE (% / R)", f"{_fmt_pct(metrics['avg_mae_pct'], True)} / {_fmt_num(metrics['avg_mae_r'], 2, 'R', True)}"],
        ["SL / Trail / TimeStop / EOD", f"{metrics['stop_exits']} / {metrics['ema9_trail_exits']} / {metrics.get('time_stop_exits', 0)} / {metrics['eod_exits']}", "SL Shakeouts (Hit TP1 Later)", f"{metrics['stopped_then_tp1_count']} ({_fmt_pct(metrics['stopped_then_tp1_rate'])})"],
    ]
    story.append(_styled_table(stat_rows, [145, 116, 146, 116], align_right_cols={1, 3}, font_size=7.6))

    # --- Page 2: Visual Charts & Optimization Diagnostics ---
    if len(trades_df) > 0:
        story.append(PageBreak())
        story.append(Paragraph("3. Visual Performance & Trade Excursion Analysis", section_style))

        eq_buf = _make_equity_and_returns_chart(trades_df)
        story.append(Image(eq_buf, width=CONTENT_WIDTH, height=CONTENT_WIDTH * 0.34))
        story.append(Spacer(1, 8))

        acc_buf = _make_accuracy_and_excursion_chart(trades_df, metrics)
        story.append(Image(acc_buf, width=CONTENT_WIDTH, height=CONTENT_WIDTH * 0.34))
        story.append(Spacer(1, 8))

        story.append(Paragraph("4. Strategy Improvement & Optimization Diagnostics", section_style))
        for tip in _build_insights(metrics, config):
            story.append(Paragraph(f"• {tip}", bullet_style))

        # --- Page 3: Granular Breakdowns ---
        story.append(PageBreak())
        story.append(Paragraph("5. Granular Breakdowns (Exit Reason, Time Window, RVOL & Symbol)", section_style))

        if len(metrics.get("by_year", [])) > 1:
            story.append(KeepTogether([
                Paragraph("<b>By Calendar Year (Multi-Year Performance)</b>", body_style),
                Spacer(1, 2),
                _breakdown_table(metrics["by_year"], "Year"),
                Spacer(1, 7),
            ]))

        if metrics["by_exit_reason"]:
            story.append(KeepTogether([
                Paragraph("<b>By Exit Reason</b>", body_style),
                Spacer(1, 2),
                _breakdown_table(metrics["by_exit_reason"], "Exit Reason"),
                Spacer(1, 7),
            ]))

        if metrics["by_session_window"] and not is_multiday_tf:
            story.append(KeepTogether([
                Paragraph("<b>By Session Time Window (IST)</b>", body_style),
                Spacer(1, 2),
                _breakdown_table(metrics["by_session_window"], "Time Window"),
                Spacer(1, 7),
            ]))

        if metrics["by_rvol_bucket"]:
            story.append(KeepTogether([
                Paragraph("<b>By Relative Volume (RVOL) Tier</b>", body_style),
                Spacer(1, 2),
                _breakdown_table(metrics["by_rvol_bucket"], "RVOL Bucket"),
                Spacer(1, 7),
            ]))

        if metrics["by_symbol"]:
            top_syms = metrics["by_symbol"][:15]
            sym_title = (
                f"<b>By Symbol (Top {len(top_syms)} of {len(metrics['by_symbol'])} by Net Return)</b>"
                if len(metrics["by_symbol"]) > 15
                else "<b>By Symbol</b>"
            )
            story.append(KeepTogether([
                Paragraph(sym_title, body_style),
                Spacer(1, 2),
                _breakdown_table(top_syms, "Symbol"),
                Spacer(1, 7),
            ]))

        # Optional Optimization Leaderboard
        if optimization_df is not None and len(optimization_df) > 0:
            story.append(Paragraph("6. Parameter Optimization Leaderboard (Top 15)", section_style))
            opt_hdr = [
                "Rank", "RVOL", "Lookb.", "SL Buf%", "TP1 RR", "Part%", "EMA",
                "Trades", "Win%", "TP1%", "PF", "Exp R", "Tot Net%"
            ]
            opt_rows = [opt_hdr]
            for _, r in optimization_df.head(15).iterrows():
                pf_s = "Inf" if pd.isna(r["profit_factor"]) else f"{r['profit_factor']:.2f}"
                opt_rows.append([
                    str(int(r["rank"])),
                    f"{r['rvol_threshold']:g}x",
                    str(int(r["breakout_lookback"])),
                    f"{r['sl_buffer_pct']:.2f}%",
                    f"1:{r['tp1_rr']:g}",
                    f"{r['tp1_partial_pct'] * 100:.0f}%",
                    str(int(r["trail_ema_period"])),
                    str(int(r["trades"])),
                    f"{r['win_rate'] * 100:.1f}%",
                    f"{r['tp1_hit_rate'] * 100:.1f}%",
                    pf_s,
                    f"{r['expectancy_r']:+.2f}R",
                    f"{r['total_net_return'] * 100:+.2f}%",
                ])
            opt_widths = [28, 34, 34, 42, 38, 34, 28, 36, 42, 42, 36, 44, 52]
            # Normalize widths to CONTENT_WIDTH
            scale = CONTENT_WIDTH / sum(opt_widths)
            opt_widths = [w * scale for w in opt_widths]
            story.append(_styled_table(opt_rows, opt_widths, align_right_cols=set(range(13)), font_size=7.0))
            story.append(Spacer(1, 8))

        # --- Detailed Trade Log ---
        story.append(PageBreak())
        sec_num = 7 if (optimization_df is not None and len(optimization_df) > 0) else 6
        total_tr = len(trades_df)
        max_display = 150
        recent_trades = trades_df.sort_values("entry_time", ascending=False).head(max_display)
        shown_min = pd.to_datetime(recent_trades["entry_time"]).min().strftime("%Y-%m-%d")
        shown_max = pd.to_datetime(recent_trades["entry_time"]).max().strftime("%Y-%m-%d")
        log_note = (
            f"latest {max_display} of {total_tr} trades: {shown_min} to {shown_max}; full log in trades.csv"
            if total_tr > max_display
            else f"all {total_tr} trade{'s' if total_tr != 1 else ''}: {shown_min} to {shown_max}"
        )
        story.append(Paragraph(f"{sec_num}. Detailed Trade Log ({log_note})", section_style))

        col3_hdr = "Exit Date" if is_multiday_tf else "Time (IST)"
        t_hdr = [
            Paragraph(h, cell_hdr_style)
            for h in [
                "Symbol", "Entry Date", col3_hdr, "Entry", "SL", "TP1", "Exit",
                "TP1", "Reason", "RVOL", "Net %", "Net R", "MFE/MAE", "Bars"
            ]
        ]
        t_rows = [t_hdr]
        for _, tr in recent_trades.iterrows():
            entry_dt = pd.to_datetime(tr["entry_time"])
            exit_dt = pd.to_datetime(tr["exit_time"])
            date_str = entry_dt.strftime("%Y-%m-%d")
            time_or_exit = (
                exit_dt.strftime("%Y-%m-%d")
                if is_multiday_tf
                else f"{entry_dt.strftime('%H:%M')}-{exit_dt.strftime('%H:%M')}"
            )
            rvol_v = float(tr["rvol"])
            rvol_str = f"{rvol_v / 1000:.1f}kx" if rvol_v >= 1000 else f"{rvol_v:.1f}x"
            t_rows.append([
                Paragraph(str(tr["symbol"])[:14], cell_txt_style),
                Paragraph(date_str, cell_txt_style),
                Paragraph(time_or_exit, cell_txt_style),
                Paragraph(f"{tr['entry_price']:.2f}", cell_txt_style),
                Paragraph(f"{tr['stop_price']:.2f}", cell_txt_style),
                Paragraph(f"{tr['tp1_price']:.2f}", cell_txt_style),
                Paragraph(f"{tr['exit_price']:.2f}", cell_txt_style),
                Paragraph("Yes" if bool(tr["tp1_hit"]) else "No", cell_txt_style),
                Paragraph(str(tr["exit_reason"]), cell_txt_style),
                Paragraph(rvol_str, cell_txt_style),
                Paragraph(f"{tr['net_return'] * 100:+.2f}%", cell_txt_style),
                Paragraph(f"{tr['net_r']:+.2f}R", cell_txt_style),
                Paragraph(f"{tr['mfe_r']:+.1f}/{tr['mae_r']:+.1f}", cell_txt_style),
                Paragraph(str(int(tr["holding_bars"])), cell_txt_style),
            ])
        raw_w = [56, 45, 45, 35, 35, 35, 35, 25, 41, 34, 36, 32, 41, 28]
        scale = CONTENT_WIDTH / sum(raw_w)
        t_widths = [w * scale for w in raw_w]
        story.append(_styled_table(t_rows, t_widths, font_size=6.2))
    else:
        story.append(Spacer(1, 10))
        story.append(Paragraph("3. Diagnostics", section_style))
        for tip in _build_insights(metrics, config):
            story.append(Paragraph(f"• {tip}", bullet_style))

    def _draw_footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(36, 20, "NSE Massive Volume Breakout Scanner — Alert-Only Backtest Report")
        canvas.drawRightString(A4[0] - 36, 20, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(out),
        pagesize=A4,
        leftMargin=36,
        rightMargin=36,
        topMargin=32,
        bottomMargin=36,
        title="NSE Volume Breakout Backtest Report",
    )
    doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    return out
