from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP


def round_to_tick(price: float, tick_size: float = 0.05, mode: str = "nearest") -> float:
    """Round a price to an exact NSE exchange tick multiple using Decimal arithmetic.

    Prevents floating-point drift (e.g. 27.980000000000004) that causes broker API
    order rejections on DhanHQ / Zerodha / NSE OMS.
    """

    if tick_size <= 0 or math.isnan(price) or math.isinf(price):
        return float(price)
    d_price = Decimal(str(price))
    d_tick = Decimal(str(tick_size))
    ratio = d_price / d_tick
    if mode == "floor":
        steps = ratio.to_integral_value(rounding=ROUND_FLOOR)
    elif mode == "ceil":
        steps = ratio.to_integral_value(rounding=ROUND_CEILING)
    else:
        steps = ratio.to_integral_value(rounding=ROUND_HALF_UP)
    return float(steps * d_tick)


@dataclass(frozen=True)
class TradePlan:
    """Unified, algo-ready entry, stop-loss, breakeven, and TP1 execution plan."""

    entry_price: float
    limit_entry_price: float
    raw_stop_price: float
    stop_price: float
    sl_capped: bool
    risk: float
    risk_pct: float
    raw_risk_pct: float
    tp1_price: float
    be_price: float | None


def compute_trade_plan(
    *,
    entry_price: float,
    sig_high: float,
    sig_low: float,
    sl_mode: str = "candle_low",
    sl_buffer_pct: float = 0.0002,
    max_sl_pct: float | None = 0.025,
    tp1_rr: float = 2.0,
    be_trigger_r: float | None = 1.0,
    max_entry_slippage_pct: float = 0.0035,
    swing_low_3: float | None = None,
    vwap: float | None = None,
    ema9: float | None = None,
    tick_size: float | None = None,
) -> TradePlan | None:
    """Compute unified stop-loss (with Hybrid SL cap), TP1, BE, and protective limit price.

    Used by BOTH backtest.py and scanner.py so live signals and historical backtests
    never diverge on SL, TP1, or R-multiples.

    Hybrid SL Cap rule:
    - Computes structural raw_stop = sl_ref * (1 - sl_buffer_pct).
    - If max_sl_pct is set (e.g. 0.025 = 2.5%), computes cap_stop = entry_price * (1 - max_sl_pct).
    - Sets stop_price = max(raw_stop, cap_stop), preserving the exact candle-low SL on normal
      candles (<= 2.5% risk) while smoothly capping oversized breakout candles at 2.5%.
    """

    if entry_price <= 0 or math.isnan(entry_price):
        return None

    mode = str(sl_mode or "candle_low").lower().strip()
    if mode == "candle_mid":
        sl_ref = 0.5 * (sig_high + sig_low)
    elif mode == "swing_low_3" and swing_low_3 is not None and not math.isnan(swing_low_3):
        sl_ref = min(sig_low, float(swing_low_3))
    elif mode == "vwap" and vwap is not None and not math.isnan(vwap) and float(vwap) < entry_price:
        sl_ref = min(sig_low, float(vwap))
    elif mode == "ema9" and ema9 is not None and not math.isnan(ema9) and float(ema9) < entry_price:
        sl_ref = max(sig_low, float(ema9))
    else:
        sl_ref = sig_low

    raw_stop = float(sl_ref) * (1.0 - float(sl_buffer_pct))
    if raw_stop >= entry_price or raw_stop <= 0:
        return None

    stop_price = raw_stop
    sl_capped = False
    if max_sl_pct is not None and max_sl_pct > 0:
        cap_stop = entry_price * (1.0 - float(max_sl_pct))
        if cap_stop > raw_stop + 1e-12:
            stop_price = cap_stop
            sl_capped = True

    if tick_size is not None and tick_size > 0:
        entry_px = round_to_tick(entry_price, tick_size, mode="nearest")
        raw_stop = round_to_tick(raw_stop, tick_size, mode="floor")
        stop_price = round_to_tick(stop_price, tick_size, mode="floor")
        limit_entry = round_to_tick(entry_px * (1.0 + max(0.0, float(max_entry_slippage_pct))), tick_size, mode="ceil")
    else:
        entry_px = float(entry_price)
        limit_entry = entry_px * (1.0 + max(0.0, float(max_entry_slippage_pct)))

    risk = entry_px - stop_price
    raw_risk = entry_px - raw_stop
    if risk <= 0 or raw_risk <= 0:
        return None

    tp1_price = entry_px + float(tp1_rr) * risk
    be_price = (entry_px + float(be_trigger_r) * risk) if (be_trigger_r is not None and be_trigger_r > 0) else None

    if tick_size is not None and tick_size > 0:
        tp1_price = round_to_tick(tp1_price, tick_size, mode="ceil")
        if be_price is not None:
            be_price = round_to_tick(be_price, tick_size, mode="ceil")

    return TradePlan(
        entry_price=entry_px,
        limit_entry_price=limit_entry,
        raw_stop_price=raw_stop,
        stop_price=stop_price,
        sl_capped=sl_capped,
        risk=risk,
        risk_pct=risk / entry_px,
        raw_risk_pct=raw_risk / entry_px,
        tp1_price=tp1_price,
        be_price=be_price,
    )


@dataclass(frozen=True)
class PositionSize:
    """Fixed-risk integer share sizing for live NSE equity algo execution."""

    quantity: int
    notional: float
    risk_rupees: float
    actual_risk_pct: float


def compute_position_size(
    *,
    capital: float,
    risk_per_trade_pct: float,
    entry_price: float,
    stop_price: float,
    max_position_pct: float = 0.25,
    leverage: float = 1.0,
) -> PositionSize:
    """Compute integer share quantity so every trade risks at most capital * risk_per_trade_pct.

    Also enforces a hard notional cap (capital * max_position_pct * leverage) so tight-SL
    trades never over-concentrate capital into a single midcap stock.
    """

    if capital <= 0 or risk_per_trade_pct <= 0 or entry_price <= 0 or stop_price >= entry_price:
        return PositionSize(quantity=0, notional=0.0, risk_rupees=0.0, actual_risk_pct=0.0)

    risk_per_share = entry_price - stop_price
    max_risk_rs = capital * risk_per_trade_pct
    qty_by_risk = int(math.floor(max_risk_rs / risk_per_share))

    max_notional = capital * max(0.01, max_position_pct) * max(1.0, leverage)
    qty_by_notional = int(math.floor(max_notional / entry_price))

    qty = max(0, min(qty_by_risk, qty_by_notional))
    notional = qty * entry_price
    actual_risk_rs = qty * risk_per_share
    return PositionSize(
        quantity=qty,
        notional=notional,
        risk_rupees=actual_risk_rs,
        actual_risk_pct=(actual_risk_rs / capital) if capital > 0 else 0.0,
    )


@dataclass(frozen=True)
class AlgoSafetyConfig:
    """Hard broker-side execution guardrails for future DhanHQ automated trading."""

    allow_forming_candle_orders: bool = False  # Never fire live orders on repaintable forming candles by default
    max_open_positions: int = 3                # Concurrent open trade cap
    max_daily_loss_pct: float = 0.03           # Daily kill-switch at -3.0% of equity
    max_entry_slippage_pct: float = 0.0035     # Protective buy-limit cap (+0.35% above signal entry)
    no_new_entries_after_ist: str = "14:30"    # Stop fresh entries well before 15:10 square-off
    force_square_off_ist: str = "15:10"        # Exit 5m BEFORE Dhan 15:15 RMS square-off & NSE CAS
    max_circuit_proximity_ratio: float = 0.85  # Block fresh entry if day gain >= 85% of stock's circuit band


def check_algo_entry_allowed(
    *,
    is_forming: bool,
    open_positions: int,
    realized_daily_pnl_pct: float,
    current_hm_ist: str,
    day_gain_pct: float | None = None,
    price_band_pct: float | None = None,
    safety: AlgoSafetyConfig | None = None,
) -> tuple[bool, str]:
    """Validate every hard pre-trade algo safety guardrail before sending an order."""

    cfg = safety or AlgoSafetyConfig()
    if is_forming and not cfg.allow_forming_candle_orders:
        return False, "blocked: unconfirmed forming candle (wait for 5m close)"
    if open_positions >= cfg.max_open_positions:
        return False, f"blocked: max open positions reached ({open_positions}/{cfg.max_open_positions})"
    if realized_daily_pnl_pct <= -abs(cfg.max_daily_loss_pct):
        return False, f"blocked: daily loss kill-switch hit ({realized_daily_pnl_pct * 100:.2f}%)"
    if current_hm_ist > cfg.no_new_entries_after_ist:
        return False, f"blocked: past entry cutoff ({current_hm_ist} > {cfg.no_new_entries_after_ist} IST)"
    if current_hm_ist >= cfg.force_square_off_ist:
        return False, f"blocked: inside EOD square-off window ({current_hm_ist} >= {cfg.force_square_off_ist} IST)"
    if (
        day_gain_pct is not None
        and price_band_pct is not None
        and price_band_pct > 0
        and (day_gain_pct * 100.0) >= (price_band_pct * cfg.max_circuit_proximity_ratio)
    ):
        return (
            False,
            f"blocked: near upper circuit (+{day_gain_pct * 100:.2f}% vs {price_band_pct:.0f}% band)",
        )
    return True, "ok"
