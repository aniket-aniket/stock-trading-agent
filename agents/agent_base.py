"""
Shared agent utilities — agentic loop, tool execution, signals loading.

All three trading agents (stock, crypto, portfolio manager) share the same
Claude tool-use loop pattern. This module eliminates duplication.
"""

import json
import logging
import os
import sys
from datetime import datetime

# Fix Windows console encoding
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from config.settings import MODEL, ANTHROPIC_API_KEY, MAX_DAILY_LOSS
from tools.broker import get_portfolio, get_order_status
from tools.notifier import notifier
from tools.risk_manager import clear_trailing_high
from tools.local_portfolio import get_portfolio_summary

logger = logging.getLogger(__name__)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def execute_tool(name: str, tool_input: dict, tool_map: dict) -> str:
    """Execute a tool call and return the JSON result string."""
    try:
        result = tool_map[name](tool_input)
        result_str = json.dumps(result)

        # Fire notifications and cleanup for specific tools
        if name == "place_order" and isinstance(result, dict) and "order_id" in result:
            try:
                # Clear trailing high-water mark on sell (position closed)
                if tool_input.get("side") == "sell":
                    clear_trailing_high(tool_input.get("symbol", ""))
                portfolio = get_portfolio()
                _notify_trade(result, portfolio)
            except Exception as exc:
                logger.warning(f"Post-trade notification failed: {exc}")

        elif name == "check_daily_loss" and isinstance(result, dict):
            if result.get("breached"):
                try:
                    notifier.send_risk_alert(
                        daily_loss_pct=result.get("daily_loss_pct", 0.0),
                        daily_loss_limit_pct=result.get("max_daily_loss_pct", MAX_DAILY_LOSS * 100),
                    )
                except Exception as exc:
                    logger.warning(f"Risk alert notification failed: {exc}")

        return result_str
    except Exception as e:
        logger.error(f"Tool {name} failed: {e}")
        return json.dumps({"error": str(e)})


def _notify_trade(order: dict, portfolio: dict) -> None:
    """Fire a trade notification after a successful place_order."""
    try:
        side = order.get("side", "")
        symbol = order.get("symbol", "")
        qty = float(order.get("qty", 0))
        price_str = order.get("filled_avg_price", None)
        if price_str is None:
            try:
                status = get_order_status(order["order_id"])
                price_str = status.get("filled_avg_price", "0")
            except Exception:
                price_str = "0"
        price = float(price_str or 0)
        equity = portfolio.get("equity", 0.0)
        cash = portfolio.get("cash", 0.0)
        notifier.send_trade(
            side=side, symbol=symbol, qty=qty, price=price,
            portfolio_equity=equity,
            cash_remaining=cash if side == "buy" else None,
        )
    except Exception as exc:
        logger.warning(f"Trade notification skipped: {exc}")


def load_precomputed_signals(asset_filter: str = None) -> str:
    """
    Load pre-computed signals from data/signals.json and return a formatted
    string for injection into the user prompt.

    Parameters
    ----------
    asset_filter : str or None
        "stocks" — only stock/ETF signals (exclude /USD crypto)
        "crypto" — only crypto signals (only /USD symbols)
        None — all signals
    """
    try:
        signals_path = os.path.join(_ROOT, "data", "signals.json")
        if not os.path.exists(signals_path):
            return ""

        with open(signals_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        macro = data.get("macro", {})
        cycle = data.get("cycle", {})
        strong_buys = data.get("strong_buys", [])
        buys = data.get("buys", [])
        sells = data.get("sells", [])
        summary = data.get("summary", {})
        gen_at = data.get("generated_at", "unknown")

        # Filter by asset type
        def _filter(signals):
            if asset_filter == "stocks":
                return [s for s in signals if "/USD" not in s.get("symbol", "")]
            elif asset_filter == "crypto":
                return [s for s in signals if "/USD" in s.get("symbol", "")]
            return signals

        strong_buys = _filter(strong_buys)
        buys = _filter(buys)
        sells = _filter(sells)

        parts = [f"\n\nPRE-COMPUTED SIGNALS (from analysis agent, generated {gen_at}):"]
        parts.append(
            f"Macro: regime={macro.get('regime', '?')}, VIX={macro.get('vix', '?')}, "
            f"Fear&Greed={macro.get('fear_greed', '?')} ({macro.get('fear_greed_label', '?')})"
        )
        if cycle:
            parts.append(
                f"Cycle Position: score={cycle.get('score', '?')}/100, "
                f"zone={cycle.get('zone', '?')}, "
                f"conviction_multiplier={cycle.get('conviction_multiplier', 1.0)}x — "
                f"{cycle.get('action', '')}"
            )

        if strong_buys:
            parts.append(f"\nSTRONG BUYS ({len(strong_buys)}) — act on these FIRST:")
            for s in strong_buys[:10]:
                grade = s.get('health_grade', '?')
                score = s.get('health_score', '?')
                parts.append(
                    f"  {s['symbol']}: grade={grade}({score}/100) "
                    f"conv={s['conviction']:.2f} — {s['reasons'][0]}"
                )

        if buys:
            parts.append(f"\nBUYS ({len(buys)}):")
            for s in buys[:15]:
                grade = s.get('health_grade', '?')
                score = s.get('health_score', '?')
                parts.append(
                    f"  {s['symbol']}: grade={grade}({score}/100) "
                    f"conv={s['conviction']:.2f} — {s['reasons'][0][:100]}"
                )

        if sells:
            parts.append(f"\nSELLS ({len(sells)}):")
            for s in sells[:10]:
                parts.append(f"  {s['symbol']}: {s['action']} — {s['reasons'][0]}")

        parts.append(
            f"\nTotal: {len(strong_buys)} strong buys, {len(buys)} buys, {len(sells)} sells"
        )
        parts.append(
            "USE these signals as your starting point. Verify with your own tool calls, "
            "then EXECUTE trades. Do NOT re-research everything from scratch."
        )
        return "\n".join(parts)

    except Exception as e:
        logger.warning(f"Could not load pre-computed signals: {e}")
        return ""


def run_agentic_loop(
    system_prompt: str,
    tools: list[dict],
    tool_map: dict,
    user_prompt: str,
    session_label: str = "Trading",
) -> None:
    """
    Run the Claude agentic tool-use loop.

    Falls back to a minimal demo if ANTHROPIC_API_KEY is not set.
    """
    if not ANTHROPIC_API_KEY:
        print(f"\n[{session_label}] No ANTHROPIC_API_KEY — skipping.")
        logger.info(f"{session_label}: skipped (no API key)")
        return

    from anthropic import Anthropic
    client = Anthropic(api_key=ANTHROPIC_API_KEY)

    # Inject local portfolio state so Claude doesn't need to call get_portfolio
    portfolio_brief = get_portfolio_summary()
    if portfolio_brief:
        user_prompt = user_prompt + portfolio_brief

    messages = [{"role": "user", "content": user_prompt}]
    logger.info(f"{session_label} session started")

    while True:
        response = client.messages.create(
            model=MODEL,
            max_tokens=4096,
            system=system_prompt,
            tools=tools,
            messages=messages,
        )

        messages.append({"role": "assistant", "content": response.content})

        for block in response.content:
            if block.type == "text":
                print(f"\n[{session_label}] {block.text}", flush=True)
                logger.info(f"{session_label}: {block.text}")

        if response.stop_reason == "end_turn":
            print(f"\n[{session_label} complete]")
            try:
                portfolio_final = get_portfolio()
                notifier.send_session_summary(
                    date=datetime.now().strftime("%Y-%m-%d"),
                    portfolio_value=portfolio_final.get("equity", 0),
                )
            except Exception as exc:
                logger.warning(f"Session summary notification failed: {exc}")
            break

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f"\n[Tool] {block.name}({block.input})")
                    result = execute_tool(block.name, block.input, tool_map)
                    print(f"[Result] {result}")
                    logger.info(f"Tool={block.name} input={block.input} result={result}")
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })
            messages.append({"role": "user", "content": tool_results})
