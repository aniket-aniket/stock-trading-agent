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

from config.settings import MODEL, GEMINI_API_KEY, ANTHROPIC_API_KEY, MAX_DAILY_LOSS
from tools.broker import get_portfolio
from tools.notifier import notifier
from tools.risk_manager import clear_trailing_high
from tools.local_portfolio import get_portfolio_summary

logger = logging.getLogger(__name__)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def convert_tools_to_gemini(tools_list: list[dict]):
    """Convert Anthropic tool schemas into Gemini FunctionDeclarations."""
    from google.genai import types
    function_declarations = []
    for t in tools_list:
        params = t.get("input_schema") or t.get("parameters") or {"type": "object", "properties": {}}
        fd = types.FunctionDeclaration(
            name=t["name"],
            description=t.get("description", ""),
            parameters=params,
        )
        function_declarations.append(fd)
    return [types.Tool(function_declarations=function_declarations)]


def execute_tool(name: str, tool_input: dict, tool_map: dict) -> str:
    """Execute a tool call and return the JSON result string."""
    try:
        result = tool_map[name](tool_input)
        result_str = json.dumps(result)

        # Fire cleanup for specific tools
        # NOTE: Trade notifications are now sent by broker.place_order() directly
        # (with better data: local state, P&L for sells). Do NOT notify here too
        # or the user gets double Telegram messages for every trade.
        if name == "place_order" and isinstance(result, dict) and "order_id" in result:
            try:
                # Clear trailing high-water mark on sell (position closed)
                if tool_input.get("side") == "sell":
                    clear_trailing_high(tool_input.get("symbol", ""))
            except Exception as exc:
                logger.warning(f"Post-trade cleanup failed: {exc}")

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


def format_open_orders(open_orders: list[dict] | None) -> str:
    """Describe orders that are waiting to fill, for injection into the user prompt."""
    if open_orders is None:
        return "\n\nWAITING ORDERS: unknown (could not reach the broker). Call get_portfolio before trading."
    if not open_orders:
        return "\n\nWAITING ORDERS: none."
    lines = [f"\n\nWAITING ORDERS ({len(open_orders)}) — already placed, not filled yet:"]
    for o in open_orders:
        lines.append(f"  {o['side'].upper()} {o['qty']:g} {o['symbol']} ({o['status']})")
    lines.append("  Leave these in place. Do not place the same symbol and side again.")
    return "\n".join(lines)


def read_signals() -> dict:
    """The saved research, or an empty dict if none exists."""
    signals_path = os.path.join(_ROOT, "data", "signals.json")
    if not os.path.exists(signals_path):
        return {}
    with open(signals_path, "r", encoding="utf-8") as f:
        return json.load(f)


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
        data = read_signals()
        if not data:
            return ""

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
        parts.append(
            "conv = BASE conviction, BEFORE the cycle multiplier. Apply the multiplier exactly once."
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
    Run the Gemini agentic tool-use loop.

    Falls back to skipping if GEMINI_API_KEY is not set.
    """
    api_key = GEMINI_API_KEY or ANTHROPIC_API_KEY
    if not api_key:
        print(f"\n[{session_label}] No GEMINI_API_KEY — skipping.")
        logger.info(f"{session_label}: skipped (no API key)")
        return

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    # Refresh from the broker first: orders may have filled since the last session.
    try:
        open_orders = get_portfolio().get("open_orders")
    except Exception as exc:
        logger.warning(f"Could not refresh portfolio from broker: {exc}")
        open_orders = None

    # Inject local portfolio state so model doesn't need to call get_portfolio
    portfolio_brief = get_portfolio_summary()
    if portfolio_brief:
        user_prompt = user_prompt + portfolio_brief
    user_prompt = user_prompt + format_open_orders(open_orders)

    gemini_tools = convert_tools_to_gemini(tools)
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        tools=gemini_tools,
        temperature=0.2,
    )

    contents = [types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])]
    logger.info(f"{session_label} session started")

    while True:
        response = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=config,
        )

        if response.candidates and response.candidates[0].content:
            contents.append(response.candidates[0].content)

        if response.text:
            print(f"\n[{session_label}] {response.text}", flush=True)
            logger.info(f"{session_label}: {response.text}")

        function_calls = response.function_calls
        if function_calls:
            tool_response_parts = []
            for fc in function_calls:
                tool_name = fc.name
                tool_args = dict(fc.args) if fc.args else {}
                print(f"\n[Tool] {tool_name}({tool_args})")
                result_str = execute_tool(tool_name, tool_args, tool_map)
                print(f"[Result] {result_str}")
                logger.info(f"Tool={tool_name} input={tool_args} result={result_str}")

                try:
                    res_payload = json.loads(result_str)
                    if not isinstance(res_payload, dict):
                        res_payload = {"result": res_payload}
                except Exception:
                    res_payload = {"result": result_str}

                tool_response_parts.append(
                    types.Part.from_function_response(name=tool_name, response=res_payload)
                )

            contents.append(types.Content(role="user", parts=tool_response_parts))
        else:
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
