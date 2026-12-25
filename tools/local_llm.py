"""
Local LLM Analyst — runs on this machine via Ollama.

Provides intelligent analysis that Python rules can't do:
  - Nuanced fundamental + technical + news synthesis
  - Real sentiment analysis on headlines
  - Pattern recognition beyond rigid thresholds
  - Second-opinion gate before trades execute

Runs 24/7 for FREE — no API costs, no rate limits, no token charges.
The model is OLLAMA_MODEL in .env. The default, gemma4:12b, fits in 16GB of memory.
Avoid code models: qwen3-coder:30b rejected every trade with generic
"overvalued" reasoning.
"""

import json
import logging
import time

import requests

from config.settings import OLLAMA_MODEL

logger = logging.getLogger("local_llm")

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = OLLAMA_MODEL
TIMEOUT = 120  # seconds — includes loading the model on the first call
CONTEXT_TOKENS = 8192  # prompt + answer. The model's own default (131072) fills a 16GB Mac's memory


def _choice(*values: str) -> dict:
    return {"type": "string", "enum": list(values)}


def _json_schema(**properties) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties)}


# Ollama forces replies into these shapes, so they always parse.
_FRACTION = {"type": "number", "minimum": 0, "maximum": 1}
_TEXT_LIST = {"type": "array", "items": {"type": "string"}, "maxItems": 3}
_ANALYSIS_SCHEMA = _json_schema(
    reasoning={"type": "string"},
    verdict=_choice("STRONG_BUY", "BUY", "HOLD", "SELL", "STRONG_SELL", "AVOID"),
    confidence=_FRACTION, catalysts=_TEXT_LIST, risks=_TEXT_LIST,
    is_value_trap={"type": "boolean"}, moat_intact={"type": "boolean"},
    news_sentiment=_choice("bullish", "bearish", "neutral", "no_news"),
)
_OPINION_SCHEMA = _json_schema(
    reasoning={"type": "string"}, red_flags=_TEXT_LIST,
    approve={"type": "boolean"},
    suggestion=_choice("proceed", "reduce_size", "wait", "skip"),
)

# Cache to avoid re-analyzing the same stock within a cycle
_cache: dict[str, tuple[float, dict]] = {}
_CACHE_TTL = 300  # 5 minutes


def _query_llm(prompt: str, max_tokens: int = 1024, schema: dict | None = None) -> str | None:
    """Send a prompt to the local Ollama model and return the response text."""
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "prompt": prompt,
                "stream": False,
                "think": False,  # otherwise hidden reasoning can use up max_tokens
                **({"format": schema} if schema else {}),
                "options": {
                    "num_predict": max_tokens,
                    "num_ctx": CONTEXT_TOKENS,
                    "temperature": 0.3,  # low temp for analytical precision
                },
            },
            timeout=TIMEOUT,
        )
        if resp.status_code == 200:
            data = resp.json()
            return data.get("response", "").strip()
        else:
            logger.warning(f"Ollama returned status {resp.status_code}")
            return None
    except requests.exceptions.ConnectionError:
        logger.warning("Ollama not running — skipping local LLM analysis")
        return None
    except requests.exceptions.Timeout:
        logger.warning("Ollama timed out")
        return None
    except Exception as e:
        logger.warning(f"Local LLM query failed: {e}")
        return None


def analyze_stock(symbol: str, fundamentals: dict, technicals: dict,
                  news: list[str] = None, health_grade: str = None,
                  health_score: int = None) -> dict | None:
    """
    Run deep analysis on a single stock using the local LLM.

    Combines fundamentals + technicals + news into a coherent research note.
    Returns a structured dict with verdict, confidence, reasoning, and catalysts.

    Parameters
    ----------
    symbol : str
        Ticker symbol
    fundamentals : dict
        From get_fundamental_health() — pillars, score, grade
    technicals : dict
        RSI, MACD, SMA-20, SMA-50, price
    news : list[str]
        Recent headline strings (optional)
    health_grade : str
        A/B/C/D/F
    health_score : int
        0-100
    """
    now = time.time()
    if symbol in _cache:
        ts, result = _cache[symbol]
        if now - ts < _CACHE_TTL:
            return result

    # Build the prompt
    news_section = ""
    if news:
        headlines = "\n".join(f"  - {h}" for h in news[:8])
        news_section = f"\nRecent news:\n{headlines}"

    pillar_details = ""
    if fundamentals and "pillars" in fundamentals:
        for pillar, data in fundamentals["pillars"].items():
            if isinstance(data, dict) and "details" in data:
                details_str = "; ".join(data["details"][:3])
                pillar_details += f"  {pillar}: {data.get('score', '?')}/25 — {details_str}\n"

    prompt = f"""You are a senior equity research analyst. Analyze this stock and give a trading verdict.
Be concise, specific, and actionable. No fluff.

STOCK: {symbol}
Fundamental Health: Grade {health_grade or '?'} ({health_score or '?'}/100)
{pillar_details}
Technical Indicators:
  Price: ${technicals.get('price', '?')}
  RSI: {technicals.get('rsi', '?')}
  MACD: {technicals.get('macd', '?')} (signal: {technicals.get('macd_signal', '?')})
  SMA-20: {technicals.get('sma20', '?')}
  SMA-50: {technicals.get('sma50', '?')}
{news_section}

Respond in this EXACT JSON format (no markdown, no extra text):
{{
  "verdict": "STRONG_BUY" or "BUY" or "HOLD" or "SELL" or "STRONG_SELL" or "AVOID",
  "confidence": 0.0 to 1.0,
  "reasoning": "one sentence — why this verdict",
  "catalysts": ["catalyst 1", "catalyst 2"],
  "risks": ["risk 1", "risk 2"],
  "is_value_trap": true or false,
  "moat_intact": true or false,
  "news_sentiment": "bullish" or "bearish" or "neutral" or "no_news"
}}"""

    response = _query_llm(prompt, max_tokens=512, schema=_ANALYSIS_SCHEMA)
    if not response:
        return None

    # Parse JSON from response
    try:
        # Try to extract JSON from response (LLM might add extra text)
        start = response.find("{")
        end = response.rfind("}") + 1
        if start >= 0 and end > start:
            result = json.loads(response[start:end])
            result["symbol"] = symbol
            result["model"] = MODEL
            result["source"] = "local_llm"
            _cache[symbol] = (now, result)
            logger.info(
                f"LLM analysis {symbol}: {result.get('verdict')} "
                f"conf={result.get('confidence', 0):.2f} "
                f"trap={result.get('is_value_trap')} moat={result.get('moat_intact')}"
            )
            return result
    except json.JSONDecodeError:
        logger.warning(f"Failed to parse LLM response for {symbol}: {response[:200]}")

    return None


def analyze_sentiment(headlines: list[str]) -> dict | None:
    """
    Analyze a batch of news headlines for market sentiment.
    Returns overall sentiment, key themes, and actionable signals.
    """
    if not headlines:
        return None

    headlines_text = "\n".join(f"  {i+1}. {h}" for i, h in enumerate(headlines[:15]))

    prompt = f"""You are a market sentiment analyst. Analyze these headlines and extract trading signals.
Be specific about which stocks or sectors are affected.

Headlines:
{headlines_text}

Respond in this EXACT JSON format:
{{
  "overall_sentiment": "bullish" or "bearish" or "mixed" or "neutral",
  "fear_level": "low" or "moderate" or "high" or "panic",
  "key_themes": ["theme 1", "theme 2", "theme 3"],
  "actionable_signals": [
    {{"sector_or_stock": "name", "signal": "bullish/bearish", "reason": "why"}}
  ],
  "crowd_behavior": "rational" or "fearful" or "greedy" or "panicking"
}}"""

    response = _query_llm(prompt, max_tokens=512)
    if not response:
        return None

    try:
        start = response.find("{")
        end = response.rfind("}") + 1
        if start >= 0 and end > start:
            result = json.loads(response[start:end])
            result["source"] = "local_llm"
            result["headline_count"] = len(headlines)
            return result
    except json.JSONDecodeError:
        logger.warning(f"Failed to parse sentiment response: {response[:200]}")

    return None


def second_opinion(symbol: str, proposed_action: str, conviction: float,
                   reasoning: str, health_grade: str = "B",
                   rsi: float = 50) -> dict | None:
    """
    Second-opinion gate — the local LLM reviews a proposed trade before execution.

    Returns whether it agrees, disagrees, or wants to modify the trade.
    This catches blind spots in the rule-based system.

    The model is not shown the conviction. Fixed rules set it on a 0.15-0.50 scale, and
    the model counted low scores against a trade even when told that scale.
    """
    prompt = f"""You are a risk-aware trading supervisor. The automated system proposes this trade:

Symbol: {symbol}
Proposed Action: {proposed_action}
Reasoning: {reasoning}
Fundamental Grade: {health_grade}
RSI: {rsi}

Should this trade proceed? Judge the evidence:
1. Is the reasoning sound or is it pattern-matching without real insight?
2. Is this a value trap (cheap for a reason)?
3. Any red flags the system might be missing?

Risk rules already keep every order small. Suggest "reduce_size" only for a specific,
serious risk in the evidence above, not because some information is missing.

Respond in this EXACT JSON format:
{{
  "approve": true or false,
  "reasoning": "one sentence — why approve or reject",
  "red_flags": ["flag 1"] or [],
  "suggestion": "proceed" or "reduce_size" or "wait" or "skip"
}}"""

    response = _query_llm(prompt, max_tokens=512, schema=_OPINION_SCHEMA)
    if not response:
        return None

    try:
        start = response.find("{")
        end = response.rfind("}") + 1
        if start >= 0 and end > start:
            result = json.loads(response[start:end])
            result["symbol"] = symbol
            result["source"] = "local_llm"
            logger.info(
                f"Second opinion {symbol} {proposed_action}: "
                f"{'APPROVED' if result.get('approve') else 'REJECTED'} — "
                f"{result.get('suggestion', '?')}"
            )
            return result
    except json.JSONDecodeError:
        logger.warning(f"Failed to parse second opinion for {symbol}")

    return None


def batch_analyze(stocks_data: list[dict]) -> list[dict]:
    """
    Analyze multiple stocks in one batch. Each entry in stocks_data should have:
      symbol, technicals (dict), fundamentals (dict), news (list, optional)

    Returns list of analysis results (skips failures).
    """
    results = []
    for stock in stocks_data:
        symbol = stock.get("symbol", "?")
        try:
            result = analyze_stock(
                symbol=symbol,
                fundamentals=stock.get("fundamentals", {}),
                technicals=stock.get("technicals", {}),
                news=stock.get("news"),
                health_grade=stock.get("health_grade"),
                health_score=stock.get("health_score"),
            )
            if result:
                results.append(result)
        except Exception as e:
            logger.debug(f"Batch analysis failed for {symbol}: {e}")
    return results


def is_available() -> bool:
    """Check if Ollama is running and MODEL itself is installed (not just another size of it)."""
    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=5)
        if resp.status_code == 200:
            models = resp.json().get("models", [])
            wanted = MODEL if ":" in MODEL else f"{MODEL}:latest"
            return any(m.get("name") == wanted for m in models)
        return False
    except Exception:
        return False
