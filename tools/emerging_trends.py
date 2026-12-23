"""
Emerging Trends Scanner — finds the "next big thing" BEFORE it's mainstream.

Runs every evening. Scans multiple sources for emerging technology themes,
breakthrough sectors, and early investment signals:

  1. Reddit (futurology, technology, singularity, crypto, biotech, energy subs)
  2. Finviz news — sector rotation and unusual sector momentum
  3. SEC EDGAR — new S-1/IPO filings in emerging sectors
  4. GitHub trending — open-source projects signaling tech shifts
  5. Local LLM synthesis — connects the dots across all signals

Historical examples of what this tries to catch early:
  - 2015-2017: Cryptocurrency / blockchain
  - 2019-2022: AI / machine learning
  - 2023-2024: Quantum computing
  - 2024-2025: Agentic AI, humanoid robotics, nuclear/fusion energy
  - ???: What's next?

Output: data/emerging_trends.json + Telegram notification
Zero Gemini API cost — uses web scraping + local LLM only.
"""

import json
import logging
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone

import requests

logger = logging.getLogger("emerging_trends")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA_DIR = os.path.join(_ROOT, "data")
_TRENDS_FILE = os.path.join(_DATA_DIR, "emerging_trends.json")
_TRENDS_HISTORY = os.path.join(_DATA_DIR, "emerging_trends_history.json")

_UA = "EmergingTrendScanner/1.0 (research; contact@example.com)"

# ── Rate limiting ────────────────────────────────────────────────────────────

_LAST_REQUEST: dict[str, float] = {}
_RATE_LIMITS = {
    "reddit.com": 1.5,
    "finviz.com": 1.0,
    "efts.sec.gov": 0.15,
    "github.com": 1.0,
    "arxiv.org": 0.5,
}


def _rate_limit(domain: str) -> None:
    limit = _RATE_LIMITS.get(domain, 0.5)
    last = _LAST_REQUEST.get(domain, 0)
    elapsed = time.time() - last
    if elapsed < limit:
        time.sleep(limit - elapsed)
    _LAST_REQUEST[domain] = time.time()


def _get(url: str, domain: str, **kwargs) -> requests.Response | None:
    _rate_limit(domain)
    headers = kwargs.pop("headers", {})
    headers.setdefault("User-Agent", _UA)
    try:
        resp = requests.get(url, headers=headers, timeout=15, **kwargs)
        resp.raise_for_status()
        return resp
    except Exception as e:
        logger.warning(f"GET {url} failed: {e}")
        return None


# ── Known emerging themes to track ──────────────────────────────────────────

TRACKED_THEMES = {
    "quantum_computing": {
        "keywords": ["quantum computing", "quantum computer", "qubit", "quantum supremacy",
                      "quantum advantage", "quantum error correction", "topological qubit"],
        "tickers": ["IONQ", "RGTI", "QBTS", "QUBT", "GOOG", "IBM", "MSFT"],
        "etfs": ["QTUM"],
    },
    "agentic_ai": {
        "keywords": ["agentic ai", "ai agent", "autonomous agent", "multi-agent",
                      "tool-use ai", "agent framework", "ai workflow", "mcp protocol"],
        "tickers": ["MSFT", "GOOG", "AMZN", "CRM", "PLTR", "AI"],
        "etfs": ["BOTZ", "ROBT"],
    },
    "humanoid_robotics": {
        "keywords": ["humanoid robot", "optimus robot", "figure robot", "bipedal robot",
                      "boston dynamics", "tesla bot", "general purpose robot"],
        "tickers": ["TSLA", "HYND", "ISRG", "ROK", "ABB"],
        "etfs": ["ROBT", "BOTZ"],
    },
    "nuclear_fusion": {
        "keywords": ["nuclear fusion", "fusion energy", "tokamak", "stellarator",
                      "small modular reactor", "SMR", "nuclear renaissance", "advanced nuclear"],
        "tickers": ["SMR", "LEU", "CCJ", "NNE", "OKLO", "VST"],
        "etfs": ["URA", "URNM"],
    },
    "space_economy": {
        "keywords": ["space economy", "satellite internet", "space mining", "orbital",
                      "launch vehicle", "space station", "cislunar", "starship"],
        "tickers": ["RKLB", "ASTS", "LUNR", "RDW", "MNTS", "SPCE"],
        "etfs": ["UFO", "ARKX"],
    },
    "synthetic_biology": {
        "keywords": ["synthetic biology", "gene editing", "CRISPR", "cell therapy",
                      "mRNA", "gene therapy", "biocomputing", "programmable biology"],
        "tickers": ["CRSP", "NTLA", "BEAM", "EDIT", "MRNA", "VERV"],
        "etfs": ["ARKG", "XBI"],
    },
    "brain_computer_interface": {
        "keywords": ["brain computer interface", "BCI", "neuralink", "neural implant",
                      "brain-machine", "neuroprosthetic", "brain reading"],
        "tickers": ["NUVB"],
        "etfs": [],
    },
    "decentralized_energy": {
        "keywords": ["decentralized energy", "virtual power plant", "battery storage",
                      "grid-scale storage", "solid state battery", "sodium battery",
                      "vehicle-to-grid", "V2G", "perovskite solar"],
        "tickers": ["ENPH", "SEDG", "STEM", "QS", "FSLR", "RUN"],
        "etfs": ["TAN", "ICLN", "LIT"],
    },
    "longevity_biotech": {
        "keywords": ["longevity", "anti-aging", "senolytics", "epigenetic clock",
                      "rejuvenation", "life extension", "aging reversal", "GLP-1"],
        "tickers": ["LLY", "NVO", "AMGN", "ABBV"],
        "etfs": ["ARKG"],
    },
}


# ── Source 1: Reddit — future-focused subreddits ───────────────────────────

def _scan_reddit_trends() -> list[dict]:
    """Scan Reddit for emerging technology discussions and sentiment."""
    subreddits = [
        "futurology", "technology", "singularity", "Automate",
        "artificial", "QuantumComputing", "Biotechnology",
        "RenewableEnergy", "SpaceXLounge", "robotics",
        "wallstreetbets", "stocks", "investing",
        "CryptoCurrency", "ethereum",
    ]

    theme_mentions: dict[str, dict] = {}  # theme -> {count, upvotes, posts, sentiment}

    for sub in subreddits:
        try:
            url = f"https://www.reddit.com/r/{sub}/hot.json?limit=50"
            resp = _get(url, "reddit.com")
            if not resp:
                continue

            data = resp.json()
            posts = data.get("data", {}).get("children", [])

            for post in posts:
                pdata = post.get("data", {})
                title = pdata.get("title", "").lower()
                selftext = pdata.get("selftext", "")[:500].lower()
                text = title + " " + selftext
                ups = pdata.get("ups", 0)
                comments = pdata.get("num_comments", 0)

                for theme_id, theme in TRACKED_THEMES.items():
                    for kw in theme["keywords"]:
                        if kw.lower() in text:
                            if theme_id not in theme_mentions:
                                theme_mentions[theme_id] = {
                                    "mentions": 0,
                                    "upvotes": 0,
                                    "comments": 0,
                                    "posts": [],
                                    "subreddits": set(),
                                }
                            tm = theme_mentions[theme_id]
                            tm["mentions"] += 1
                            tm["upvotes"] += ups
                            tm["comments"] += comments
                            tm["subreddits"].add(sub)
                            if len(tm["posts"]) < 5:
                                tm["posts"].append({
                                    "title": pdata.get("title", "")[:120],
                                    "sub": sub,
                                    "ups": ups,
                                    "comments": comments,
                                })
                            break  # one match per theme per post

        except Exception as e:
            logger.warning(f"Reddit scan failed for r/{sub}: {e}")

    # Also scan for NEW buzzwords not in our tracked themes
    new_buzzwords = _detect_new_buzzwords(subreddits[:5])

    results = []
    for theme_id, data in sorted(
        theme_mentions.items(), key=lambda x: x[1]["upvotes"], reverse=True
    ):
        data["subreddits"] = list(data["subreddits"])
        results.append({"theme": theme_id, "source": "reddit", **data})

    return results, new_buzzwords


def _detect_new_buzzwords(subreddits: list) -> list[dict]:
    """
    Detect frequently mentioned novel terms that don't match known themes.
    This is how we catch the NEXT unknown trend.
    """
    # Common words to ignore
    stopwords = {
        "the", "and", "for", "that", "this", "with", "from", "will", "are",
        "was", "has", "have", "been", "would", "could", "about", "their",
        "which", "they", "just", "like", "more", "what", "than", "into",
        "some", "when", "can", "very", "your", "all", "its", "how", "new",
        "people", "first", "also", "most", "one", "two", "year", "years",
        "may", "now", "get", "make", "think", "know", "being", "over",
        "time", "use", "using", "used", "way", "going", "really", "still",
        "even", "much", "these", "other", "after", "only", "world", "many",
        "our", "but", "not", "you", "his", "her", "she", "him", "who",
        "got", "did", "does", "don", "didn", "won", "isn", "shouldn",
    }

    # Collect bigrams (two-word phrases) — better signal than single words
    bigram_counter = Counter()

    for sub in subreddits:
        try:
            url = f"https://www.reddit.com/r/{sub}/hot.json?limit=30"
            resp = _get(url, "reddit.com")
            if not resp:
                continue

            data = resp.json()
            posts = data.get("data", {}).get("children", [])

            for post in posts:
                title = post.get("data", {}).get("title", "").lower()
                words = re.findall(r'[a-z]+', title)
                words = [w for w in words if w not in stopwords and len(w) > 2]
                for i in range(len(words) - 1):
                    bigram = f"{words[i]} {words[i+1]}"
                    bigram_counter[bigram] += 1

        except Exception:
            continue

    # Filter for tech/investment-relevant bigrams
    tech_signals = [
        "computing", "technology", "energy", "battery", "robot", "quantum",
        "neural", "fusion", "space", "genetic", "autonomous", "decentralized",
        "blockchain", "intelligence", "biotech", "nanotech", "semiconductor",
        "chip", "processor", "photonic", "graphene", "superconductor",
    ]

    novel_buzzwords = []
    for bigram, count in bigram_counter.most_common(50):
        if count < 3:
            continue
        # Check if it overlaps with a known theme
        known = any(
            bigram in " ".join(t["keywords"]).lower()
            for t in TRACKED_THEMES.values()
        )
        if known:
            continue
        # Check if it's tech-adjacent
        if any(sig in bigram for sig in tech_signals):
            novel_buzzwords.append({"phrase": bigram, "count": count})

    return novel_buzzwords[:10]


# ── Source 2: GitHub trending — tech shift signals ─────────────────────────

def _scan_github_trends() -> list[dict]:
    """Scan GitHub trending for repos in emerging tech areas."""
    results = []
    try:
        # GitHub doesn't have a trending API, use the search API for recent popular repos
        for theme_id, theme in TRACKED_THEMES.items():
            keywords = theme["keywords"][:3]  # top 3 keywords per theme
            query = " OR ".join(f'"{kw}"' for kw in keywords)
            url = (
                f"https://api.github.com/search/repositories?"
                f"q={requests.utils.quote(query)}&sort=stars&order=desc&per_page=5"
            )
            resp = _get(url, "github.com")
            if not resp:
                continue

            data = resp.json()
            repos = data.get("items", [])
            if repos:
                top = repos[0]
                results.append({
                    "theme": theme_id,
                    "source": "github",
                    "repo": top.get("full_name", ""),
                    "stars": top.get("stargazers_count", 0),
                    "description": (top.get("description") or "")[:150],
                    "language": top.get("language", ""),
                    "recent_repos": len(repos),
                })

    except Exception as e:
        logger.warning(f"GitHub trending scan failed: {e}")

    return results


# ── Source 3: Finviz — sector momentum ─────────────────────────────────────

def _scan_sector_momentum() -> list[dict]:
    """Check Finviz for sector performance to detect rotation into emerging sectors."""
    results = []
    try:
        # Scan Finviz for top gainers in small/mid cap — early movers
        url = "https://finviz.com/screener.ashx?v=111&f=cap_smallover,ta_perf_1wup&ft=4&o=-perf1w"
        headers = {"User-Agent": _UA}
        resp = _get(url, "finviz.com", headers=headers)
        if resp:
            # Extract sector mentions from the page
            text = resp.text
            # Find sector data if available
            sector_pattern = re.findall(
                r'<a[^>]*class="screener-link"[^>]*>([^<]+)</a>', text
            )
            if sector_pattern:
                sector_counts = Counter(sector_pattern)
                for sector, count in sector_counts.most_common(5):
                    if sector in ("Technology", "Healthcare", "Energy",
                                  "Communication Services", "Industrials"):
                        results.append({
                            "sector": sector,
                            "source": "finviz",
                            "signal": "sector_momentum",
                            "strength": count,
                        })
    except Exception as e:
        logger.warning(f"Finviz sector scan failed: {e}")

    return results


# ── Source 4: arXiv — academic research signals ────────────────────────────

def _scan_arxiv_trends() -> list[dict]:
    """Scan arXiv for trending research papers in key areas."""
    results = []
    search_terms = [
        ("quantum computing", "quantum_computing"),
        ("large language model agent", "agentic_ai"),
        ("humanoid robot", "humanoid_robotics"),
        ("nuclear fusion reactor", "nuclear_fusion"),
        ("brain computer interface", "brain_computer_interface"),
        ("synthetic biology CRISPR", "synthetic_biology"),
        ("solid state battery", "decentralized_energy"),
    ]

    for query, theme_id in search_terms:
        try:
            url = (
                f"http://export.arxiv.org/api/query?"
                f"search_query=all:{requests.utils.quote(query)}"
                f"&sortBy=submittedDate&sortOrder=descending&max_results=3"
            )
            resp = _get(url, "arxiv.org")
            if not resp:
                continue

            # Simple XML parsing for paper count and titles
            entries = resp.text.count("<entry>")
            titles = re.findall(r'<title>(.*?)</title>', resp.text)
            # Skip the first title (it's the feed title)
            paper_titles = [t.strip() for t in titles[1:4]]

            if entries > 0:
                results.append({
                    "theme": theme_id,
                    "source": "arxiv",
                    "recent_papers": entries,
                    "titles": paper_titles,
                })

        except Exception as e:
            logger.warning(f"arXiv scan failed for {query}: {e}")

    return results


# ── Local LLM synthesis ──────────────────────────────────────────────────────

def _llm_synthesize(trends_data: dict) -> dict | None:
    """Use local Ollama LLM to synthesize all signals into actionable insights."""
    try:
        from tools.local_llm import _query_llm, is_available
        if not is_available():
            return None

        # Build a concise summary of all signals
        summary_parts = []

        for theme in trends_data.get("themes", []):
            tid = theme["theme_id"]
            reddit = theme.get("reddit_mentions", 0)
            reddit_upvotes = theme.get("reddit_upvotes", 0)
            github = theme.get("github_stars", 0)
            arxiv = theme.get("arxiv_papers", 0)
            summary_parts.append(
                f"- {tid}: Reddit mentions={reddit} upvotes={reddit_upvotes}, "
                f"GitHub stars={github}, arXiv papers={arxiv}"
            )

        buzzwords = trends_data.get("new_buzzwords", [])
        if buzzwords:
            summary_parts.append(
                f"\nNovel buzzwords detected: {', '.join(b['phrase'] for b in buzzwords[:5])}"
            )

        if not summary_parts:
            return None

        prompt = f"""You are a technology trend analyst for an investment fund. Analyze these signals from today's scan:

{chr(10).join(summary_parts)}

Based on these signals, provide:
1. Which theme has the STRONGEST momentum right now? (biggest acceleration)
2. Which theme is EARLIEST stage — most potential for 10x growth?
3. Any theme showing DECLINING interest? (potential to exit positions)
4. Are the novel buzzwords signaling a NEW theme we should track?
5. Top 3 investment actions (specific tickers or ETFs to research)

Respond in JSON:
{{
    "strongest_theme": "theme_id",
    "earliest_stage": "theme_id",
    "declining": "theme_id or null",
    "new_theme_detected": "description or null",
    "investment_actions": ["action1", "action2", "action3"],
    "conviction": 0.0-1.0,
    "summary": "2-3 sentence synthesis"
}}"""

        response = _query_llm(prompt, max_tokens=1024)
        if not response:
            return None

        # Parse JSON
        json_str = response
        if "```json" in json_str:
            json_str = json_str.split("```json")[1].split("```")[0]
        elif "```" in json_str:
            json_str = json_str.split("```")[1].split("```")[0]

        return json.loads(json_str.strip())

    except Exception as e:
        logger.warning(f"LLM synthesis failed: {e}")
        return None


# ── Main scanner ─────────────────────────────────────────────────────────────

def scan_emerging_trends() -> dict:
    """
    Run the full emerging trends scan. Returns structured data + saves to disk.
    Designed to run once per evening (~18:00 ET).
    """
    logger.info("Starting emerging trends scan...")
    start = time.time()

    # Gather signals from all sources
    reddit_trends, new_buzzwords = _scan_reddit_trends()
    github_trends = _scan_github_trends()
    sector_momentum = _scan_sector_momentum()
    arxiv_trends = _scan_arxiv_trends()

    # Consolidate by theme
    theme_scores = {}
    for theme_id in TRACKED_THEMES:
        score = {
            "theme_id": theme_id,
            "tickers": TRACKED_THEMES[theme_id]["tickers"],
            "etfs": TRACKED_THEMES[theme_id]["etfs"],
            "reddit_mentions": 0,
            "reddit_upvotes": 0,
            "reddit_posts": [],
            "reddit_subs": [],
            "github_stars": 0,
            "github_top_repo": "",
            "arxiv_papers": 0,
            "arxiv_titles": [],
        }

        # Reddit signals
        for r in reddit_trends:
            if r["theme"] == theme_id:
                score["reddit_mentions"] = r["mentions"]
                score["reddit_upvotes"] = r["upvotes"]
                score["reddit_posts"] = r["posts"][:3]
                score["reddit_subs"] = r["subreddits"]

        # GitHub signals
        for g in github_trends:
            if g["theme"] == theme_id:
                score["github_stars"] = g["stars"]
                score["github_top_repo"] = g["repo"]

        # arXiv signals
        for a in arxiv_trends:
            if a["theme"] == theme_id:
                score["arxiv_papers"] = a["recent_papers"]
                score["arxiv_titles"] = a["titles"]

        # Composite score (weighted)
        score["composite_score"] = (
            score["reddit_mentions"] * 2 +
            score["reddit_upvotes"] / 100 +
            score["github_stars"] / 1000 +
            score["arxiv_papers"] * 5
        )

        theme_scores[theme_id] = score

    # Sort by composite score
    ranked_themes = sorted(
        theme_scores.values(),
        key=lambda x: x["composite_score"],
        reverse=True,
    )

    result = {
        "scan_date": datetime.now(timezone.utc).isoformat(),
        "themes": ranked_themes,
        "new_buzzwords": new_buzzwords,
        "sector_momentum": sector_momentum,
        "elapsed_seconds": round(time.time() - start, 1),
    }

    # Get LLM synthesis
    llm_analysis = _llm_synthesize(result)
    if llm_analysis:
        result["llm_analysis"] = llm_analysis
        logger.info(f"LLM synthesis: {llm_analysis.get('summary', 'N/A')}")

    # Save to disk
    os.makedirs(_DATA_DIR, exist_ok=True)
    with open(_TRENDS_FILE, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)

    # Append to history (keep last 30 days)
    _append_history(result)

    logger.info(
        f"Emerging trends scan complete in {result['elapsed_seconds']}s — "
        f"top theme: {ranked_themes[0]['theme_id'] if ranked_themes else 'none'}"
    )

    return result


def _append_history(today_result: dict) -> None:
    """Append today's scan to history file for trend-over-trend tracking."""
    try:
        history = []
        if os.path.exists(_TRENDS_HISTORY):
            with open(_TRENDS_HISTORY, "r", encoding="utf-8") as f:
                history = json.load(f)

        # Compact version for history
        compact = {
            "date": today_result["scan_date"],
            "top_themes": [
                {
                    "theme": t["theme_id"],
                    "score": round(t["composite_score"], 1),
                    "reddit": t["reddit_mentions"],
                }
                for t in today_result["themes"][:5]
            ],
            "new_buzzwords": [b["phrase"] for b in today_result.get("new_buzzwords", [])[:5]],
            "llm_summary": (today_result.get("llm_analysis") or {}).get("summary", ""),
        }
        history.append(compact)

        # Keep last 30 days
        history = history[-30:]

        with open(_TRENDS_HISTORY, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, default=str)

    except Exception as e:
        logger.warning(f"History append failed: {e}")


def format_telegram_report(result: dict) -> str:
    """Format the scan result as a Telegram-friendly message."""
    lines = []
    lines.append("EMERGING TRENDS REPORT")
    lines.append(f"Scan: {result['scan_date'][:10]}")
    lines.append(f"Sources: Reddit, GitHub, arXiv, Finviz")
    lines.append("")

    # Top themes
    themes = result.get("themes", [])
    active_themes = [t for t in themes if t["composite_score"] > 0]

    if active_themes:
        lines.append("TOP EMERGING THEMES:")
        for i, t in enumerate(active_themes[:5], 1):
            tid = t["theme_id"].replace("_", " ").title()
            lines.append(
                f"  {i}. {tid} (score: {t['composite_score']:.0f})"
            )
            if t["reddit_mentions"] > 0:
                lines.append(f"     Reddit: {t['reddit_mentions']} mentions, {t['reddit_upvotes']} upvotes")
            if t["github_stars"] > 0:
                lines.append(f"     GitHub: {t['github_stars']} stars ({t['github_top_repo']})")
            if t["arxiv_papers"] > 0:
                lines.append(f"     arXiv: {t['arxiv_papers']} recent papers")
            tickers = t.get("tickers", [])
            etfs = t.get("etfs", [])
            if tickers or etfs:
                lines.append(f"     Tickers: {', '.join(tickers[:5])}")
                if etfs:
                    lines.append(f"     ETFs: {', '.join(etfs)}")
            lines.append("")

    # New buzzwords
    buzzwords = result.get("new_buzzwords", [])
    if buzzwords:
        lines.append("NEW BUZZWORDS DETECTED:")
        for b in buzzwords[:5]:
            lines.append(f"  - \"{b['phrase']}\" ({b['count']} mentions)")
        lines.append("")

    # LLM analysis
    llm = result.get("llm_analysis")
    if llm:
        lines.append("AI ANALYSIS:")
        lines.append(f"  Strongest: {(llm.get('strongest_theme') or 'N/A').replace('_', ' ').title()}")
        lines.append(f"  Earliest stage: {(llm.get('earliest_stage') or 'N/A').replace('_', ' ').title()}")
        if llm.get("new_theme_detected"):
            lines.append(f"  NEW THEME: {llm['new_theme_detected']}")
        if llm.get("investment_actions"):
            lines.append("  Actions:")
            for a in llm["investment_actions"][:3]:
                lines.append(f"    - {a}")
        lines.append(f"  Conviction: {llm.get('conviction', 0):.0%}")
        lines.append(f"  {llm.get('summary', '')}")

    # Sector momentum
    sectors = result.get("sector_momentum", [])
    if sectors:
        lines.append("")
        lines.append("SECTOR MOMENTUM:")
        for s in sectors[:3]:
            lines.append(f"  {s['sector']}: strength={s['strength']}")

    lines.append(f"\nScan time: {result.get('elapsed_seconds', 0):.0f}s")
    return "\n".join(lines)


# ── CLI entry point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(message)s")
    result = scan_emerging_trends()
    report = format_telegram_report(result)
    print(report)
