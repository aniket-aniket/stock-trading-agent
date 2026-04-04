"""
Code Review via Local LLM (Ollama) — reviews code changes before they're applied.

Uses the same Ollama infrastructure as local_llm.py (qwen3-coder:30b on RTX 5090).
Zero API cost — runs entirely on local GPU.

Usage:
    from tools.code_reviewer import review_code, review_diff

    # Review a single file
    result = review_code("tools/broker.py")

    # Review a git diff
    result = review_diff()  # reviews uncommitted changes

    # Review from CLI
    python -m tools.code_reviewer [file_or_diff]
"""

import json
import logging
import os
import subprocess
import sys

import requests

logger = logging.getLogger("code_reviewer")

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen3-coder:30b"
TIMEOUT = 180  # longer timeout for code review (larger context)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _query_ollama(prompt: str, max_tokens: int = 2048) -> str | None:
    """Send prompt to local Ollama and return response."""
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_predict": max_tokens,
                    "temperature": 0.2,  # low temp for precise review
                },
            },
            timeout=TIMEOUT,
        )
        if resp.status_code == 200:
            return resp.json().get("response", "").strip()
        else:
            logger.warning(f"Ollama returned {resp.status_code}")
            return None
    except requests.exceptions.ConnectionError:
        logger.warning("Ollama not running — code review skipped")
        return None
    except Exception as e:
        logger.warning(f"Ollama query failed: {e}")
        return None


def is_available() -> bool:
    """Check if Ollama is running and the model is loaded."""
    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=5)
        if resp.status_code == 200:
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            return any(MODEL.split(":")[0] in m for m in models)
    except Exception:
        pass
    return False


def review_code(file_path: str) -> dict:
    """
    Review a single file for quality, security, and correctness.

    Returns:
        {
            "reviewed": True/False,
            "file": str,
            "issues": [{"severity": "high/medium/low", "line": int, "description": str}],
            "security": [str],  # security concerns
            "suggestions": [str],  # improvement suggestions
            "verdict": "approve" | "needs_changes" | "critical_issues",
            "summary": str,
        }
    """
    if not is_available():
        return {"reviewed": False, "reason": "Ollama not available", "file": file_path}

    # Read the file
    abs_path = os.path.join(_ROOT, file_path) if not os.path.isabs(file_path) else file_path
    if not os.path.exists(abs_path):
        return {"reviewed": False, "reason": f"File not found: {abs_path}", "file": file_path}

    with open(abs_path, "r", encoding="utf-8") as f:
        code = f.read()

    # Truncate if too long (model context limits)
    if len(code) > 15000:
        code = code[:15000] + "\n\n... (truncated)"

    prompt = f"""Review this Python code for:
1. **Security issues** — secrets in code, injection risks, unsafe file operations, hardcoded credentials
2. **Bug risks** — race conditions, unhandled exceptions, resource leaks, off-by-one errors
3. **Code quality** — dead code, complexity, naming, obvious improvements
4. **Trading-specific** — financial calculation precision, risk management gaps, data validation

File: {file_path}

```python
{code}
```

Respond in JSON format:
{{
    "issues": [{{"severity": "high|medium|low", "line": <approx_line>, "description": "<issue>"}}],
    "security": ["<security concern if any>"],
    "suggestions": ["<improvement suggestion>"],
    "verdict": "approve|needs_changes|critical_issues",
    "summary": "<one paragraph summary>"
}}

Be specific. If the code is clean, say so. Focus on real issues, not style nitpicks."""

    response = _query_ollama(prompt, max_tokens=2048)
    if not response:
        return {"reviewed": False, "reason": "LLM returned empty response", "file": file_path}

    # Parse JSON from response
    try:
        # Try to extract JSON from the response (LLM might wrap it in markdown)
        json_str = response
        if "```json" in json_str:
            json_str = json_str.split("```json")[1].split("```")[0]
        elif "```" in json_str:
            json_str = json_str.split("```")[1].split("```")[0]

        result = json.loads(json_str.strip())
        result["reviewed"] = True
        result["file"] = file_path
        return result
    except json.JSONDecodeError:
        return {
            "reviewed": True,
            "file": file_path,
            "raw_review": response,
            "verdict": "needs_manual_review",
            "summary": "LLM returned non-JSON review — see raw_review field",
        }


def review_diff(diff_text: str = None) -> dict:
    """
    Review a git diff for quality and security.

    If diff_text is None, gets the current uncommitted diff from git.

    Returns same format as review_code but with diff context.
    """
    if not is_available():
        return {"reviewed": False, "reason": "Ollama not available"}

    if diff_text is None:
        try:
            result = subprocess.run(
                ["git", "diff", "HEAD"],
                capture_output=True, text=True, cwd=_ROOT, timeout=10,
            )
            diff_text = result.stdout.strip()
            if not diff_text:
                # Try staged changes
                result = subprocess.run(
                    ["git", "diff", "--cached"],
                    capture_output=True, text=True, cwd=_ROOT, timeout=10,
                )
                diff_text = result.stdout.strip()
        except Exception as e:
            return {"reviewed": False, "reason": f"Could not get git diff: {e}"}

    if not diff_text:
        return {"reviewed": False, "reason": "No changes to review"}

    # Truncate long diffs
    if len(diff_text) > 12000:
        diff_text = diff_text[:12000] + "\n\n... (diff truncated)"

    prompt = f"""Review this code diff for a stock trading application. Check for:
1. **Security** — exposed secrets, API keys, injection risks, unsafe operations
2. **Bugs** — logic errors, edge cases, broken error handling
3. **Trading risks** — incorrect calculations, missing risk checks, position sizing errors
4. **Regressions** — does this change break existing behavior?

```diff
{diff_text}
```

Respond in JSON format:
{{
    "issues": [{{"severity": "high|medium|low", "file": "<file>", "description": "<issue>"}}],
    "security": ["<security concern if any>"],
    "verdict": "approve|needs_changes|critical_issues",
    "summary": "<one paragraph summary>"
}}

Focus on real problems. Approve if the changes look correct and safe."""

    response = _query_ollama(prompt, max_tokens=2048)
    if not response:
        return {"reviewed": False, "reason": "LLM returned empty response"}

    try:
        json_str = response
        if "```json" in json_str:
            json_str = json_str.split("```json")[1].split("```")[0]
        elif "```" in json_str:
            json_str = json_str.split("```")[1].split("```")[0]

        result = json.loads(json_str.strip())
        result["reviewed"] = True
        return result
    except json.JSONDecodeError:
        return {
            "reviewed": True,
            "raw_review": response,
            "verdict": "needs_manual_review",
            "summary": "LLM returned non-JSON review — see raw_review field",
        }


def review_changes() -> dict:
    """
    Convenience function: review all uncommitted changes.
    Called automatically or manually to gate code quality.
    """
    return review_diff()


# ── CLI entry point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    if not is_available():
        print("Ollama is not running or model not loaded.")
        print(f"Start Ollama and pull the model: ollama pull {MODEL}")
        sys.exit(1)

    if len(sys.argv) > 1:
        target = sys.argv[1]
        if os.path.isfile(target) or os.path.isfile(os.path.join(_ROOT, target)):
            print(f"Reviewing file: {target}")
            result = review_code(target)
        else:
            print(f"Reviewing diff: {target}")
            result = review_diff(target)
    else:
        print("Reviewing uncommitted changes...")
        result = review_changes()

    print(json.dumps(result, indent=2))

    if result.get("verdict") == "critical_issues":
        print("\n!! CRITICAL ISSUES FOUND — do not deploy !!")
        sys.exit(2)
    elif result.get("verdict") == "needs_changes":
        print("\nSuggested changes — review before deploying.")
        sys.exit(1)
    elif result.get("verdict") == "approve":
        print("\nCode review passed.")
        sys.exit(0)
