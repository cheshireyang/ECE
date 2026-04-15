"""
Code Sandbox – Layer 3 verification (L1 source).
Extracts Python code from a claim and executes it in an isolated subprocess.
"""
import logging
import re
import subprocess
import textwrap

logger = logging.getLogger(__name__)

# Patterns to extract code from a claim string
_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)
_REPL_RE = re.compile(r"((?:>>> .+\n?)+)", re.MULTILINE)

_TIMEOUT = 10  # seconds


def run(claim: str) -> dict:
    """
    Extract Python code from *claim* and execute it.

    Returns::

        {
          "executed": bool,      # False if no code was found
          "success": bool,
          "code": str,
          "stdout": str,
          "stderr": str,
        }
    """
    code = _extract_code(claim)
    if not code:
        return {"executed": False, "success": False, "code": "", "stdout": "", "stderr": ""}

    try:
        result = subprocess.run(
            ["python3", "-c", code],
            capture_output=True,
            text=True,
            timeout=_TIMEOUT,
        )
        return {
            "executed": True,
            "success": result.returncode == 0,
            "code": code[:300],
            "stdout": result.stdout[:500],
            "stderr": result.stderr[:300],
        }
    except subprocess.TimeoutExpired:
        logger.warning("Code sandbox timed out after %ds", _TIMEOUT)
        return {
            "executed": True, "success": False, "code": code[:300],
            "stdout": "", "stderr": f"Execution timed out after {_TIMEOUT}s",
        }
    except Exception as exc:
        logger.warning("Code sandbox error: %s", exc)
        return {
            "executed": True, "success": False, "code": code[:300],
            "stdout": "", "stderr": str(exc),
        }


def _extract_code(text: str) -> str:
    """Return the first runnable Python snippet found in *text*, or ''."""
    # 1. Fenced code block ```python ... ```
    m = _FENCE_RE.search(text)
    if m:
        return textwrap.dedent(m.group(1)).strip()

    # 2. REPL-style lines  >>> stmt
    m = _REPL_RE.search(text)
    if m:
        lines = [
            line[4:]  # strip ">>> "
            for line in m.group(1).splitlines()
            if line.startswith(">>> ")
        ]
        return "\n".join(lines).strip()

    return ""
