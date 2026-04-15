"""
Verification Tool Router – selects which tools to run for a given claim.
Follows the routing table in design doc §4.3.
"""
import re

# ── Keyword patterns ─────────────────────────────────────────────────────────

_CODE_RE = re.compile(
    r"```|>>> |def\s+\w|class\s+\w|import\s+\w|#include|"
    r"代码|执行|运行|程序|脚本|函数|算法|复杂度",
    re.IGNORECASE,
)

_ACADEMIC_RE = re.compile(
    r"论文|研究|实验|paper|study|experiment|survey|"
    r"arXiv|doi:|published|citation|journal|conference|"
    r"发表|引用|期刊|会议",
    re.IGNORECASE,
)

_REALTIME_RE = re.compile(
    r"价格|汇率|股价|price|exchange rate|stock|weather|天气|"
    r"最新版本|latest version|current|实时|今日|today",
    re.IGNORECASE,
)

_MATH_RE = re.compile(
    r"定理|证明|公式|theorem|proof|equation|derivation|"
    r"O\(|Ω\(|Θ\(",
    re.IGNORECASE,
)


def select_tools(claim: str) -> list[str]:
    """
    Return an ordered list of tool names to run for *claim*.

    Tool names: "code_sandbox", "arxiv", "semantic_scholar", "web_search"
    """
    tools: list[str] = []

    if _CODE_RE.search(claim):
        tools.append("code_sandbox")

    if _ACADEMIC_RE.search(claim) or _MATH_RE.search(claim):
        tools.extend(["arxiv", "semantic_scholar"])

    # Web search: always add as fallback, or for realtime / factual claims
    if _REALTIME_RE.search(claim) or not tools:
        tools.append("web_search")
    elif "web_search" not in tools:
        tools.append("web_search")      # add for cross-validation

    return tools
