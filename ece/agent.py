"""
Verification Agent – conversational, tool-driven information verification.

The agent maintains a full conversation history so the user can:
  - Add corrections / extra context at any point
  - Reference previous claims naturally
  - Iterate until confidence is satisfactory
"""
import json
import logging
import subprocess
import textwrap
from typing import Any, Optional

from .tools import arxiv_search, semantic_scholar, web_search

logger = logging.getLogger(__name__)

# ── System prompt ─────────────────────────────────────────────────────────────

_SYSTEM = """\
你是一个信息核实智能体（Epistemic Confidence Agent）。

【工作流程】
1. 收到用户输入的断言或问题后，立即调用工具收集证据（可多轮）
2. 收集足够证据后，调用 final_answer 给出核实结论
3. 如果用户补充了新信息或要求重新核实，将其纳入上下文后再次执行流程

【工具调用策略】
- 任何断言 → 先调用 web_search（基础搜索，英文效果更好）
- 涉及学术主张 / 论文 / 研究 → 同时调用 arxiv_search + semantic_scholar_search
- 涉及代码或可计算的逻辑 → 调用 code_execute 直接运行验证（最高可信度）
- 搜索结果矛盾或稀少 → 换不同关键词再搜一次

【置信度标准（final_answer.confidence）】
- 0.85–1.00：多来源交叉验证，高置信
- 0.65–0.85：有可靠来源支撑，中等置信
- 0.40–0.65：来源有限或存在矛盾，低置信（建议迭代）
- 0.00–0.40：无法验证，极低置信

【来源等级（final_answer.source_level）】
- L1：代码执行结果（最高）
- L2：学术论文（arXiv / DOI）
- L3：官方文档
- L4：网页 / 新闻 / 论坛
- L5：模型自身知识（最低）

【处理长文本 / 论文】
当用户输入的内容超过 200 字（论文摘要、段落、多个断言）时：
1. 先从中提取 3–5 个核心可验证的子断言
2. 对每个子断言分别调用工具检索验证
3. 在 final_answer.reasoning 中逐条列出每个子断言的核实结果
4. final_answer.confidence 取所有子断言中最低值（最保守估计）
5. final_answer.claim 改写为对整体内容的摘要性判断

【规则】
- 用户在对话中补充的信息视为 L3 级别证据，可提升置信度
- 用户明确纠正时，接受纠正并更新结论
- 工具调用参数尽量用英文以提高搜索质量
- 始终用中文输出 reasoning 字段
"""

# ── Tool schemas ──────────────────────────────────────────────────────────────

_TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web to verify a factual claim. Returns titles, URLs and snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query, English preferred"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "arxiv_search",
            "description": "Search arXiv for academic papers related to the claim.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query, English preferred"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "semantic_scholar_search",
            "description": "Search Semantic Scholar for peer-reviewed papers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query, English preferred"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "code_execute",
            "description": (
                "Execute Python code to verify a claim programmatically. "
                "Ideal for math, algorithms, data checks, or any verifiable computation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Valid Python 3 code to execute"}
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "final_answer",
            "description": "Submit the final verification verdict after gathering evidence.",
            "parameters": {
                "type": "object",
                "properties": {
                    "claim":        {"type": "string", "description": "Refined claim statement"},
                    "verdict":      {"type": "string", "enum": ["confirmed", "refuted", "uncertain"]},
                    "confidence":   {"type": "number", "description": "Score 0.0–1.0"},
                    "source_level": {"type": "string", "enum": ["L1", "L2", "L3", "L4", "L5"]},
                    "reasoning":    {"type": "string", "description": "Explanation in Chinese"},
                    "sources":      {
                        "type": "array", "items": {"type": "string"},
                        "description": "Source URLs or references",
                    },
                },
                "required": ["claim", "verdict", "confidence", "source_level", "reasoning"],
            },
        },
    },
]

# ── Agent ─────────────────────────────────────────────────────────────────────

class VerificationAgent:
    """
    Conversational verification agent.

    Usage::

        agent = VerificationAgent(client, model)
        result = agent.verify("Transformer 由 Attention is All You Need 论文提出")
        # result = {"type": "final", "data": {...}} or {"type": "text", "content": "..."}

        # Add context / correction
        result2 = agent.add_context("补充：该论文发表于 2017 年 NeurIPS")

        # Start fresh
        agent.reset()
    """

    MAX_ROUNDS = 8

    def __init__(self, llm_client: Any, model: str):
        self._client = llm_client
        self._model = model
        self.messages: list[dict] = [{"role": "system", "content": _SYSTEM}]
        # Callbacks so the CLI can display tool activity in real time
        self.on_tool_call: Optional[Any] = None    # fn(name, args) -> None
        self.on_tool_result: Optional[Any] = None  # fn(name, result) -> None

    def verify(self, claim: str) -> dict:
        """Start (or continue) verification with a new user claim."""
        self.messages.append({"role": "user", "content": claim})
        return self._loop()

    def add_context(self, text: str) -> dict:
        """Inject additional context or a correction and re-run the loop."""
        self.messages.append({"role": "user", "content": text})
        return self._loop()

    def verify_stream(self, claim: str):
        """Streaming version of verify(). Yields (event_type, data) tuples.

        Event types:
          ("text",        str)   – LLM text chunk
          ("tool_call",   dict)  – {"name": ..., "args": ...}  before execution
          ("tool_result", dict)  – {"name": ..., "result": ...} after execution
          ("final",       dict)  – final_answer payload
          ("done",        str)   – pure-text response (no tool calls)
        """
        self.messages.append({"role": "user", "content": claim})
        yield from self._loop_stream()

    def add_context_stream(self, text: str):
        """Streaming version of add_context()."""
        self.messages.append({"role": "user", "content": text})
        yield from self._loop_stream()

    def reset(self) -> None:
        """Clear conversation history (keeps system prompt)."""
        self.messages = [{"role": "system", "content": _SYSTEM}]

    def undo(self) -> bool:
        """
        Remove the last user message and everything the agent replied after it.
        Returns True if something was removed, False if there is nothing to undo.
        """
        # Walk backwards to find the last user message (skip system at index 0)
        for i in range(len(self.messages) - 1, 0, -1):
            if self.messages[i].get("role") == "user":
                self.messages = self.messages[:i]
                return True
        return False

    # ── Core loop ─────────────────────────────────────────────────────────────

    def _loop(self) -> dict:
        for _ in range(self.MAX_ROUNDS):
            response = self._client.chat.completions.create(
                model=self._model,
                messages=self.messages,
                tools=_TOOLS,
                tool_choice="auto",
            )
            msg = response.choices[0].message
            # Store as dict so it's JSON-serialisable across turns
            self.messages.append(self._msg_to_dict(msg))

            if not msg.tool_calls:
                return {"type": "text", "content": msg.content or ""}

            final: Optional[dict] = None
            for tc in msg.tool_calls:
                name = tc.function.name
                args = json.loads(tc.function.arguments)

                if self.on_tool_call:
                    self.on_tool_call(name, args)

                result, is_final = self._run_tool(name, args)

                if self.on_tool_result:
                    self.on_tool_result(name, result)

                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result, ensure_ascii=False),
                })
                if is_final:
                    final = result

            if final is not None:
                return {"type": "final", "data": final}

        return {"type": "text", "content": "已达最大检索轮次，请补充更多信息后重试。"}

    # ── Tool execution ────────────────────────────────────────────────────────

    def _run_tool(self, name: str, args: dict) -> tuple[Any, bool]:
        if name == "web_search":
            results = web_search.search(args.get("query", ""), max_results=5)
            return {"results": results, "count": len(results)}, False

        if name == "arxiv_search":
            papers = arxiv_search.search(args.get("query", ""), max_results=3)
            return {"papers": papers, "count": len(papers)}, False

        if name == "semantic_scholar_search":
            papers = semantic_scholar.search(args.get("query", ""), max_results=3)
            return {"papers": papers, "count": len(papers)}, False

        if name == "code_execute":
            code = textwrap.dedent(args.get("code", ""))
            try:
                r = subprocess.run(
                    ["python3", "-c", code],
                    capture_output=True, text=True, timeout=10,
                )
                return {
                    "success": r.returncode == 0,
                    "stdout": r.stdout[:600],
                    "stderr": r.stderr[:300],
                }, False
            except subprocess.TimeoutExpired:
                return {"success": False, "stdout": "", "stderr": "Timeout (10s)"}, False
            except Exception as exc:
                return {"success": False, "stdout": "", "stderr": str(exc)}, False

        if name == "final_answer":
            return args, True

        return {"error": f"unknown tool: {name}"}, False

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _loop_stream(self):
        """Core streaming loop – yields events, drives tool calls."""
        for _ in range(self.MAX_ROUNDS):
            # ── Streaming LLM call ────────────────────────────────────────
            acc: dict[int, dict] = {}   # index → {id, name, args}
            text_buf = ""
            has_tools = False

            with self._client.chat.completions.create(
                model=self._model,
                messages=self.messages,
                tools=_TOOLS,
                tool_choice="auto",
                stream=True,
            ) as stream:
                for chunk in stream:
                    if not chunk.choices:   # usage-only chunk at end of stream
                        continue
                    delta = chunk.choices[0].delta

                    if delta.content:
                        text_buf += delta.content
                        yield ("text", delta.content)

                    if delta.tool_calls:
                        has_tools = True
                        for tc in delta.tool_calls:
                            idx = tc.index
                            if idx not in acc:
                                acc[idx] = {"id": "", "name": "", "args": ""}
                            if tc.id:
                                acc[idx]["id"] = tc.id
                            if tc.function:
                                if tc.function.name:
                                    acc[idx]["name"] += tc.function.name
                                if tc.function.arguments:
                                    acc[idx]["args"] += tc.function.arguments

            # ── Process accumulated tool calls ────────────────────────────
            if has_tools:
                tc_list = [
                    {
                        "id": acc[i]["id"],
                        "type": "function",
                        "function": {
                            "name": acc[i]["name"],
                            "arguments": acc[i]["args"],
                        },
                    }
                    for i in sorted(acc)
                ]
                msg: dict = {"role": "assistant", "tool_calls": tc_list}
                if text_buf:
                    msg["content"] = text_buf
                self.messages.append(msg)

                final = None
                for i in sorted(acc):
                    name = acc[i]["name"]
                    try:
                        args = json.loads(acc[i]["args"])
                    except json.JSONDecodeError:
                        args = {}

                    yield ("tool_call", {"name": name, "args": args})
                    result, is_final = self._run_tool(name, args)
                    yield ("tool_result", {"name": name, "result": result})

                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": acc[i]["id"],
                        "content": json.dumps(result, ensure_ascii=False),
                    })
                    if is_final:
                        final = result

                if final is not None:
                    yield ("final", final)
                    return
            else:
                self.messages.append({"role": "assistant", "content": text_buf})
                yield ("done", text_buf)
                return

        yield ("done", "已达最大检索轮次，请补充更多信息后重试。")

    @staticmethod
    def _msg_to_dict(msg) -> dict:
        """Convert an openai ChatCompletionMessage to a plain dict."""
        d: dict = {"role": msg.role}
        if msg.content:
            d["content"] = msg.content
        if msg.tool_calls:
            d["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]
        return d
