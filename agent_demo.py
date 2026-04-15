#!/usr/bin/env python3
"""
ECE – 信息核实智能体  v0.2
输入方式对齐 Claude Code：prompt_toolkit 多行编辑 + 流式输出 + rich 渲染
"""
import os, sys

# ── .env ───────────────────────────────────────────────────────────────────
_env = os.path.join(os.path.dirname(__file__), ".env")
if os.path.exists(_env):
    with open(_env) as _f:
        for _l in _f:
            _l = _l.strip()
            if _l and not _l.startswith("#") and "=" in _l:
                k, v = _l.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())

# ── 依赖 ───────────────────────────────────────────────────────────────────
try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.formatted_text import HTML
    from prompt_toolkit.styles import Style
except ImportError:
    sys.exit("请先安装: pip install prompt_toolkit")

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text
    from rich.rule import Rule
    from rich.markup import escape
except ImportError:
    sys.exit("请先安装: pip install rich")

try:
    from openai import OpenAI
except ImportError:
    sys.exit("请先安装: pip install openai")

from ece.agent import VerificationAgent

# ── 常量 ───────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.65
console = Console()

# ── prompt_toolkit 配置 ────────────────────────────────────────────────────
_kb = KeyBindings()

@_kb.add("enter")
def _submit(event):
    """Enter 提交。"""
    event.current_buffer.validate_and_handle()

@_kb.add("escape", "enter")   # Alt+Enter
@_kb.add("c-j")               # Ctrl+J
def _newline(event):
    """Alt+Enter / Ctrl+J 插入换行（手动多行）。"""
    event.current_buffer.insert_text("\n")

_style = Style.from_dict({
    "prompt":      "bold ansicyan",
    "continuation":"ansigray",
})

def _make_session() -> PromptSession:
    history_path = os.path.expanduser("~/.ece_history")
    return PromptSession(
        history=FileHistory(history_path),
        multiline=True,           # 允许多行（粘贴自动多行）
        key_bindings=_kb,
        style=_style,
        prompt_continuation=lambda w, ln, sw: HTML("<continuation>... </continuation>"),
        wrap_lines=True,
    )

# ── 工具图标 ───────────────────────────────────────────────────────────────
_ICONS = {
    "web_search":              "Web",
    "arxiv_search":            "arXiv",
    "semantic_scholar_search": "S2",
    "code_execute":            "代码",
    "final_answer":            "结论",
}

# ── 流式事件渲染 ────────────────────────────────────────────────────────────
def _render_stream(gen) -> dict | None:
    """
    消费 agent 事件流，实时渲染到终端。
    返回 final_answer 数据 dict，或 None（纯文本响应）。
    """
    in_work  = False   # 工作区是否已打开
    text_len = 0       # 已打印的 LLM 文本字符数
    final    = None

    def _open_work():
        nonlocal in_work
        if not in_work:
            console.print()
            console.rule("[dim]智能体工作中[/dim]", style="dim")
            in_work = True

    for ev, data in gen:

        if ev == "text":
            # 流式文本：逐块打印（LLM 在工具调用前偶尔会生成思考文字）
            if text_len == 0:
                console.print()
            print(data, end="", flush=True)
            text_len += len(data)

        elif ev == "tool_call":
            _open_work()
            name   = data["name"]
            args   = data["args"]
            icon   = _ICONS.get(name, name)
            detail = args.get("query") or (args.get("code", "")[:55]) or ""
            detail_str = f"  [dim]{escape(detail)}[/dim]" if detail else ""
            console.print(f"  [cyan]→ {icon}[/cyan]{detail_str}")

        elif ev == "tool_result":
            name   = data["name"]
            result = data["result"]
            if name == "web_search":
                console.print(f"    [dim]找到 {result.get('count',0)} 条结果[/dim]")
            elif name in ("arxiv_search", "semantic_scholar_search"):
                console.print(f"    [dim]找到 {result.get('count',0)} 篇论文[/dim]")
            elif name == "code_execute":
                ok  = "✓" if result.get("success") else "✗"
                out = result.get("stdout", "").strip()[:50]
                console.print(f"    [dim]执行 {ok}  {out}[/dim]")

        elif ev == "final":
            final = data

        elif ev == "done":
            if text_len > 0:
                print()   # 换行结束流式文本
            if data and text_len == 0:
                console.print(f"\n[dim]{escape(data)}[/dim]")

    if in_work:
        console.rule(style="dim")

    return final

# ── 结论渲染（rich Panel）──────────────────────────────────────────────────
_VERDICT_META = {
    "confirmed": ("✓ 支持",   "green"),
    "refuted":   ("✗ 否定",   "red"),
    "uncertain": ("? 不确定", "yellow"),
}

def _print_verdict(data: dict) -> None:
    score   = data.get("confidence", 0)
    filled  = int(score * 20)
    bar     = "█" * filled + "░" * (20 - filled)
    verdict_str, color = _VERDICT_META.get(
        data.get("verdict", "uncertain"), ("? 不确定", "yellow")
    )

    t = Text()
    t.append(f"{'断言':>4}  ", style="bold")
    t.append(data.get("claim", "") + "\n\n")

    t.append(f"{'结论':>4}  ", style="bold")
    t.append(verdict_str + "\n", style=color)

    t.append(f"{'置信度':>4}  ", style="bold")
    t.append(f"[{bar}] {score:.0%}\n", style=color)

    t.append(f"{'等级':>4}  ", style="bold")
    t.append(data.get("source_level", "?") + "\n\n")

    t.append(f"{'推理':>4}  ", style="bold")
    t.append(data.get("reasoning", "") + "\n")

    sources = (data.get("sources") or [])[:3]
    if sources:
        t.append(f"\n{'来源':>4}  ", style="bold")
        t.append("\n       ".join(s[:80] for s in sources))

    console.print(Panel(t, title="[bold]核实结论[/bold]", border_style=color))

# ── 低置信迭代 ──────────────────────────────────────────────────────────────
def _handle_low_confidence(agent: VerificationAgent, data: dict,
                            session: PromptSession) -> None:
    score = data.get("confidence", 0)
    console.print(
        f"\n[yellow]⚠ 置信度偏低[/yellow] ({score:.0%})  "
        "直接输入补充信息，或按 Enter 让智能体换策略重新检索。"
    )
    try:
        extra = session.prompt(HTML("<prompt>补充> </prompt>")).strip()
    except (EOFError, KeyboardInterrupt):
        return

    prompt = extra if extra else \
        "请换用不同的搜索关键词和策略，重新核实这个断言，争取找到更多证据。"

    final2 = _render_stream(agent.add_context_stream(prompt))
    if final2:
        _print_verdict(final2)
        if final2.get("confidence", 0) < CONFIDENCE_THRESHOLD:
            _handle_low_confidence(agent, final2, session)

# ── 主循环 ─────────────────────────────────────────────────────────────────
def main() -> None:
    base_url = os.environ.get("ECE_LLM_BASE_URL")
    api_key  = os.environ.get("ECE_LLM_API_KEY", "none")
    model    = os.environ.get("ECE_LLM_MODEL", "gpt-3.5-turbo")

    if not base_url:
        sys.exit("错误: 请在 .env 中设置 ECE_LLM_BASE_URL")

    client  = OpenAI(base_url=base_url, api_key=api_key)
    agent   = VerificationAgent(client, model)
    session = _make_session()

    console.print(Panel(
        f"[bold cyan]ECE 信息核实智能体  v0.2[/bold cyan]\n"
        f"模型: [cyan]{model}[/cyan]\n\n"
        "[dim]Enter[/dim] 提交    [dim]Alt+Enter[/dim] 换行（手动多行）\n"
        "粘贴多行内容后直接按 [dim]Enter[/dim] 即可提交\n"
        "[dim]undo[/dim] 撤销  [dim]reset[/dim] 重置  [dim]文件 <路径>[/dim] 读文件  [dim]quit[/dim] 退出",
        border_style="cyan",
    ))

    while True:
        try:
            user_input = session.prompt(HTML("<prompt>你> </prompt>")).strip()
        except KeyboardInterrupt:
            console.print("[dim]已取消[/dim]")
            continue
        except EOFError:
            break

        if not user_input:
            continue
        lower = user_input.lower()

        if lower in ("quit", "exit"):
            break
        if lower == "undo":
            console.print("[dim]✓ 已撤销上一轮[/dim]\n" if agent.undo()
                          else "[dim]没有可撤销的内容[/dim]\n")
            continue
        if lower == "reset":
            agent.reset()
            console.print("[dim]✓ 对话上下文已重置[/dim]\n")
            continue
        if lower.startswith("文件"):
            path = user_input[2:].lstrip(" :").strip().strip("'\"")
            if not os.path.exists(path):
                console.print(f"[red]文件不存在: {path}[/red]")
                continue
            with open(path, encoding="utf-8", errors="replace") as f:
                user_input = f.read().strip()
            console.print(f"[dim]已读取 {len(user_input)} 字符[/dim]")

        final = _render_stream(agent.verify_stream(user_input))
        if final:
            _print_verdict(final)
            if final.get("confidence", 0) < CONFIDENCE_THRESHOLD:
                _handle_low_confidence(agent, final, session)
        console.print()

    console.print("[dim]再见！[/dim]")

if __name__ == "__main__":
    main()
