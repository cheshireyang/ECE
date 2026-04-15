#!/usr/bin/env python3
"""
ECE – Epistemic Confidence Engine  v0.1 MVP
Interactive CLI demo

Environment variables:
  ECE_LLM_BASE_URL   OpenAI-compatible base URL, e.g. http://localhost:11434/v1
  ECE_LLM_API_KEY    API key (use any string if the server ignores it)
  ECE_LLM_MODEL      Model name, default: gpt-3.5-turbo
  ECE_DB             SQLite path, default: ece_hot.db

Input format:
  <claim>            – classify with no external source
  <claim>  <source>  – separate claim from source text with TWO spaces

Special commands:
  list               – show all records in the hot store
  json               – toggle JSON / pretty output
  file <path>        – set file output mode. Long answers will be written to this file. Short answers will still print to stdout. Pass empty to clear. Example: `file out.txt`
  quit / exit        – quit
"""
import os
import sys

# Auto-load .env if present (no extra dependency required)
_env_file = os.path.join(os.path.dirname(__file__), ".env")
if os.path.exists(_env_file):
    with open(_env_file) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip())

from ece.engine import ECEngine
from ece.output import format_json, format_pretty


def _build_engine() -> tuple[ECEngine, str | None]:
    base_url = os.environ.get("ECE_LLM_BASE_URL")
    api_key = os.environ.get("ECE_LLM_API_KEY", "none")
    model = os.environ.get("ECE_LLM_MODEL", "gpt-3.5-turbo")
    db_path = os.environ.get("ECE_DB", "ece_hot.db")

    llm_client = None
    if base_url:
        try:
            from openai import OpenAI
            llm_client = OpenAI(base_url=base_url, api_key=api_key)
        except ImportError:
            print("Warning: 'openai' package not installed — LLM verification disabled.")

    engine = ECEngine(db_path=db_path, llm_client=llm_client, llm_model=model)
    active_model = f"{model} @ {base_url}" if llm_client else None
    return engine, active_model


def _print_banner(active_model: str | None) -> None:
    print("=" * 62)
    print("  ECE – Epistemic Confidence Engine  v0.1 MVP")
    print("=" * 62)
    if active_model:
        print(f"  LLM 验证已启用: {active_model}")
    else:
        print("  LLM 验证未启用（设置 ECE_LLM_BASE_URL 以启用）")
    print()
    print("  用法: <断言>  [来源文本]   （断言与来源用两个空格分隔）")
    print("  命令: list | json | file <path> | quit")
    print("=" * 62)
    print()


def _list_records(engine: ECEngine) -> None:
    records = engine.get_records()
    if not records:
        print("  热库为空。")
        return
    print(f"\n  热库共 {len(records)} 条记录:")
    for r in records:
        flag = " [争议]" if r.dispute_flag else ""
        print(
            f"  [{r.id}] L{int(r.source_level)}  {r.confidence_score:.2f}"
            f"  {r.claim[:55]}...{flag}"
        )
    print()


def main() -> None:
    engine, active_model = _build_engine()
    
    is_tty = sys.stdin.isatty()
    if is_tty:
        _print_banner(active_model)

    use_json = False
    output_file = None

    while True:
        try:
            raw = input("ECE> " if is_tty else "")
            if not raw and not is_tty:
                # EOF reached
                break
            raw = raw.strip()
        except (EOFError, KeyboardInterrupt):
            if is_tty:
                print("\n再见！")
            break

        if not raw:
            continue

        lower = raw.lower()
        if lower in ("quit", "exit"):
            if is_tty:
                print("再见！")
            break
        if lower == "list":
            _list_records(engine)
            continue
        if lower == "json":
            use_json = not use_json
            if is_tty:
                print(f"  输出格式: {'JSON' if use_json else '可视化'}")
            continue
        if lower.startswith("file"):
            parts = raw.split(" ", 1)
            output_file = parts[1].strip() if len(parts) > 1 else None
            if not output_file:
                if is_tty:
                    print("  已清除输出文件设置")
            elif is_tty:
                print(f"  长文本输出文件: {output_file}")
            continue

        # Parse "claim  source_text" (double-space separator)
        parts = raw.split("  ", 1)
        claim = parts[0].strip()
        source_text = parts[1].strip() if len(parts) > 1 else None

        output = engine.process(claim, source_text=source_text)
        formatted_output = format_json(output) if use_json else format_pretty(output)
        
        # Determine if it's "long" (more than roughly 500 chars or 10 lines)
        is_long = len(formatted_output) > 500 or formatted_output.count('\n') > 10
        
        if output_file and is_long:
            with open(output_file, 'a', encoding='utf-8') as f:
                f.write(formatted_output + "\n")
            if is_tty:
                print(f"  (长文本输出已写入 {output_file})")
        else:
            print(formatted_output)


if __name__ == "__main__":
    try:
        import readline
    except ImportError:
        pass
    main()
