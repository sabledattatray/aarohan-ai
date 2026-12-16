"""Unit tests for Aarohan's local Claude Code-style Code Agent."""

from pathlib import Path

from aarohan.tools.code_agent import (
    WorkspaceToolbox,
    _build_system_prompt,
    _parse_agent_action,
    apply_pending_proposal,
    reject_pending_proposal,
)


def test_toolbox_list_search_read_edit_write(tmp_path: Path) -> None:
    sample = tmp_path / "app.py"
    sample.write_text("def greet():\n    return 'hello'\n", encoding="utf-8")

    tb = WorkspaceToolbox(tmp_path, read_only=False)

    listed = tb.list_files()
    assert listed["ok"] is True
    assert "app.py" in listed["files"]

    searched = tb.search_code("greet")
    assert searched["ok"] is True
    assert any("app.py:1:" in m for m in searched["matches"])

    read = tb.read_file("app.py", start_line=1, end_line=10)
    assert read["ok"] is True
    assert "1: def greet():" in read["content"]

    edited = tb.edit_file("app.py", "return 'hello'", "return 'hi aarohan'")
    assert edited["ok"] is True
    assert "-    return 'hello'" in edited["diff"]
    assert "+    return 'hi aarohan'" in edited["diff"]
    assert "app.py" in tb.modified_files

    created = tb.write_file("notes/todo.txt", "item 1\n")
    assert created["ok"] is True
    assert created["action"] == "created"
    assert (tmp_path / "notes" / "todo.txt").read_text(encoding="utf-8") == "item 1\n"


def test_toolbox_security_guards(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SECRET=123\n", encoding="utf-8")
    tb = WorkspaceToolbox(tmp_path, read_only=False)

    # Path traversal blocked
    try:
        tb.read_file("../outside.txt")
        assert False, "Expected ValueError on path traversal"
    except ValueError:
        pass

    # Protected .env write blocked
    res_env = tb.write_file(".env", "SECRET=hacked")
    assert res_env["ok"] is False

    # Destructive command blocked
    res_cmd = tb.run_command("rm -rf /")
    assert res_cmd["ok"] is False
    assert "Security policy" in res_cmd["error"]


def test_toolbox_readonly_mode(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("x = 1\n", encoding="utf-8")
    tb = WorkspaceToolbox(tmp_path, read_only=True)

    assert tb.read_file("main.py")["ok"] is True
    assert tb.edit_file("main.py", "x = 1", "x = 2")["ok"] is False
    assert tb.write_file("new.py", "y = 2")["ok"] is False
    assert tb.run_command("echo hi")["ok"] is False


def test_parse_agent_action_variants() -> None:
    fenced = 'Here is my step:\n```json\n{"thought": "check files", "tool": "list_files", "args": {"path": "."}}\n```'
    parsed = _parse_agent_action(fenced)
    assert parsed["tool"] == "list_files"
    assert parsed["args"] == {"path": "."}

    raw = '{"thought": "done", "final_answer": "All good."}'
    assert _parse_agent_action(raw)["final_answer"] == "All good."

    plain = "Just a plain answer."
    assert _parse_agent_action(plain)["final_answer"] == "Just a plain answer."


def test_stage_apply_and_reject_proposals(tmp_path: Path) -> None:
    target_file = tmp_path / "calc.py"
    target_file.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

    tb = WorkspaceToolbox(tmp_path, read_only=False)

    # Stage edit without modifying disk
    staged = tb.stage_edit("calc.py", "return a + b", "return a + b + 0")
    assert staged["ok"] is True
    assert "return a + b + 0" not in target_file.read_text(encoding="utf-8")

    # Apply proposal
    applied = apply_pending_proposal(staged["proposal_id"], tmp_path)
    assert applied["ok"] is True
    assert "return a + b + 0" in target_file.read_text(encoding="utf-8")

    # Stage write and reject
    staged_write = tb.stage_write("new_mod.py", "VAL = 42\n")
    assert staged_write["ok"] is True
    assert not (tmp_path / "new_mod.py").exists()

    rejected = reject_pending_proposal(staged_write["proposal_id"])
    assert rejected["ok"] is True
    assert not (tmp_path / "new_mod.py").exists()


def test_build_system_prompt_injects_memory_context(tmp_path: Path) -> None:
    ctx = "[ACTIVE LEARNED RULES]\n- Always add type hints\n\n[COGNITIVE MEMORY]\n- [procedural] Fixed auth bug"
    prompt = _build_system_prompt(read_only=False, workspace_root=tmp_path, memory_context=ctx)
    assert "[ACTIVE LEARNED RULES]" in prompt
    assert "Always add type hints" in prompt
    assert "[COGNITIVE MEMORY]" in prompt
