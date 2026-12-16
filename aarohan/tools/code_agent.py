"""Aarohan Code Agent — Local Claude Code-style Agentic Coding Engine.

Provides workspace-scoped file inspection, code search, targeted editing,
and safe command execution powered 100% locally and free via Ollama.
"""

from __future__ import annotations

import difflib
import json
import logging
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from aarohan.inference.ollama_engine import OllamaInferenceEngine

logger = logging.getLogger(__name__)

SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "checkpoints",
}

PROTECTED_WRITE_NAMES = {".env", ".env.local", ".env.production", "id_rsa", "id_ed25519"}

PENDING_PROPOSALS: Dict[str, Dict[str, Any]] = {}

BLOCKED_COMMAND_PATTERNS = [
    r"\brm\s+-rf\b",
    r"\brmdir\s+/s\b",
    r"\bdel\s+/[sqf]\b",
    r"\bformat\s+[a-z]:",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\bmkfs\b",
    r"\breg\s+(add|delete)\b",
    r"\bRemove-Item\b.*-Recurse",
    r"curl\s+.*\|\s*(sh|bash|powershell|iex)",
    r"Invoke-Expression|\biex\b",
]


class WorkspaceToolbox:
    """Safe, workspace-confined toolset for the local coding agent."""

    def __init__(self, workspace_root: Path, read_only: bool = False) -> None:
        self.workspace_root = workspace_root.resolve()
        self.read_only = read_only
        self.modified_files: List[str] = []

    def _resolve_safe(self, rel_path: str) -> Path:
        raw = (rel_path or ".").strip().strip('"').strip("'")
        candidate = (self.workspace_root / raw).resolve()
        if candidate != self.workspace_root and self.workspace_root not in candidate.parents:
            raise ValueError(f"Path '{rel_path}' escapes workspace root.")
        return candidate

    def _rel(self, p: Path) -> str:
        try:
            return p.relative_to(self.workspace_root).as_posix()
        except ValueError:
            return str(p)

    def list_files(self, path: str = ".", max_results: int = 80) -> Dict[str, Any]:
        target = self._resolve_safe(path)
        if not target.exists():
            return {"ok": False, "error": f"Path not found: {path}"}
        if target.is_file():
            return {"ok": True, "files": [self._rel(target)]}

        results: List[str] = []
        for root, dirs, files in os.walk(target):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
            for fname in sorted(files):
                if fname.endswith((".pyc", ".pt", ".safetensors", ".bin", ".exe", ".dll")):
                    continue
                full = Path(root) / fname
                results.append(self._rel(full))
                if len(results) >= max_results:
                    return {
                        "ok": True,
                        "files": results,
                        "truncated": True,
                        "note": f"Showing first {max_results} files.",
                    }
        return {"ok": True, "files": results, "truncated": False}

    def search_code(self, query: str, path: str = ".", max_matches: int = 40) -> Dict[str, Any]:
        if not query or not query.strip():
            return {"ok": False, "error": "Search query cannot be empty."}
        target = self._resolve_safe(path)
        if not target.exists():
            return {"ok": False, "error": f"Path not found: {path}"}

        try:
            pattern = re.compile(query, re.IGNORECASE)
        except re.error:
            pattern = re.compile(re.escape(query), re.IGNORECASE)

        matches: List[str] = []
        files_to_scan: List[Path] = []
        if target.is_file():
            files_to_scan.append(target)
        else:
            for root, dirs, files in os.walk(target):
                dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
                for fname in sorted(files):
                    if fname.endswith((".py", ".html", ".js", ".ts", ".json", ".md", ".toml", ".yml", ".yaml", ".txt", ".css")):
                        files_to_scan.append(Path(root) / fname)

        for fpath in files_to_scan:
            try:
                text = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = self._rel(fpath)
            for idx, line in enumerate(text.splitlines(), start=1):
                if pattern.search(line):
                    matches.append(f"{rel}:{idx}: {line.strip()[:160]}")
                    if len(matches) >= max_matches:
                        return {"ok": True, "matches": matches, "truncated": True}
        return {"ok": True, "matches": matches, "truncated": False}

    def read_file(self, path: str, start_line: int = 1, end_line: int = 160) -> Dict[str, Any]:
        target = self._resolve_safe(path)
        if not target.is_file():
            return {"ok": False, "error": f"File not found: {path}"}

        start = max(1, int(start_line or 1))
        end = min(start + 199, max(start, int(end_line or start + 159)))

        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        slice_lines = lines[start - 1 : end]
        numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(slice_lines, start=start))
        return {
            "ok": True,
            "path": self._rel(target),
            "total_lines": total,
            "range": f"{start}-{min(end, total)}",
            "content": numbered,
        }

    def edit_file(self, path: str, target: str, replacement: str) -> Dict[str, Any]:
        if self.read_only:
            return {"ok": False, "error": "Blocked: Code Agent is in Read-Only mode."}
        fpath = self._resolve_safe(path)
        if fpath.name in PROTECTED_WRITE_NAMES or ".git" in fpath.parts:
            return {"ok": False, "error": f"Protected file cannot be modified: {path}"}
        if not fpath.is_file():
            return {"ok": False, "error": f"File not found: {path}"}
        if not target:
            return {"ok": False, "error": "Target text cannot be empty."}

        original = fpath.read_text(encoding="utf-8")
        count = original.count(target)
        if count == 0:
            return {"ok": False, "error": f"Target snippet not found in {path}."}
        if count > 1:
            return {"ok": False, "error": f"Target snippet matched {count} times in {path}; provide more context."}

        updated = original.replace(target, replacement, 1)
        fpath.write_text(updated, encoding="utf-8")
        rel = self._rel(fpath)
        if rel not in self.modified_files:
            self.modified_files.append(rel)

        diff = "\n".join(
            difflib.unified_diff(
                original.splitlines(),
                updated.splitlines(),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                n=2,
                lineterm="",
            )
        )
        return {"ok": True, "path": rel, "diff": diff[:4000]}

    def write_file(self, path: str, content: str) -> Dict[str, Any]:
        if self.read_only:
            return {"ok": False, "error": "Blocked: Code Agent is in Read-Only mode."}
        fpath = self._resolve_safe(path)
        if fpath.name in PROTECTED_WRITE_NAMES or ".git" in fpath.parts:
            return {"ok": False, "error": f"Protected file cannot be written: {path}"}

        fpath.parent.mkdir(parents=True, exist_ok=True)
        existed = fpath.is_file()
        fpath.write_text(content, encoding="utf-8")
        rel = self._rel(fpath)
        if rel not in self.modified_files:
            self.modified_files.append(rel)
        return {
            "ok": True,
            "path": rel,
            "action": "updated" if existed else "created",
            "bytes": len(content.encode("utf-8")),
        }

    def stage_edit(self, path: str, target: str, replacement: str) -> Dict[str, Any]:
        """Validate an edit and return a diff proposal without writing to disk yet."""
        if self.read_only:
            return {"ok": False, "error": "Blocked: Code Agent is in Read-Only mode."}
        fpath = self._resolve_safe(path)
        if fpath.name in PROTECTED_WRITE_NAMES or ".git" in fpath.parts:
            return {"ok": False, "error": f"Protected file cannot be modified: {path}"}
        if not fpath.is_file():
            return {"ok": False, "error": f"File not found: {path}"}
        if not target:
            return {"ok": False, "error": "Target text cannot be empty."}

        original = fpath.read_text(encoding="utf-8")
        count = original.count(target)
        if count == 0:
            return {"ok": False, "error": f"Target snippet not found in {path}."}
        if count > 1:
            return {"ok": False, "error": f"Target snippet matched {count} times in {path}; provide more context."}

        updated = original.replace(target, replacement, 1)
        rel = self._rel(fpath)
        diff = "\n".join(
            difflib.unified_diff(
                original.splitlines(),
                updated.splitlines(),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                n=2,
                lineterm="",
            )
        )
        proposal_id = uuid.uuid4().hex[:12]
        PENDING_PROPOSALS[proposal_id] = {
            "tool": "edit_file",
            "path": rel,
            "target": target,
            "replacement": replacement,
            "workspace_root": str(self.workspace_root),
            "diff": diff[:4000],
        }
        return {"ok": True, "proposal_id": proposal_id, "path": rel, "diff": diff[:4000]}

    def stage_write(self, path: str, content: str) -> Dict[str, Any]:
        """Validate a file write and return a diff proposal without writing to disk yet."""
        if self.read_only:
            return {"ok": False, "error": "Blocked: Code Agent is in Read-Only mode."}
        fpath = self._resolve_safe(path)
        if fpath.name in PROTECTED_WRITE_NAMES or ".git" in fpath.parts:
            return {"ok": False, "error": f"Protected file cannot be written: {path}"}

        rel = self._rel(fpath)
        old_lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines() if fpath.is_file() else []
        new_lines = content.splitlines()
        diff = "\n".join(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{rel}" if old_lines else "/dev/null",
                tofile=f"b/{rel}",
                n=2,
                lineterm="",
            )
        )
        proposal_id = uuid.uuid4().hex[:12]
        PENDING_PROPOSALS[proposal_id] = {
            "tool": "write_file",
            "path": rel,
            "content": content,
            "workspace_root": str(self.workspace_root),
            "diff": diff[:4000],
        }
        return {"ok": True, "proposal_id": proposal_id, "path": rel, "diff": diff[:4000]}

    def run_command(self, command: str) -> Dict[str, Any]:
        if self.read_only:
            return {"ok": False, "error": "Blocked: Code Agent is in Read-Only mode."}
        cmd = (command or "").strip()
        if not cmd:
            return {"ok": False, "error": "Command cannot be empty."}

        for pat in BLOCKED_COMMAND_PATTERNS:
            if re.search(pat, cmd, re.IGNORECASE):
                return {"ok": False, "error": f"Security policy blocked unsafe command pattern: {pat}"}

        # Route bare python/pytest to the active interpreter so venv packages work reliably
        if cmd.startswith("pytest"):
            cmd = f'"{sys.executable}" -m {cmd}'
        elif cmd.startswith("python "):
            cmd = f'"{sys.executable}" {cmd[7:]}'

        start = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(self.workspace_root),
                capture_output=True,
                text=True,
                timeout=30,
            )
            elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
            out = (proc.stdout or "")[:6000]
            err = (proc.stderr or "")[:4000]
            return {
                "ok": proc.returncode == 0,
                "exit_code": proc.returncode,
                "elapsed_ms": elapsed_ms,
                "stdout": out,
                "stderr": err,
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "exit_code": -1, "error": "Command timed out after 30s."}
        except Exception as e:
            return {"ok": False, "exit_code": -1, "error": str(e)}


def _build_system_prompt(read_only: bool, workspace_root: Path, memory_context: str = "") -> str:
    mode_note = (
        "You are in READ-ONLY mode. Only use list_files, search_code, and read_file."
        if read_only
        else "You are in AGENT mode. You may inspect files, edit/write files, and run verification commands (e.g. pytest, ruff, git status)."
    )
    extra_ctx = f"\n\n{memory_context.strip()}" if memory_context and memory_context.strip() else ""
    return (
        "You are Aarohan Code Agent — a local, autonomous software engineering agent (similar to Claude Code) "
        f"working inside workspace: {workspace_root}\n"
        f"{mode_note}\n\n"
        "Available tools:\n"
        '1. list_files: {"path": ".", "max_results": 80}\n'
        '2. search_code: {"query": "regex_or_text", "path": "."}\n'
        '3. read_file: {"path": "relative/path.py", "start_line": 1, "end_line": 140}\n'
        '4. edit_file: {"path": "relative/path.py", "target": "exact old text", "replacement": "new text"}\n'
        '5. write_file: {"path": "relative/path.py", "content": "full file content"}\n'
        '6. run_command: {"command": "pytest tests/test_xyz.py"}\n\n'
        "CRITICAL OUTPUT FORMAT:\n"
        "Respond with ONLY a single valid JSON object (no extra prose outside JSON):\n"
        '- To call a tool:\n'
        '  {"thought": "brief reason", "tool": "tool_name", "args": {...}}\n'
        '- When you have enough verified facts or finished the task:\n'
        '  {"thought": "brief summary", "final_answer": "Clear markdown answer citing exact files, lines, and command outputs you observed."}\n'
        "Rules: Never guess file contents without reading them. Keep tool calls focused and concise."
        f"{extra_ctx}"
    )


def _parse_agent_action(raw_text: str) -> Dict[str, Any]:
    text = (raw_text or "").strip()
    # Strip markdown JSON fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    else:
        brace_start = text.find("{")
        brace_end = text.rfind("}")
        if brace_start != -1 and brace_end > brace_start:
            candidate = text[brace_start : brace_end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    return {"final_answer": raw_text.strip()}


def _pick_coding_model(engine: OllamaInferenceEngine, requested_model: Optional[str]) -> str:
    installed = engine.list_installed_models()
    if requested_model and any(requested_model in m for m in installed):
        for m in installed:
            if requested_model in m:
                return m
    for preferred in ("qwen2.5-coder:7b", "qwen2.5:7b", "qwen2.5-coder:3b", "qwen2.5:3b"):
        for m in installed:
            if preferred in m:
                return m
    return installed[0] if installed else engine.model_name


def apply_pending_proposal(proposal_id: str, workspace_root: Path) -> Dict[str, Any]:
    """Apply a previously staged edit_file or write_file proposal."""
    prop = PENDING_PROPOSALS.pop(proposal_id, None)
    if not prop:
        return {"ok": False, "error": "Proposal not found or already resolved."}
    tb = WorkspaceToolbox(workspace_root=workspace_root, read_only=False)
    if prop["tool"] == "edit_file":
        return tb.edit_file(prop["path"], prop["target"], prop["replacement"])
    if prop["tool"] == "write_file":
        return tb.write_file(prop["path"], prop["content"])
    return {"ok": False, "error": f"Unsupported proposal tool: {prop['tool']}"}


def reject_pending_proposal(proposal_id: str) -> Dict[str, Any]:
    """Discard a staged edit/write proposal without modifying disk."""
    prop = PENDING_PROPOSALS.pop(proposal_id, None)
    if not prop:
        return {"ok": False, "error": "Proposal not found or already resolved."}
    return {"ok": True, "path": prop["path"], "status": "rejected"}


def stream_code_agent(
    prompt: str,
    workspace_root: Path,
    *,
    mode: str = "agent",
    max_steps: int = 6,
    model_name: Optional[str] = None,
    require_approval: bool = False,
    chat_history: Optional[List[Dict[str, str]]] = None,
    memory_context: str = "",
) -> Iterator[Dict[str, Any]]:
    """Run an interactive Claude Code-style ReAct loop using local Ollama."""
    read_only = mode.lower() in {"readonly", "read-only", "plan"}
    max_steps = max(1, min(int(max_steps or 6), 10))

    engine = OllamaInferenceEngine()
    if not engine.is_loaded():
        yield {
            "type": "error",
            "message": "Local Ollama engine is not running or has no models installed. Start Ollama and ensure a model like qwen2.5:7b is available.",
        }
        return

    chosen_model = _pick_coding_model(engine, model_name)
    engine.model_name = chosen_model
    toolbox = WorkspaceToolbox(workspace_root=workspace_root, read_only=read_only)
    system_prompt = _build_system_prompt(
        read_only=read_only,
        workspace_root=workspace_root,
        memory_context=memory_context,
    )

    yield {
        "type": "init",
        "model": chosen_model,
        "mode": "readonly" if read_only else "agent",
        "workspace": str(workspace_root),
        "max_steps": max_steps,
    }

    history: List[Dict[str, str]] = []
    if chat_history:
        for item in chat_history[-10:]:
            role = item.get("role")
            content = item.get("content")
            if role in {"user", "assistant"} and content:
                history.append({"role": role, "content": str(content)[:4000]})
    current_prompt = f"User Request: {prompt}\n\nDecide your first tool call or final_answer in JSON."

    for step in range(1, max_steps + 1):
        res = engine.generate(
            current_prompt,
            system_prompt=system_prompt,
            history=history,
            max_new_tokens=2048,
            temperature=0.2,
        )
        raw_out = res.text or ""
        action = _parse_agent_action(raw_out)
        thought = str(action.get("thought") or "").strip()

        if "final_answer" in action and action["final_answer"]:
            yield {
                "type": "final",
                "step": step,
                "thought": thought,
                "answer": str(action["final_answer"]),
                "modified_files": toolbox.modified_files,
            }
            return

        tool_name = str(action.get("tool") or "").strip()
        args = action.get("args") if isinstance(action.get("args"), dict) else {}

        if not tool_name:
            yield {
                "type": "final",
                "step": step,
                "thought": thought,
                "answer": raw_out.strip() or "Completed without additional tool calls.",
                "modified_files": toolbox.modified_files,
            }
            return

        yield {
            "type": "tool_call",
            "step": step,
            "thought": thought,
            "tool": tool_name,
            "args": args,
        }

        if tool_name == "list_files":
            tool_out = toolbox.list_files(
                path=str(args.get("path", ".")),
                max_results=int(args.get("max_results", 80)),
            )
        elif tool_name == "search_code":
            tool_out = toolbox.search_code(
                query=str(args.get("query", "")),
                path=str(args.get("path", ".")),
            )
        elif tool_name == "read_file":
            tool_out = toolbox.read_file(
                path=str(args.get("path", "")),
                start_line=int(args.get("start_line", 1)),
                end_line=int(args.get("end_line", 160)),
            )
        elif tool_name == "edit_file":
            if require_approval:
                staged = toolbox.stage_edit(
                    path=str(args.get("path", "")),
                    target=str(args.get("target", "")),
                    replacement=str(args.get("replacement", "")),
                )
                if staged.get("ok"):
                    yield {
                        "type": "approval_required",
                        "step": step,
                        "proposal_id": staged["proposal_id"],
                        "tool": "edit_file",
                        "path": staged["path"],
                        "diff": staged["diff"],
                    }
                    return
                tool_out = staged
            else:
                tool_out = toolbox.edit_file(
                    path=str(args.get("path", "")),
                    target=str(args.get("target", "")),
                    replacement=str(args.get("replacement", "")),
                )
        elif tool_name == "write_file":
            if require_approval:
                staged = toolbox.stage_write(
                    path=str(args.get("path", "")),
                    content=str(args.get("content", "")),
                )
                if staged.get("ok"):
                    yield {
                        "type": "approval_required",
                        "step": step,
                        "proposal_id": staged["proposal_id"],
                        "tool": "write_file",
                        "path": staged["path"],
                        "diff": staged["diff"],
                    }
                    return
                tool_out = staged
            else:
                tool_out = toolbox.write_file(
                    path=str(args.get("path", "")),
                    content=str(args.get("content", "")),
                )
        elif tool_name == "run_command":
            tool_out = toolbox.run_command(command=str(args.get("command", "")))
        else:
            tool_out = {"ok": False, "error": f"Unknown tool: {tool_name}"}

        serialized = json.dumps(tool_out, ensure_ascii=False)
        if len(serialized) > 8000:
            serialized = serialized[:8000] + '... [truncated]"}'

        yield {
            "type": "tool_result",
            "step": step,
            "tool": tool_name,
            "ok": bool(tool_out.get("ok", False)),
            "result": tool_out,
        }

        history.append({"role": "user", "content": current_prompt})
        history.append({"role": "assistant", "content": raw_out})
        current_prompt = (
            f"Tool `{tool_name}` result:\n{serialized}\n\n"
            "Continue with the next JSON tool call, or return `final_answer` if ready."
        )

    # Synthesize final answer if step budget reached
    summary_res = engine.generate(
        "Step limit reached. Provide your `final_answer` in JSON summarizing everything discovered and done so far.",
        system_prompt=system_prompt,
        history=history,
        max_new_tokens=1536,
        temperature=0.2,
    )
    final_action = _parse_agent_action(summary_res.text or "")
    yield {
        "type": "final",
        "step": max_steps,
        "thought": "Reached step limit",
        "answer": str(final_action.get("final_answer") or summary_res.text or "Agent completed."),
        "modified_files": toolbox.modified_files,
    }
