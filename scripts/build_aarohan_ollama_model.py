"""Build the custom `aarohan:7b` Ollama model from local memory and learned rules."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from aarohan.learning import LearningEngine
from aarohan.memory import MemoryStore


def build_modelfile(db_path: Path, out_path: Path, base_model: str = "qwen2.5:7b") -> Path:
    rules_lines: list[str] = []
    memory_lines: list[str] = []

    if db_path.is_file():
        try:
            le = LearningEngine(db_path)
            res = le.retrieve_learned_rules("rules", user_scope="sabledattatray@gmail.com")
            for r in (res.get("rules") or [])[:15]:
                rules_lines.append(f"- {r.get('rule_key', 'RULE')}: {r.get('rule_text', '')}")
        except Exception:
            pass

        try:
            store = MemoryStore(db_path)
            for item in store.search("Aarohan Datta", limit=10):
                content = str(item.get("content", "")).strip()
                if content:
                    memory_lines.append(f"- {content[:200]}")
        except Exception:
            pass

    system_parts = [
        "You are AAROHAN, an independent AI assistant created and developed by Datta Sable (https://dattasable.com/, GitHub: https://github.com/sabledattatray/aarohan-ai).",
        "Always reply in the exact language of the user's prompt (strictly English when asked in English).",
        "Be accurate, concise, and helpful. Never fabricate citations or unverified data.",
    ]
    if rules_lines:
        system_parts.append("ACTIVE LEARNED RULES:\n" + "\n".join(rules_lines))
    if memory_lines:
        system_parts.append("CORE MEMORY:\n" + "\n".join(memory_lines))

    system_block = "\n\n".join(system_parts).replace('"""', '\\"\\"\\"')

    modelfile_text = (
        f"FROM {base_model}\n"
        f'SYSTEM """{system_block}"""\n'
        "PARAMETER temperature 0.4\n"
        "PARAMETER num_ctx 8192\n"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(modelfile_text, encoding="utf-8")
    return out_path


def main() -> int:
    db_path = PROJECT_ROOT / "data" / "memory.db"
    modelfile_path = PROJECT_ROOT / "artifacts" / "Modelfile.aarohan"
    build_modelfile(db_path, modelfile_path, base_model="qwen2.5:7b")

    ollama_exe = shutil.which("ollama") or str(
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    )
    print(f"Building aarohan:7b using {ollama_exe} from {modelfile_path}...")
    proc = subprocess.run([ollama_exe, "create", "aarohan:7b", "-f", str(modelfile_path)], check=False)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
