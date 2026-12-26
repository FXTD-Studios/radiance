"""What the Comfy Registry refuses or holds, kept out of the package it receives (docs.comfy.org/registry/standards).

Checks the files .comfyignore lets through: no eval/exec in Python or JavaScript, no pip, no shell, and the few
programs Radiance does start (ffmpeg, ffprobe, the Resolve worker) only from the files listed here.
"""
import ast
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
#: Files that may start a program, and nothing else may. Each runs a fixed program with a list of arguments.
STARTS_PROGRAMS = {"core/ffmpeg.py", "core/video.py", "io/reader.py", "io/writer.py", "nodes/pipeline/audio.py",
                   "nodes/pipeline/studio_integrations.py"}


def _shipped():
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True)
    if out.returncode:
        pytest.skip("needs a git checkout")
    rules = [x.strip() for x in (ROOT / ".comfyignore").read_text(encoding="utf-8").splitlines()]
    rules = [x for x in rules if x and not x.startswith("#")]
    dirs = tuple(x for x in rules if x.endswith("/") and "*" not in x)
    exact = {x for x in rules if "*" not in x and not x.endswith("/")}
    for f in filter(None, out.stdout.split("\0")):
        if not f.startswith(dirs) and f not in exact and (ROOT / f).is_file():
            yield f


PY = [f for f in _shipped() if f.endswith(".py")] if (ROOT / ".git").exists() else []


@pytest.mark.parametrize("path", PY)
def test_shipped_python_follows_the_registry_rules(path):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = {a.name for a in node.names} | {getattr(node, "module", None)}
            assert "pip" not in names, f"{path}:{node.lineno} imports pip"
            if "subprocess" in names:
                assert path in STARTS_PROGRAMS, f"{path}:{node.lineno} starts programs"
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            assert node.func.id not in ("eval", "exec", "__import__"), f"{path}:{node.lineno} {node.func.id}()"
        if isinstance(node.func, ast.Attribute):
            owner = getattr(node.func.value, "id", "")
            assert not (owner == "os" and node.func.attr in ("system", "popen", "startfile")), f"{path}:{node.lineno}"
        assert not any(k.arg == "shell" and getattr(k.value, "value", True) for k in node.keywords), \
            f"{path}:{node.lineno} shell=True"


def test_shipped_javascript_runs_no_text_as_code():
    for f in _shipped():
        if f.endswith((".js", ".mjs", ".html")) and "/vendor/" not in f:
            text = (ROOT / f).read_text(encoding="utf-8")
            assert not re.search(r"new Function\s*\(|(?<![\w.$])eval\s*\(", text), f


def test_no_accelerator_limit_is_declared():
    """ComfyUI's Manager reports any "GPU :: ..." classifier as a conflict, on Macs and NVIDIA alike."""
    listed = re.search(r"^classifiers = \[(.*?)^\]", (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.S | re.M)
    assert not re.search(r'^\s*"Environment :: (GPU|NPU)', listed.group(1), re.M)


def test_install_time_and_developer_scripts_stay_out_of_the_archive():
    shipped = set(_shipped())
    assert "__init__.py" in shipped and "tools/resolve_import.py" in shipped and "scripts/start_nuke_server.py" in shipped
    for f in shipped:
        assert f != "install.py" and not f.startswith(("scripts/training/", "tests/", "_to_delete/"))
