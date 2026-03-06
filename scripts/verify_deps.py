#!/usr/bin/env python3
"""
verify_deps.py — Pre-flight dependency check for Audio Intelligence Studio.
Run before starting pipeline work to catch missing system tools and Python packages early.

Usage:
    python scripts/verify_deps.py
    python scripts/verify_deps.py --strict   # exit 1 on any warning
"""
import sys
import subprocess
import importlib
import shutil
import argparse
from typing import Optional

RESET = "\033[0m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
CYAN = "\033[36m"

ok_count = 0
warn_count = 0
fail_count = 0


def ok(msg: str) -> None:
    global ok_count
    ok_count += 1
    print(f"  {GREEN}✓{RESET}  {msg}")


def warn(msg: str, hint: str = "") -> None:
    global warn_count
    warn_count += 1
    suffix = f" — {YELLOW}{hint}{RESET}" if hint else ""
    print(f"  {YELLOW}⚠{RESET}  {msg}{suffix}")


def fail(msg: str, hint: str = "") -> None:
    global fail_count
    fail_count += 1
    suffix = f" — {RED}{hint}{RESET}" if hint else ""
    print(f"  {RED}✗{RESET}  {msg}{suffix}")


def check_python_version() -> None:
    v = sys.version_info
    label = f"Python {v.major}.{v.minor}.{v.micro}"
    if v.major == 3 and v.minor >= 11:
        ok(label)
    elif v.major == 3 and v.minor >= 10:
        warn(label, "Recommend Python 3.11; ctranslate2 wheels may not exist for your version")
    else:
        fail(label, "Python 3.11+ required")


def check_tool(name: str, hint: str = "") -> Optional[str]:
    path = shutil.which(name)
    if path:
        try:
            result = subprocess.run(
                [name, "--version"], capture_output=True, text=True, timeout=5
            )
            version_line = (result.stdout or result.stderr).strip().splitlines()[0][:80]
            ok(f"{name}: {version_line}")
        except Exception:
            ok(f"{name}: found at {path}")
        return path
    else:
        warn(f"{name}: not found", hint)
        return None


def check_import(package: str, import_as: Optional[str] = None, optional: bool = False) -> bool:
    try:
        importlib.import_module(import_as or package)
        ok(f"import {import_as or package}")
        return True
    except ImportError as e:
        msg = f"import {import_as or package}: {e}"
        if optional:
            warn(msg, "optional — feature will be degraded")
        else:
            fail(msg, f"pip install {package}")
        return False


def check_ollama() -> None:
    import urllib.request
    import json
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3) as r:
            data = json.loads(r.read())
            models = [m["name"] for m in data.get("models", [])]
            if models:
                ok(f"ollama reachable — {len(models)} model(s): {', '.join(models[:3])}")
            else:
                warn("ollama reachable but no models pulled", "run: ollama pull qwen2.5:7b-instruct")
    except Exception as e:
        warn(f"ollama unreachable ({e})", "install: https://ollama.ai | then: ollama serve")


def check_ffmpeg_capabilities() -> None:
    try:
        result = subprocess.run(
            ["ffmpeg", "-codecs"], capture_output=True, text=True, timeout=10
        )
        # Check for common audio codecs
        codecs_output = result.stdout + result.stderr
        required_codecs = ["pcm_s16le", "mp3"]
        missing = [c for c in required_codecs if c not in codecs_output]
        if missing:
            warn(f"ffmpeg missing codecs: {missing}")
        else:
            ok("ffmpeg codecs: pcm_s16le, mp3 ✓")
    except Exception:
        warn("ffmpeg codec check failed")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Audio Intelligence Studio dependencies")
    parser.add_argument("--strict", action="store_true", help="Exit 1 on warnings")
    args = parser.parse_args()

    print(f"\n{CYAN}=== Audio Intelligence Studio — Dependency Verification ==={RESET}\n")

    # Python version
    print("Python runtime:")
    check_python_version()
    print()

    # System tools
    print("System tools (required):")
    check_tool("ffmpeg", "macOS: brew install ffmpeg | Ubuntu: sudo apt install ffmpeg")
    check_tool("ffprobe", "installed alongside ffmpeg")
    print()

    print("System tools (optional):")
    check_tool("yt-dlp", "pip install yt-dlp")
    check_tool("ollama", "https://ollama.ai/download")
    print()

    # Python packages — core
    print("Python packages — core:")
    check_import("fastapi")
    check_import("sqlalchemy")
    check_import("alembic")
    check_import("pydantic")
    check_import("cryptography")
    check_import("aiofiles")
    check_import("httpx")
    check_import("sse_starlette")
    check_import("yaml", import_as="yaml")
    check_import("ulid", import_as="ulid")
    print()

    # Python packages — audio
    print("Python packages — audio/ASR:")
    check_import("yt_dlp")
    check_import("faster_whisper")
    check_import("torch")
    check_import("torchaudio", optional=True)
    print()

    # Python packages — ML
    print("Python packages — ML/NLP:")
    check_import("sentence_transformers")
    check_import("bertopic", optional=True)
    check_import("umap", optional=True)
    check_import("hdbscan", optional=True)
    check_import("faiss", import_as="faiss")
    check_import("numpy")
    check_import("scipy")
    check_import("sklearn", import_as="sklearn")
    print()

    # Python packages — LLM
    print("Python packages — LLM/API:")
    check_import("openai")
    check_import("ollama")
    print()

    # Optional packages
    print("Python packages — optional (diarization):")
    check_import("pyannote.audio", import_as="pyannote.audio", optional=True)
    print()

    # ffmpeg capability check
    if shutil.which("ffmpeg"):
        print("ffmpeg capabilities:")
        check_ffmpeg_capabilities()
        print()

    # Ollama reachability
    print("Service checks:")
    check_ollama()
    print()

    # Summary
    total = ok_count + warn_count + fail_count
    print(f"{'─'*50}")
    print(f"Results: {GREEN}{ok_count} ok{RESET} | {YELLOW}{warn_count} warnings{RESET} | {RED}{fail_count} failures{RESET} / {total} checks")

    if fail_count > 0:
        print(f"\n{RED}FAIL{RESET}: {fail_count} required dependency/dependencies missing. Fix before proceeding.\n")
        sys.exit(1)
    elif warn_count > 0 and args.strict:
        print(f"\n{YELLOW}WARN{RESET}: {warn_count} warning(s) in strict mode.\n")
        sys.exit(1)
    elif warn_count > 0:
        print(f"\n{YELLOW}OK with warnings{RESET}: Some optional features may be unavailable.\n")
        sys.exit(0)
    else:
        print(f"\n{GREEN}ALL CHECKS PASSED{RESET}\n")
        sys.exit(0)


if __name__ == "__main__":
    main()
