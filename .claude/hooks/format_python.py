"""PostToolUse hook: düzenlenen .py dosyasını ruff ile biçimlendirir. ruff kurulu değilse sessizce geçer."""
import json
import shutil
import subprocess
import sys

try:
    path = json.load(sys.stdin).get("tool_input", {}).get("file_path", "") or ""
except Exception:
    sys.exit(0)

if path.endswith(".py") and shutil.which("ruff"):
    subprocess.run(["ruff", "format", "--quiet", path], check=False)
    subprocess.run(["ruff", "check", "--fix", "--quiet", path], check=False)
sys.exit(0)
