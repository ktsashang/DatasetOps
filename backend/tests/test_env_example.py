"""The example shows which settings exist. Real ones must never reach Git."""

import re
import shutil
import subprocess

import pytest

from services.database import BACKEND_DIR

EXAMPLE = BACKEND_DIR / ".env.example"


def test_example_has_every_setting_and_no_value():
    settings = dict(re.findall(r"^([A-Z_]+)=(.*)$", EXAMPLE.read_text(), re.MULTILINE))

    assert settings == {"DATABASE_URL": "", "LLM_BASE_URL": "", "LLM_MODEL": "", "LLM_API_KEY": ""}


@pytest.mark.parametrize("name, ignored", [
    (".env", True), ("backend/.env", True), ("backend/.env.local", True), ("backend/.env.example", False),
])
def test_git_ignores_real_settings_but_not_the_example(name, ignored):
    root = BACKEND_DIR.parent
    if not (root / ".git").exists() or not shutil.which("git"):
        pytest.skip("This is not a Git checkout.")

    answer = subprocess.run(["git", "check-ignore", "-q", name], cwd=root)

    assert answer.returncode == (0 if ignored else 1)
