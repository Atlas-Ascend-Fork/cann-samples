# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Use real executable version-query fixtures with the complete checker."""

import importlib.util
import logging
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest


def load_checker():
    source = Path(__file__).resolve().parents[2] / "scripts/check_env.py"
    spec = importlib.util.spec_from_file_location("sample_failed_version_query", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def command_file(tmp_path, text, status, stream, name="version-query-tool"):
    path = tmp_path / name
    path.write_text(
        f"#!{sys.executable}\nimport sys\nsys.{stream}.write({text!r})\nsys.exit({status})\n"
    )
    path.chmod(0o755)
    return str(path)


@pytest.mark.parametrize(
    "text", ["error references tool 99.0", "error references tool 1.0"]
)
@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_failed_queries_are_warnings_not_version_comparisons(
    tmp_path, capsys, monkeypatch, text, stream
):
    checker = load_checker()
    logger = logging.getLogger("sample_failed_query_test")
    logger.handlers = [logging.StreamHandler(sys.stdout)]
    logger.setLevel(logging.INFO)
    logger.propagate = False
    monkeypatch.setattr(checker, "_logger", logger)
    tool = command_file(tmp_path, text, 2, stream)
    assert checker.check_command(tool, min_version="3.10") is True
    output = capsys.readouterr().out
    assert "[WARN]" in output
    assert "[PASS]" not in output and "[FAIL]" not in output
    assert "status 2" in output


@pytest.mark.parametrize("text, expected", [("tool 99.0", True), ("tool 1.0", False)])
def test_successful_query_versions_keep_existing_comparison(tmp_path, text, expected):
    checker = load_checker()
    tool = command_file(tmp_path, text, 0, "stdout")
    assert checker.check_command(tool, min_version="3.10") is expected


@pytest.mark.parametrize(
    "version, minimum, accepted",
    [
        ("3.16.0-rc1", "3.16.0", False),
        ("3.16.0-rc1", "3.16", False),
        ("3.16.0", "3.16.0", True),
        ("3.16.0-1ubuntu1", "3.16.0", True),
        ("3.16.0-rc1-1ubuntu1", "3.16.0", False),
        ("3.17.0-rc1", "3.16.0", True),
        ("3.15.9", "3.16.0", False),
        ("3.16.0-rc2", "3.16.0-rc10", False),
        ("3.16.0-rc10", "3.16.0-rc10", True),
        ("3.16.0", "3.16.0-rc10", True),
    ],
)
def test_cmake_minimum_version(tmp_path, monkeypatch, version, minimum, accepted):
    checker = load_checker()
    command_file(tmp_path, f"cmake version {version}\n", 0, "stdout", name="cmake")
    monkeypatch.setenv("PATH", str(tmp_path))
    assert checker.check_command("cmake", min_version=minimum) is accepted


@pytest.mark.parametrize(
    "version, accepted",
    [
        ("3.10.0a1", False),
        ("3.10.0b2", False),
        ("3.10.0rc1", False),
        ("3.10.0", True),
        ("3.11.0rc1", True),
    ],
)
def test_python_minimum_version(version, accepted):
    checker = load_checker()
    result = subprocess.CompletedProcess(
        ["python3", "--version"], 0, f"Python {version}", ""
    )
    with (
        patch("shutil.which", return_value="python3"),
        patch("subprocess.run", return_value=result),
    ):
        assert checker.check_command("python3", min_version="3.10.0") is accepted


def test_version_query_keeps_version_with_non_utf8_diagnostic():
    checker = load_checker()
    code = r"import sys; print('tool 1.0'); sys.stderr.buffer.write(b'\xff')"
    assert not checker.check_command(sys.executable, min_version="3.10", version_args=["-c", code])


def test_failed_unparseable_query_keeps_warning_fallback(tmp_path):
    checker = load_checker()
    tool = command_file(tmp_path, "query not available", 2, "stderr")
    assert checker.check_command(tool, min_version="3.10") is True
