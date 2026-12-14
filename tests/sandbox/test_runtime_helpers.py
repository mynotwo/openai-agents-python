from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath

import pytest

from agents.sandbox.session.runtime_helpers import (
    RESOLVE_WORKSPACE_PATH_HELPER,
    WORKSPACE_FINGERPRINT_HELPER,
    RuntimeHelperScript,
)

requires_posix_shell = pytest.mark.skipif(
    sys.platform == "win32",
    reason="runtime helper shell script tests require a POSIX shell",
)


def _install_resolve_helper(tmp_path: Path) -> Path:
    helper_path = tmp_path / "resolve-workspace-path"
    helper_path.write_text(RESOLVE_WORKSPACE_PATH_HELPER.content, encoding="utf-8")
    helper_path.chmod(0o755)
    return helper_path


def _install_fingerprint_helper(tmp_path: Path) -> Path:
    helper_path = tmp_path / "workspace-fingerprint"
    helper_path.write_text(WORKSPACE_FINGERPRINT_HELPER.content, encoding="utf-8")
    helper_path.chmod(0o755)
    return helper_path


def test_runtime_helper_from_content_uses_posix_install_path() -> None:
    helper = RuntimeHelperScript.from_content(
        name="test-helper",
        content="#!/bin/sh\nprintf 'ok\\n'",
    )

    assert isinstance(helper.install_path, PurePosixPath)
    assert helper.install_path.as_posix().startswith("/tmp/openai-agents/bin/test-helper-")
    assert str(helper.install_path).startswith("/tmp/openai-agents/bin/test-helper-")


@requires_posix_shell
def test_workspace_fingerprint_helper_treats_exclusions_as_literal(tmp_path: Path) -> None:
    helper_path = _install_fingerprint_helper(tmp_path)
    workspace = tmp_path / "workspace"
    excluded = workspace / "cache[1]"
    durable = workspace / "cache1"
    excluded.mkdir(parents=True)
    durable.mkdir()
    excluded_file = excluded / "remote.txt"
    durable_file = durable / "durable.txt"
    excluded_file.write_text("remote-one", encoding="utf-8")
    durable_file.write_text("durable-one", encoding="utf-8")

    def fingerprint() -> str:
        result = subprocess.run(
            [
                str(helper_path),
                str(workspace),
                "test-version",
                str(tmp_path / "fingerprint.json"),
                "manifest-digest",
                "cache[1]",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return str(json.loads(result.stdout)["fingerprint"])

    first = fingerprint()
    excluded_file.write_text("remote-two", encoding="utf-8")
    assert fingerprint() == first

    durable_file.write_text("durable-two", encoding="utf-8")
    assert fingerprint() != first


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="cloud workspace fingerprints use Linux tar; BSD tar has different exclusion semantics",
)
def test_workspace_fingerprint_detects_nested_paths_with_excluded_name(tmp_path: Path) -> None:
    helper_path = _install_fingerprint_helper(tmp_path)
    workspace = tmp_path / "workspace"
    excluded = workspace / "data/scratch.txt"
    durable = workspace / "app/data/users.csv"
    excluded.parent.mkdir(parents=True)
    durable.parent.mkdir(parents=True)
    excluded.write_text("scratch-one", encoding="utf-8")
    durable.write_text("id,name", encoding="utf-8")
    ordinary = workspace / "app/main.py"
    ordinary.write_text("print(1)", encoding="utf-8")

    def fingerprint() -> str:
        result = subprocess.run(
            [
                str(helper_path),
                str(workspace),
                "test-version",
                str(tmp_path / "fingerprint.json"),
                "manifest-digest",
                "data",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return str(json.loads(result.stdout)["fingerprint"])

    first = fingerprint()
    assert fingerprint() == first
    excluded.write_text("scratch-two", encoding="utf-8")
    assert fingerprint() == first

    durable.write_text("ID,NAME", encoding="utf-8")
    nested_changed = fingerprint()
    assert nested_changed != first

    ordinary.write_text("print(2)", encoding="utf-8")
    assert fingerprint() != nested_changed


@requires_posix_shell
def test_resolve_workspace_path_helper_allows_extra_root_symlink_target(tmp_path: Path) -> None:
    helper_path = _install_resolve_helper(tmp_path)
    workspace = tmp_path / "workspace"
    extra_root = tmp_path / "tmp"
    workspace.mkdir()
    extra_root.mkdir()
    target = extra_root / "result.txt"
    target.write_text("scratch output", encoding="utf-8")
    (workspace / "tmp-link").symlink_to(extra_root, target_is_directory=True)

    result = subprocess.run(
        [
            str(helper_path),
            str(workspace),
            str(workspace / "tmp-link" / "result.txt"),
            "0",
            str(extra_root),
            "0",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert result.stdout == f"{target.resolve(strict=False)}\n"
    assert result.stderr == ""


@requires_posix_shell
def test_resolve_workspace_path_helper_rejects_extra_root_when_not_allowed(
    tmp_path: Path,
) -> None:
    helper_path = _install_resolve_helper(tmp_path)
    workspace = tmp_path / "workspace"
    extra_root = tmp_path / "tmp"
    workspace.mkdir()
    extra_root.mkdir()
    target = extra_root / "result.txt"
    target.write_text("scratch output", encoding="utf-8")
    (workspace / "tmp-link").symlink_to(extra_root, target_is_directory=True)

    result = subprocess.run(
        [
            str(helper_path),
            str(workspace),
            str(workspace / "tmp-link" / "result.txt"),
            "0",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 111
    assert result.stdout == ""
    assert result.stderr == f"workspace escape: {target.resolve(strict=False)}\n"


@requires_posix_shell
def test_resolve_workspace_path_helper_rejects_extra_root_symlink_to_root(
    tmp_path: Path,
) -> None:
    helper_path = _install_resolve_helper(tmp_path)
    workspace = tmp_path / "workspace"
    root_alias = tmp_path / "root-alias"
    workspace.mkdir()
    root_alias.symlink_to(Path("/"), target_is_directory=True)

    result = subprocess.run(
        [
            str(helper_path),
            str(workspace),
            "/etc/passwd",
            "0",
            str(root_alias),
            "0",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 113
    assert result.stdout == ""
    assert result.stderr == (
        f"extra path grant must not resolve to filesystem root: {root_alias}\n"
    )


@requires_posix_shell
def test_resolve_workspace_path_helper_rejects_nested_read_only_extra_grant_on_write(
    tmp_path: Path,
) -> None:
    helper_path = _install_resolve_helper(tmp_path)
    workspace = tmp_path / "workspace"
    extra_root = tmp_path / "tmp"
    protected_root = extra_root / "protected"
    workspace.mkdir()
    protected_root.mkdir(parents=True)
    target = protected_root / "result.txt"
    target.write_text("scratch output", encoding="utf-8")
    (workspace / "tmp-link").symlink_to(extra_root, target_is_directory=True)

    result = subprocess.run(
        [
            str(helper_path),
            str(workspace),
            str(workspace / "tmp-link" / "protected" / "result.txt"),
            "1",
            str(extra_root),
            "0",
            str(protected_root),
            "1",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 114
    assert result.stdout == ""
    assert result.stderr == (
        f"read-only extra path grant: {protected_root}\n"
        f"resolved path: {target.resolve(strict=False)}\n"
    )


@requires_posix_shell
def test_resolve_workspace_path_helper_allows_nested_read_only_extra_grant_on_read(
    tmp_path: Path,
) -> None:
    helper_path = _install_resolve_helper(tmp_path)
    workspace = tmp_path / "workspace"
    extra_root = tmp_path / "tmp"
    protected_root = extra_root / "protected"
    workspace.mkdir()
    protected_root.mkdir(parents=True)
    target = protected_root / "result.txt"
    target.write_text("scratch output", encoding="utf-8")
    (workspace / "tmp-link").symlink_to(extra_root, target_is_directory=True)

    result = subprocess.run(
        [
            str(helper_path),
            str(workspace),
            str(workspace / "tmp-link" / "protected" / "result.txt"),
            "0",
            str(extra_root),
            "0",
            str(protected_root),
            "1",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert result.stdout == f"{target.resolve(strict=False)}\n"
    assert result.stderr == ""


@requires_posix_shell
def test_runtime_helper_present_command_verifies_integrity_and_hash_fallbacks(
    tmp_path: Path,
) -> None:
    install_path = tmp_path / "helpers" / "sample-helper"
    helper = RuntimeHelperScript(
        name="sample-helper",
        content="#!/bin/sh\nprintf 'expected\\n'",
        install_path=install_path,
    )

    install_result = subprocess.run(
        helper.install_command(),
        check=False,
        capture_output=True,
        text=True,
    )
    assert install_result.returncode == 0

    present_cmd = helper.present_command()
    assert subprocess.run(present_cmd, check=False, capture_output=True, text=True).returncode == 0

    # Verify each available SHA-256 CLI works in isolation without relying on the others.
    sh_path = shutil.which("sh") or "/bin/sh"
    available_hashers = [tool for tool in ("sha256sum", "shasum", "openssl") if shutil.which(tool)]
    assert available_hashers
    for tool in available_hashers:
        tool_path = shutil.which(tool)
        assert tool_path is not None
        isolated_bin = tmp_path / f"bin-{tool}"
        isolated_bin.mkdir()
        (isolated_bin / tool).symlink_to(tool_path)
        env = {**os.environ, "PATH": str(isolated_bin)}
        result = subprocess.run(
            (sh_path, *present_cmd[1:]),
            check=False,
            capture_output=True,
            text=True,
            env=env,
        )
        assert result.returncode == 0, f"{tool} fallback failed: {result.stderr}"

    # Missing SHA-256 utilities must fail closed so the caller reinstalls the helper.
    empty_bin = tmp_path / "bin-empty"
    empty_bin.mkdir()
    missing_hasher_result = subprocess.run(
        (sh_path, *present_cmd[1:]),
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": str(empty_bin)},
    )
    assert missing_hasher_result.returncode != 0

    # Non-executable and unreadable files must fail verification.
    install_path.chmod(0o444)
    assert subprocess.run(present_cmd, check=False, capture_output=True, text=True).returncode != 0
    install_path.chmod(0o111)
    assert subprocess.run(present_cmd, check=False, capture_output=True, text=True).returncode != 0
    install_path.chmod(0o555)
    assert subprocess.run(present_cmd, check=False, capture_output=True, text=True).returncode == 0

    # Tampered regular files must fail verification even when mode 0555 is preserved.
    tampered = install_path.with_suffix(".tampered")
    tampered.write_text("#!/bin/sh\nprintf 'tampered\\n'\n", encoding="utf-8")
    tampered.chmod(0o555)
    os.replace(tampered, install_path)
    assert subprocess.run(present_cmd, check=False, capture_output=True, text=True).returncode != 0

    # Symlinks must fail verification even when pointing to identical content.
    external = tmp_path / "external-identical"
    external.write_text(f"{helper.content}\n", encoding="utf-8")
    external.chmod(0o555)
    symlink_tmp = install_path.with_suffix(".symlink")
    symlink_tmp.symlink_to(external)
    os.replace(symlink_tmp, install_path)
    assert subprocess.run(present_cmd, check=False, capture_output=True, text=True).returncode != 0

    # Directories must fail verification.
    install_path.unlink()
    install_path.mkdir()
    assert subprocess.run(present_cmd, check=False, capture_output=True, text=True).returncode != 0


@requires_posix_shell
def test_runtime_helper_install_command_replaces_symlink_to_directory_safely(
    tmp_path: Path,
) -> None:
    target_dir = tmp_path / "protected-dir"
    target_dir.mkdir()
    sentinel = target_dir / "keep.txt"
    sentinel.write_text("intact", encoding="utf-8")

    install_path = tmp_path / "helpers" / "sample-helper"
    install_path.parent.mkdir(parents=True)
    install_path.symlink_to(target_dir, target_is_directory=True)

    helper = RuntimeHelperScript(
        name="sample-helper",
        content="#!/bin/sh\nprintf 'expected\\n'",
        install_path=install_path,
    )
    result = subprocess.run(
        helper.install_command(),
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert not install_path.is_symlink()
    assert install_path.is_file()
    assert install_path.read_text(encoding="utf-8").rstrip("\n") == helper.content
    assert sentinel.read_text(encoding="utf-8") == "intact"
