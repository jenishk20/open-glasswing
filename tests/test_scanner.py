"""Unit tests for the user-facing `open-glasswing scan` engine and GitHub Action report formatting."""

from pathlib import Path
from open_glasswing.scanner import LocalAgentWorkspace, ScanReport, _normalize_github_target


def test_normalize_github_target():
    assert _normalize_github_target("https://github.com/org/repo") == "https://github.com/org/repo.git"
    assert _normalize_github_target("https://github.com/org/repo/tree/main/src") == "https://github.com/org/repo.git"
    assert _normalize_github_target("acme-sec/bank-api") == "https://github.com/acme-sec/bank-api.git"
    assert _normalize_github_target(".") is None
    assert _normalize_github_target("/tmp/local-repo") is None


def test_local_workspace_tools_and_guardrails(tmp_path: Path):
    (tmp_path / "app").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "app" / "api.py").write_text(
        "def get_account(db, acct_id):\n    return db.execute(f'SELECT * FROM accounts WHERE id={acct_id}')\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_api.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")

    ws = LocalAgentWorkspace(tmp_path)

    # list_files + search_code + read_file
    files_out, done = ws.execute_tool("list_files", {})
    assert not done
    assert "app/api.py" in files_out

    hits, _ = ws.execute_tool("search_code", {"pattern": "SELECT \\* FROM"})
    assert "app/api.py:2:" in hits

    read_out, _ = ws.execute_tool("read_file", {"path": "app/api.py"})
    assert "def get_account" in read_out

    # Path traversal blocked
    bad_read, _ = ws.execute_tool("read_file", {"path": "../../etc/passwd"})
    assert "Error:" in bad_read

    # Editing test file strictly blocked
    test_edit, _ = ws.execute_tool(
        "edit_file",
        {"path": "tests/test_api.py", "old_text": "assert True", "new_text": "assert False"},
    )
    assert "BLOCKED:" in test_edit

    # Valid surgical edit produces clean unified diff
    ok_edit, _ = ws.execute_tool(
        "edit_file",
        {
            "path": "app/api.py",
            "old_text": "    return db.execute(f'SELECT * FROM accounts WHERE id={acct_id}')",
            "new_text": "    return db.execute('SELECT * FROM accounts WHERE id=?', (acct_id,))",
        },
    )
    assert ok_edit.startswith("OK (exact")
    diff = ws.build_unified_diff()
    assert "--- a/app/api.py" in diff
    assert "+++ b/app/api.py" in diff
    assert "+    return db.execute('SELECT * FROM accounts WHERE id=?', (acct_id,))" in diff


def test_scan_report_markdown_rendering():
    rep = ScanReport(
        target="acme/bank-api",
        model="accounts/fireworks/models/inkling-2-small",
        title="SQL Injection in get_account()",
        severity="CRITICAL",
        cwe="CWE-89",
        vulnerable_file="app/api.py",
        summary="Replaced f-string SQL interpolation with parameterized query.",
        diff="--- a/app/api.py\n+++ b/app/api.py\n@@ -1 +1 @@\n-old\n+new\n",
        turns_used=3,
        tool_calls_used=4,
        duration_seconds=6.4,
        trace=[{"turn": 1, "tool": "read_file", "args": '{"path":"app/api.py"}', "out": "..."}],
    )
    md = rep.to_markdown()
    assert "SQL Injection in get_account()" in md
    assert "`CRITICAL`" in md
    assert "`CWE-89`" in md
    assert "```diff" in md
    assert "Agent Investigation Trace (1 tool calls)" in md
