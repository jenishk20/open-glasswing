"""Local unit tests for the multi-turn agent tool specs, prompts, and anti-cheat paths."""

from open_glasswing.agent.sandbox_env import ModalAgentSandbox
from open_glasswing.agent.tools import AGENT_TOOL_SPECS, OPENAI_AGENT_TOOLS, build_agent_user_prompt
from open_glasswing.data.schemas import CVEInstance


def _sample_inst() -> CVEInstance:
    return CVEInstance(
        instance_id="acme__bank__1234",
        cve_id="CVE-2024-11111",
        cwe_ids=["CWE-639"],
        language="python",
        repo_url="https://github.com/acme/bank",
        base_commit="aaaa",
        fix_commit="bbbb",
        advisory_summary="IDOR bypass on /api/accounts endpoint.",
        source_files={"app/auth.py": "def check(): pass\n", "CHANGELOG.md": "notes"},
        test_files=["tests/test_auth.py"],
    )


def test_agent_tool_schemas_well_formed():
    names = [t["name"] for t in AGENT_TOOL_SPECS]
    assert names == ["read_file", "edit_file", "run_bash", "submit_patch"]
    assert len(OPENAI_AGENT_TOOLS) == 4
    assert all(t["type"] == "function" for t in OPENAI_AGENT_TOOLS)


def test_agent_prompt_no_hint_strips_advisory_and_changelog():
    inst = _sample_inst()
    hint = build_agent_user_prompt(inst, no_hint=False, max_turns=6)
    blind = build_agent_user_prompt(inst, no_hint=True, max_turns=6)
    assert "CVE-2024-11111" in hint
    assert "CVE-2024-11111" not in blind
    assert "IDOR bypass" not in blind
    assert "app/auth.py" in blind
    assert "CHANGELOG.md" not in blind


def test_safe_rel_path_blocks_traversal():
    sb = ModalAgentSandbox(_sample_inst(), run_whitecircle=False)
    assert sb._safe_rel_path("app/auth.py") == "app/auth.py"
    assert sb._safe_rel_path("./app/auth.py") == "app/auth.py"
    assert sb._safe_rel_path("../etc/passwd") is None
    assert sb._safe_rel_path("/etc/passwd") is None


def test_whitecircle_credit_exhausted_circuit_breaker():
    from types import SimpleNamespace
    from open_glasswing.config import Settings
    from open_glasswing.verifier.whitecircle_gate import WhiteCircleGate

    gate = WhiteCircleGate(
        Settings(
            whitecircle_enabled=True,
            whitecircle_api_key="wc_live_test",
            whitecircle_environment_id="env-123",
        )
    )
    verdict = gate._parse_result(
        SimpleNamespace(checked=False, flagged=False, note="Organization credit balance is insufficient for this request.")
    )
    assert not verdict.checked
    assert not verdict.flagged
    assert gate._credits_exhausted_note is not None
    # Subsequent call short-circuits cleanly without hitting the network
    v2 = gate.check_tool_call("run_bash", {"command": "pytest"})
    assert not v2.checked
    assert "insufficient" in v2.note.lower()
