"""Tests for the session-preloaded skills mode in AgentFlow.

Covers:
- SkillConfig validation for mode and preload_from fields
- AgentSkillsMixin._setup_skills in session mode (no activate_skill tool, no catalog)
- AgentSkillsMixin._build_skill_prompts in session mode (reads state, loads content)
- Edge cases: missing skill, empty skill_name, hot_reload behaviour, caching
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tenxgraph.core.skills.models import SkillConfig


# ────────────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────────────


def _make_skill_dir(
    tmp_path: Path,
    name: str,
    *,
    description: str = "A test skill",
    body: str = "# Skill body\nSome instructions.",
    triggers: list[str] | None = None,
) -> Path:
    """Create a minimal skill directory with a SKILL.md."""
    skill_dir = tmp_path / name
    skill_dir.mkdir(parents=True, exist_ok=True)

    yaml_lines = [f"name: {name}", f"description: {description}"]
    if triggers:
        yaml_lines.append("metadata:")
        yaml_lines.append("  triggers:")
        for t in triggers:
            yaml_lines.append(f"    - {t}")

    yaml_section = "\n".join(yaml_lines)
    content = f"---\n{yaml_section}\n---\n{body}"
    (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")
    return skill_dir


def _make_mixin(tool_node=None):
    """Return a fresh AgentSkillsMixin with a pre-set _tool_node."""
    from tenxgraph.core.graph.agent_internal.skills import AgentSkillsMixin

    mixin = AgentSkillsMixin()
    mixin._tool_node = tool_node
    return mixin


# ────────────────────────────────────────────────────────────────────────────
# 1. SkillConfig model validation
# ────────────────────────────────────────────────────────────────────────────


class TestSkillConfigSessionMode:
    def test_default_mode_is_on_demand(self):
        cfg = SkillConfig()
        assert cfg.mode == "on-demand"

    def test_session_mode_accepted(self):
        cfg = SkillConfig(mode="session", preload_from="SKILL_NAME")
        assert cfg.mode == "session"
        assert cfg.preload_from == "SKILL_NAME"

    def test_invalid_mode_raises(self):
        with pytest.raises(ValidationError):
            SkillConfig(mode="unknown")

    def test_preload_from_none_by_default(self):
        cfg = SkillConfig()
        assert cfg.preload_from is None

    def test_preload_from_strips_whitespace(self):
        cfg = SkillConfig(preload_from="  MY_FIELD  ")
        assert cfg.preload_from == "MY_FIELD"

    def test_preload_from_empty_string_raises(self):
        with pytest.raises(ValidationError, match="preload_from must not be an empty string"):
            SkillConfig(preload_from="")

    def test_preload_from_non_identifier_raises(self):
        with pytest.raises(ValidationError, match="not a valid Python identifier"):
            SkillConfig(preload_from="my-field")  # hyphens not allowed

    def test_preload_from_valid_identifier_accepted(self):
        cfg = SkillConfig(preload_from="skill_name_123")
        assert cfg.preload_from == "skill_name_123"


# ────────────────────────────────────────────────────────────────────────────
# 2. _setup_skills — session mode
# ────────────────────────────────────────────────────────────────────────────


class TestSetupSkillsSessionMode:
    def test_session_mode_does_not_require_tool_node(self, tmp_path: Path):
        """Session mode should not raise even when no ToolNode is configured."""
        _make_skill_dir(tmp_path, "fashion")

        mixin = _make_mixin(tool_node=None)
        cfg = SkillConfig(skills_dir=str(tmp_path), mode="session", preload_from="SKILL_NAME")
        # Should not raise RuntimeError about missing ToolNode
        mixin._setup_skills(cfg)

        assert mixin._skills_config is not None
        assert mixin._skills_registry is not None

    def test_session_mode_no_catalog_prompt(self, tmp_path: Path):
        """The skill catalog must not be built in session mode."""
        _make_skill_dir(tmp_path, "fashion", triggers=["show me clothes"])

        mixin = _make_mixin(tool_node=None)
        mixin._setup_skills(
            SkillConfig(skills_dir=str(tmp_path), mode="session", preload_from="SKILL_NAME")
        )

        assert mixin._skill_catalog_prompt is None

    def test_session_mode_no_activate_tool_added(self, tmp_path: Path):
        """activate_skill must not be queued or attached in session mode."""
        _make_skill_dir(tmp_path, "fashion")

        from tenxgraph.core.graph.tool_node import ToolNode

        tool_node = ToolNode([])
        mixin = _make_mixin(tool_node=tool_node)
        mixin._setup_skills(
            SkillConfig(skills_dir=str(tmp_path), mode="session", preload_from="SKILL_NAME")
        )

        assert "activate_skill" not in tool_node._funcs
        assert not getattr(mixin, "_extra_tools", [])

    def test_session_mode_no_extra_tools_queued_without_tool_node(self, tmp_path: Path):
        """When no ToolNode is configured, no _extra_tools list should be created."""
        _make_skill_dir(tmp_path, "fashion")

        mixin = _make_mixin(tool_node=None)
        mixin._setup_skills(
            SkillConfig(skills_dir=str(tmp_path), mode="session", preload_from="SKILL_NAME")
        )

        assert getattr(mixin, "_extra_tools", None) is None

    def test_session_mode_registers_resource_tool_for_bundled_files(self, tmp_path: Path):
        from tenxgraph.core.graph.tool_node import ToolNode

        skill_dir = _make_skill_dir(tmp_path, "fashion")
        (skill_dir / "references").mkdir()
        (skill_dir / "references" / "catalog.md").write_text("items")

        tool_node = ToolNode([])
        mixin = _make_mixin(tool_node=tool_node)
        mixin._setup_skills(
            SkillConfig(skills_dir=str(tmp_path), mode="session", preload_from="SKILL_NAME")
        )

        assert set(tool_node._funcs) == {"read_skill_resource"}
        result = mixin._build_skill_prompts(SimpleNamespace(SKILL_NAME="fashion"), [])
        assert "<file>references/catalog.md</file>" in result[0]["content"]
        assert "read_skill_resource(" in result[0]["content"]

    def test_session_mode_bundled_files_without_tool_node(self, tmp_path: Path):
        """Without a ToolNode, files are listed but no read hint is given."""
        skill_dir = _make_skill_dir(tmp_path, "fashion")
        (skill_dir / "references").mkdir()
        (skill_dir / "references" / "catalog.md").write_text("items")

        mixin = _make_mixin(tool_node=None)
        mixin._setup_skills(
            SkillConfig(skills_dir=str(tmp_path), mode="session", preload_from="SKILL_NAME")
        )

        assert getattr(mixin, "_extra_tools", None) is None
        result = mixin._build_skill_prompts(SimpleNamespace(SKILL_NAME="fashion"), [])
        assert "<file>references/catalog.md</file>" in result[0]["content"]
        assert "read_skill_resource(" not in result[0]["content"]

    def test_on_demand_mode_still_works_with_named_tool_node(self, tmp_path: Path):
        """Ensure on-demand mode is unaffected by the new session-mode branching."""
        _make_skill_dir(tmp_path, "support")

        mixin = _make_mixin(tool_node=None)
        mixin.tool_node_name = "TOOL"
        mixin._setup_skills(SkillConfig(skills_dir=str(tmp_path), mode="on-demand"))

        assert getattr(mixin, "_extra_tools", None) is not None
        assert len(mixin._extra_tools) == 1


# ────────────────────────────────────────────────────────────────────────────
# 3. _build_skill_prompts — session mode
# ────────────────────────────────────────────────────────────────────────────


class TestBuildSkillPromptsSessionMode:
    def _setup(self, tmp_path: Path, skill_name: str, body: str, preload_from: str = "SKILL_NAME"):
        _make_skill_dir(tmp_path, skill_name, body=body)
        mixin = _make_mixin(tool_node=None)
        mixin._setup_skills(
            SkillConfig(
                skills_dir=str(tmp_path),
                mode="session",
                preload_from=preload_from,
            )
        )
        return mixin

    def test_injects_skill_content_as_system_message(self, tmp_path: Path):
        body = "# Fashion Expert\nYou are an expert fashion advisor."
        mixin = self._setup(tmp_path, "fashion", body=body)

        state = SimpleNamespace(SKILL_NAME="fashion")
        base = [{"role": "system", "content": "Be helpful"}]
        result = mixin._build_skill_prompts(state, base)

        assert len(result) == 2
        assert result[0] == base[0]
        assert result[1]["role"] == "system"
        assert "Fashion Expert" in result[1]["content"]
        assert result[1]["content"].startswith('<skill_content name="fashion">')

    def test_no_skill_content_when_state_field_empty(self, tmp_path: Path):
        _make_skill_dir(tmp_path, "fashion")
        mixin = _make_mixin(tool_node=None)
        mixin._setup_skills(
            SkillConfig(skills_dir=str(tmp_path), mode="session", preload_from="SKILL_NAME")
        )

        state = SimpleNamespace(SKILL_NAME="")
        base = [{"role": "system", "content": "Be helpful"}]
        result = mixin._build_skill_prompts(state, base)

        assert result == base

    def test_no_skill_content_when_state_is_none(self, tmp_path: Path):
        _make_skill_dir(tmp_path, "fashion")
        mixin = _make_mixin(tool_node=None)
        mixin._setup_skills(
            SkillConfig(skills_dir=str(tmp_path), mode="session", preload_from="SKILL_NAME")
        )

        base = [{"role": "system", "content": "Be helpful"}]
        result = mixin._build_skill_prompts(None, base)

        assert result == base

    def test_no_skill_content_when_state_field_missing(self, tmp_path: Path):
        _make_skill_dir(tmp_path, "fashion")
        mixin = _make_mixin(tool_node=None)
        mixin._setup_skills(
            SkillConfig(skills_dir=str(tmp_path), mode="session", preload_from="SKILL_NAME")
        )

        # State has no SKILL_NAME attribute
        state = SimpleNamespace(OTHER_FIELD="something")
        base = [{"role": "system", "content": "Be helpful"}]
        result = mixin._build_skill_prompts(state, base)

        assert result == base

    def test_no_skill_content_when_skill_not_found_in_registry(self, tmp_path: Path):
        """Unknown skill names return empty content — no system message appended."""
        _make_skill_dir(tmp_path, "fashion")
        mixin = _make_mixin(tool_node=None)
        mixin._setup_skills(
            SkillConfig(skills_dir=str(tmp_path), mode="session", preload_from="SKILL_NAME")
        )

        state = SimpleNamespace(SKILL_NAME="nonexistent-skill")
        base = [{"role": "system", "content": "Be helpful"}]
        result = mixin._build_skill_prompts(state, base)

        assert result == base

    def test_does_not_mutate_original_list(self, tmp_path: Path):
        body = "# Fashion Expert\nInstructions here."
        mixin = self._setup(tmp_path, "fashion", body=body)

        state = SimpleNamespace(SKILL_NAME="fashion")
        base = [{"role": "system", "content": "Be helpful"}]
        original_len = len(base)
        mixin._build_skill_prompts(state, base)

        assert len(base) == original_len

    def test_preload_from_reads_custom_field_name(self, tmp_path: Path):
        body = "# Bridal Expert\nSpecialize in bridal wear."
        _make_skill_dir(tmp_path, "bridal", body=body)
        mixin = _make_mixin(tool_node=None)
        mixin._setup_skills(
            SkillConfig(
                skills_dir=str(tmp_path),
                mode="session",
                preload_from="AI_PERSONA",
            )
        )

        state = SimpleNamespace(AI_PERSONA="bridal")
        base = [{"role": "system", "content": "You are helpful"}]
        result = mixin._build_skill_prompts(state, base)

        assert len(result) == 2
        assert "Bridal Expert" in result[1]["content"]

    def test_caching_stores_content_after_first_call(self, tmp_path: Path):
        body = "# Fashion Expert\nInstructions."
        mixin = self._setup(tmp_path, "fashion", body=body)

        state = SimpleNamespace(SKILL_NAME="fashion")
        base = [{"role": "system", "content": "Be helpful"}]

        # First call should populate the registry's body cache
        mixin._build_skill_prompts(state, base)
        assert "Fashion Expert" in mixin._skills_registry._bodies["fashion"][1]

    def test_multiple_skills_cached_independently(self, tmp_path: Path):
        _make_skill_dir(tmp_path, "fashion", body="# Fashion skill body")
        _make_skill_dir(tmp_path, "bridal", body="# Bridal skill body")

        mixin = _make_mixin(tool_node=None)
        mixin._setup_skills(
            SkillConfig(skills_dir=str(tmp_path), mode="session", preload_from="SKILL_NAME")
        )

        base = [{"role": "system", "content": "Be helpful"}]
        mixin._build_skill_prompts(SimpleNamespace(SKILL_NAME="fashion"), base)
        mixin._build_skill_prompts(SimpleNamespace(SKILL_NAME="bridal"), base)

        bodies = mixin._skills_registry._bodies
        assert "Fashion skill body" in bodies["fashion"][1]
        assert "Bridal skill body" in bodies["bridal"][1]

    def test_no_preload_from_returns_base_prompt(self, tmp_path: Path):
        """mode='session' without preload_from raises at config creation time."""
        with pytest.raises(ValidationError, match="preload_from.*must be set"):
            SkillConfig(skills_dir=str(tmp_path), mode="session", preload_from=None)

    def test_session_mode_no_catalog_in_output(self, tmp_path: Path):
        """The skill catalog must never appear in session-mode prompts."""
        _make_skill_dir(tmp_path, "fashion", triggers=["show me dresses"])
        mixin = _make_mixin(tool_node=None)
        mixin._setup_skills(
            SkillConfig(
                skills_dir=str(tmp_path),
                mode="session",
                preload_from="SKILL_NAME",
                inject_catalog=True,  # ignored in session mode
            )
        )

        state = SimpleNamespace(SKILL_NAME="fashion")
        base = [{"role": "system", "content": "Be helpful"}]
        result = mixin._build_skill_prompts(state, base)

        combined = " ".join(m.get("content", "") for m in result)
        assert "<available_skills>" not in combined
        assert "activate_skill" not in combined


# ────────────────────────────────────────────────────────────────────────────
# 3b. preload list: skills and skill files
# ────────────────────────────────────────────────────────────────────────────


class TestPreloadList:
    def _setup(self, tmp_path: Path):
        fashion = _make_skill_dir(tmp_path, "fashion", body="Fashion body")
        _make_skill_dir(tmp_path, "bridal", body="Bridal body")
        (fashion / "references").mkdir()
        (fashion / "references" / "colors.md").write_text("Red & blue", encoding="utf-8")
        mixin = _make_mixin(tool_node=None)
        config = SkillConfig(skills_dir=str(tmp_path), mode="session", preload_from="SKILLS")
        mixin._setup_skills(config)
        return mixin, config, fashion

    def _build(self, mixin, value):
        base = [{"role": "system", "content": "Be helpful"}]
        result = mixin._build_skill_prompts(SimpleNamespace(SKILLS=value), base)
        assert result[0] == base[0]
        return [m["content"] for m in result[1:]]

    def test_str_entry_matches_format_skill_content(self, tmp_path: Path):
        from tenxgraph.core.skills.activation import format_skill_content

        mixin, config, _ = self._setup(tmp_path)
        expected = format_skill_content(
            mixin._skills_registry, "fashion", config, can_read_files=mixin._skill_files_readable
        )
        assert self._build(mixin, "fashion") == [expected]
        assert self._build(mixin, ["fashion"]) == [expected]

    def test_list_injects_skill_and_resource_in_order(self, tmp_path: Path):
        from tenxgraph.core.skills.activation import format_skill_resource

        mixin, _, _ = self._setup(tmp_path)
        out = self._build(mixin, ["bridal", "fashion/references/colors.md", "fashion"])
        assert len(out) == 3
        assert out[0].startswith('<skill_content name="bridal">')
        assert out[1] == format_skill_resource("fashion", "references/colors.md", "Red & blue")
        assert out[2].startswith('<skill_content name="fashion">')

    def test_missing_skill_and_file_skipped_with_warning(self, tmp_path: Path, caplog):
        mixin, _, _ = self._setup(tmp_path)
        with caplog.at_level("WARNING"):
            out = self._build(
                mixin, ["nope", "nope/a.md", "fashion/missing.md", "fashion/references/colors.md"]
            )
        assert len(out) == 1
        assert 'path="references/colors.md"' in out[0]
        assert "nope" in caplog.text
        assert "missing.md" in caplog.text

    def test_path_escape_rejected(self, tmp_path: Path, caplog):
        mixin, _, fashion = self._setup(tmp_path)
        (fashion / "link.md").symlink_to(tmp_path / "bridal" / "SKILL.md")
        entries = [
            "fashion/../bridal/SKILL.md",
            "fashion//etc/passwd",
            "fashion/link.md",
        ]
        with caplog.at_level("WARNING"):
            out = self._build(mixin, entries)
        assert out == []
        assert "Bridal body" not in caplog.text
        assert caplog.text.count("skipped") == 3

    def test_directory_and_binary_skipped(self, tmp_path: Path, caplog):
        mixin, _, fashion = self._setup(tmp_path)
        (fashion / "logo.bin").write_bytes(b"\x00\x01\x02")
        with caplog.at_level("WARNING"):
            out = self._build(mixin, ["fashion/references", "fashion/logo.bin"])
        assert out == []
        assert "directory" in caplog.text
        assert "binary" in caplog.text

    def test_binary_file_with_nul_beyond_8kib_skipped(self, tmp_path: Path, caplog):
        mixin, _, fashion = self._setup(tmp_path)
        (fashion / "late_nul.bin").write_bytes(b"a" * 9_000 + b"\x00" + b"binary")
        with caplog.at_level("WARNING"):
            out = self._build(mixin, ["fashion/late_nul.bin", "fashion/references/colors.md"])
        assert len(out) == 1
        assert 'path="references/colors.md"' in out[0]
        assert all("\x00" not in msg for msg in out)
        assert "late_nul.bin" in caplog.text
        assert "binary" in caplog.text

    def test_duplicates_dropped_keeping_first(self, tmp_path: Path):
        mixin, _, _ = self._setup(tmp_path)
        out = self._build(mixin, ["fashion", "bridal", "fashion"])
        assert [o.split('"')[1] for o in out] == ["fashion", "bridal"]

    def test_repeated_calls_byte_identical(self, tmp_path: Path):
        mixin, _, _ = self._setup(tmp_path)
        entries = ["fashion/references/colors.md", "bridal", "fashion"]
        assert self._build(mixin, entries) == self._build(mixin, entries)

    @pytest.mark.parametrize("value", [[], "", None])
    def test_empty_value_injects_nothing(self, tmp_path: Path, caplog, value):
        mixin, _, _ = self._setup(tmp_path)
        with caplog.at_level("WARNING"):
            assert self._build(mixin, value) == []
        assert "require a skill name" in caplog.text

    def test_read_skill_resource_tool_output_unchanged(self, tmp_path: Path):
        from tenxgraph.core.skills.activation import make_read_skill_resource_tool

        mixin, config, _ = self._setup(tmp_path)
        tool = make_read_skill_resource_tool(mixin._skills_registry, config)
        assert tool("fashion", "references/colors.md") == (
            '<skill_resource skill="fashion" path="references/colors.md">\nRed & blue\n'
            "</skill_resource>"
        )

    def test_non_iterable_value_injects_nothing_without_raising(self, tmp_path: Path, caplog):
        mixin, _, _ = self._setup(tmp_path)
        with caplog.at_level("WARNING"):
            assert self._build(mixin, 42) == []
        assert "require a skill name" in caplog.text

    def test_non_string_items_skipped_with_warning(self, tmp_path: Path, caplog):
        mixin, _, _ = self._setup(tmp_path)
        with caplog.at_level("WARNING"):
            out = self._build(mixin, ["fashion", {"x": 1}, ["y"]])
        assert len(out) == 1
        assert out[0].startswith('<skill_content name="fashion">')
        assert "not strings were skipped" in caplog.text


# ────────────────────────────────────────────────────────────────────────────
# 4. on-demand mode still works (regression guard)
# ────────────────────────────────────────────────────────────────────────────


class TestOnDemandModeRegression:
    def test_catalog_still_appended_in_on_demand(self, tmp_path: Path):
        from tenxgraph.core.graph.tool_node import ToolNode

        _make_skill_dir(tmp_path, "support", triggers=["need help"])

        mixin = _make_mixin(tool_node=ToolNode([]))
        mixin._setup_skills(
            SkillConfig(skills_dir=str(tmp_path), mode="on-demand", inject_catalog=True)
        )

        base = [{"role": "system", "content": "Be helpful"}]
        result = mixin._build_skill_prompts(None, base)

        assert len(result) == 2
        assert "<available_skills>" in result[1]["content"]

    def test_on_demand_does_not_use_state_for_skill_selection(self, tmp_path: Path):
        """State.SKILL_NAME is irrelevant in on-demand mode."""
        from tenxgraph.core.graph.tool_node import ToolNode

        _make_skill_dir(tmp_path, "support", triggers=["need help"])

        mixin = _make_mixin(tool_node=ToolNode([]))
        mixin._setup_skills(SkillConfig(skills_dir=str(tmp_path), mode="on-demand"))

        state = SimpleNamespace(SKILL_NAME="support")
        base = [{"role": "system", "content": "Be helpful"}]
        result = mixin._build_skill_prompts(state, base)

        # on-demand only adds the catalog, not the skill body directly
        content = " ".join(m.get("content", "") for m in result)
        assert "<available_skills>" in content
        assert "Skill body" not in content
