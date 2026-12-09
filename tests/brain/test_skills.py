"""Skill files, the skills loader, and the built-in capture_image action."""

from pathlib import Path

import pytest

from brain.skills.actions import ActionContext, ActionRegistry, ActionResult, build_builtin_actions
from brain.skills.loader import SkillError, load_skills, parse_skill
from shared.constants import ACTION_CAPTURE_IMAGE

_REPO_SKILLS = Path(__file__).resolve().parents[2] / "skills"
_KNOWN = {ACTION_CAPTURE_IMAGE}


def _skill_text(name: str = "look_around", description: str = "Look around.") -> str:
    return (
        "---\n"
        f"name: {name}\n"
        f"description: {description}\n"
        f"action: {ACTION_CAPTURE_IMAGE}\n"
        "---\n"
        "Notes for people.\n"
    )


def test_parse_skill_reads_front_matter() -> None:
    skill = parse_skill(_skill_text(), "look_around.md", _KNOWN)
    assert skill.name == "look_around"
    assert skill.description == "Look around."
    assert skill.action == ACTION_CAPTURE_IMAGE


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("name: x\n", "front-matter"),
        ("---\nname: look_around\ndescription: Hi.\n", "not closed"),
        (_skill_text(name="Bad-Name"), "name must be"),
        (_skill_text(description="x" * 201), "at most 200"),
        (_skill_text().replace(ACTION_CAPTURE_IMAGE, "fly"), "unknown action"),
    ],
)
def test_invalid_skill_is_rejected(text: str, message: str) -> None:
    with pytest.raises(SkillError, match=message):
        parse_skill(text, "bad.md", _KNOWN)


def test_missing_field_is_rejected() -> None:
    with pytest.raises(SkillError, match="missing description"):
        parse_skill("---\nname: look_around\naction: capture_image\n---\n", "x.md", _KNOWN)


def test_load_skills_skips_templates_and_bad_files(tmp_path: Path) -> None:
    (tmp_path / "look_around.md").write_text(_skill_text(), encoding="utf-8")
    (tmp_path / "_TEMPLATE.md").write_text(_skill_text(name="template"), encoding="utf-8")
    (tmp_path / "broken.md").write_text("no front matter", encoding="utf-8")
    (tmp_path / "duplicate.md").write_text(_skill_text(), encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")

    skills = load_skills(tmp_path)
    assert skills.names == ["look_around"]


def test_missing_folder_means_no_skills(tmp_path: Path) -> None:
    skills = load_skills(tmp_path / "does_not_exist")
    assert len(skills) == 0
    assert skills.declarations() == []


def test_declarations_expose_only_name_and_description(tmp_path: Path) -> None:
    (tmp_path / "look_around.md").write_text(_skill_text(), encoding="utf-8")
    declarations = load_skills(tmp_path).declarations()
    assert declarations == [{"name": "look_around", "description": "Look around."}]


def test_built_in_capture_skill_is_shipped() -> None:
    skills = load_skills(_REPO_SKILLS)
    assert "capture_image" in skills.names


def test_capture_skill_requests_photo_only_when_camera_is_available() -> None:
    skills = load_skills(_REPO_SKILLS)
    with_camera = skills.run("capture_image", {}, ActionContext(can_capture=True))
    no_camera = skills.run("capture_image", {}, ActionContext(can_capture=False))
    assert with_camera.requested_action == ACTION_CAPTURE_IMAGE
    assert no_camera.requested_action is None
    assert "not available" in no_camera.result


def test_unknown_skill_name_is_reported_to_the_model() -> None:
    skills = load_skills(_REPO_SKILLS)
    result = skills.run("juggle", {}, ActionContext(can_capture=True))
    assert result.requested_action is None
    assert "Unknown skill" in result.result


def test_new_actions_can_be_registered() -> None:
    registry: ActionRegistry = build_builtin_actions()

    def wave(_args: dict[str, object], _ctx: ActionContext) -> ActionResult:
        return ActionResult(result="waved")

    registry.register("wave", wave)
    assert "wave" in registry.action_ids()
    assert ACTION_CAPTURE_IMAGE in registry.action_ids()
    assert registry.run("wave", {}, ActionContext(can_capture=False)).result == "waved"
