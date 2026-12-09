"""Reads skill .md files from the skills folder.

A skill file starts with a small front-matter block:

    ---
    name: capture_image
    description: Short sentence the model reads to decide when to use this skill.
    action: capture_image
    ---
    Optional notes for humans. These are not sent to the model.

Files whose name starts with "_" (such as _TEMPLATE.md) are ignored.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from brain.skills.actions import ActionContext, ActionRegistry, ActionResult, build_builtin_actions

logger = logging.getLogger(__name__)

_NAME = re.compile(r"^[a-z][a-z0-9_]{1,39}$")
_MAX_DESCRIPTION = 200
_REQUIRED = ("name", "description", "action")


class SkillError(ValueError):
    """A skill file is missing a field or refers to an unknown action."""


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    action: str
    source: str


class SkillSet:
    """Loaded skills plus the actions they can run. Passed to the model as function declarations."""

    def __init__(self, skills: list[Skill], actions: ActionRegistry) -> None:
        self._skills = {skill.name: skill for skill in skills}
        self._actions = actions

    def __len__(self) -> int:
        return len(self._skills)

    @property
    def names(self) -> list[str]:
        return sorted(self._skills)

    def declarations(self) -> list[dict[str, object]]:
        """Function declarations for Gemini: name + short description, no parameters."""

        return [
            {"name": skill.name, "description": skill.description}
            for skill in sorted(self._skills.values(), key=lambda s: s.name)
        ]

    def run(self, name: str, args: dict[str, object], ctx: ActionContext) -> ActionResult:
        skill = self._skills.get(name)
        if skill is None:
            return ActionResult(result=f"Unknown skill: {name}.")
        return self._actions.run(skill.action, dict(args), ctx)


def parse_skill(text: str, source: str, known_actions: set[str]) -> Skill:
    fields = _front_matter(text, source)
    missing = [key for key in _REQUIRED if not fields.get(key)]
    if missing:
        raise SkillError(f"{source}: missing {', '.join(missing)}")
    name, description, action = fields["name"], fields["description"], fields["action"]
    if not _NAME.match(name):
        raise SkillError(f"{source}: name must be lowercase letters, digits or _ (2-40 chars)")
    if len(description) > _MAX_DESCRIPTION:
        raise SkillError(f"{source}: description must be at most {_MAX_DESCRIPTION} characters")
    if action not in known_actions:
        raise SkillError(f"{source}: unknown action '{action}'")
    return Skill(name=name, description=description, action=action, source=source)


def load_skills(folder: str | Path, actions: ActionRegistry | None = None) -> SkillSet:
    registry = actions or build_builtin_actions()
    known = set(registry.action_ids())
    root = Path(folder)
    skills: list[Skill] = []
    if not root.is_dir():
        logger.info("no skills folder at %s; BEEBO has no skills", root)
        return SkillSet(skills, registry)

    for path in sorted(root.glob("*.md")):
        if path.name.startswith("_"):
            continue
        try:
            skill = parse_skill(path.read_text(encoding="utf-8"), path.name, known)
        except (OSError, SkillError) as exc:
            logger.warning("[SKILL] skipped: %s", exc)
            continue
        if any(existing.name == skill.name for existing in skills):
            logger.warning("[SKILL] skipped %s: duplicate name '%s'", path.name, skill.name)
            continue
        skills.append(skill)

    logger.info(
        "[SKILL] loaded %d skill(s): %s", len(skills), ", ".join(s.name for s in skills) or "none"
    )
    return SkillSet(skills, registry)


def _front_matter(text: str, source: str) -> dict[str, str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise SkillError(f"{source}: file must start with a '---' front-matter block")
    fields: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            return fields
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        fields[key.strip().lower()] = value.strip().strip('"').strip("'")
    raise SkillError(f"{source}: front matter is not closed with '---'")
