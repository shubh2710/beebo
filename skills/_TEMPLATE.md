---
name: my_skill
description: One short sentence telling the model when to use this skill (max 200 characters).
action: capture_image
---
Notes for people only (not sent to the model).

Rules:
- `name`: lowercase letters, digits, underscore; 2-40 characters; unique.
- `action`: must be an action id registered in `brain/skills/actions.py` (`capture_image`, `run_command`).
- Optional `parameters`: `param_name:string:Short description` (separate multiple with `;`).
- Files starting with "_" (like this one) are ignored.
- Restart BRAIN after adding or editing a skill.
