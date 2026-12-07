"""Turn the model JSON into an Observation, trimming overrun without inventing facts."""

import json

from pydantic import ValidationError

from brain.vision.errors import ModelOutputError
from shared.schemas.vision import Observation

_MAX_DESCRIPTION = 500
_MAX_SCENE = 80
_MAX_OBJECTS = 20
_MAX_OBJECT_NAME = 40


def parse_model_content(content: object) -> Observation:
    """Parse the assistant message. Raises ModelOutputError when it is unusable."""

    if not isinstance(content, str) or not content.strip():
        raise ModelOutputError("Ollama returned an empty observation.")
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ModelOutputError("Ollama returned text that is not JSON.") from exc
    return observation_from_payload(payload)


def observation_from_payload(payload: object) -> Observation:
    if not isinstance(payload, dict):
        raise ModelOutputError("Ollama JSON was not an object.")

    description = _clip(payload.get("description"), _MAX_DESCRIPTION)
    scene = _clip(payload.get("scene"), _MAX_SCENE)
    objects = _objects(payload.get("objects"))
    if not description or not scene:
        raise ModelOutputError("Ollama JSON was missing a description or a scene.")

    try:
        return Observation(description=description, objects=objects, scene=scene)
    except ValidationError as exc:
        raise ModelOutputError("Ollama JSON did not match the observation schema.") from exc


def _clip(value: object, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()[:limit].strip()


def _objects(value: object) -> list[str]:
    if not isinstance(value, list):
        raise ModelOutputError("Ollama JSON field 'objects' was not a list.")
    names: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        name = item.strip()[:_MAX_OBJECT_NAME].strip()
        if name and name not in names:
            names.append(name)
        if len(names) == _MAX_OBJECTS:
            break
    return names
