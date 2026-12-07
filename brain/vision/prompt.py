"""Instructions and JSON schema sent to the local vision model."""

ANALYZE_PROMPT = (
    "You are the vision system for a small desktop robot. "
    "Look at this image and describe only what is visible in front of the robot. "
    "Return JSON with three fields: "
    "description (one or two short sentences), "
    "objects (a list of distinct thing names you can see), "
    "and scene (a short label such as indoor, outdoor, or unknown). "
    "Do not invent objects. If the image is dark or unclear, say so and use an empty objects list."
)

# Sent as Ollama's `format` so the reply is JSON. The example values in the product
# spec are not listed here; the model fills the fields from the image.
OBSERVATION_FORMAT: dict[str, object] = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "objects": {"type": "array", "items": {"type": "string"}},
        "scene": {"type": "string"},
    },
    "required": ["description", "objects", "scene"],
    "additionalProperties": False,
}

# Short JSON only. Caps a slow CPU generation on the 16 GB laptop.
MAX_OUTPUT_TOKENS = 256

# Keep the model loaded between looks, then let Ollama unload it after the robot is idle.
KEEP_ALIVE = "10m"
