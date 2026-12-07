# API

Schemas live in `shared/schemas` and are the contract both apps validate against.

## GET /health
Liveness check. BODY calls it at start-up and while the camera is off.
```json
{"status": "ok", "service": "beebo-brain", "version": "1.0.0"}
```
Schema: `shared.schemas.HealthResponse`.

## POST /api/v1/vision/analyze
Send one JPEG or PNG as multipart field `image`. BRAIN forwards it to local Ollama, then the personality turns the observation into a reaction. `processing_time_ms` is the Ollama round trip only.

Success (`200`):
```json
{
  "success": true,
  "observation": {
    "description": "A person is sitting nearby.",
    "objects": ["person", "chair"],
    "scene": "indoor"
  },
  "reaction": {"expression": "happy", "reason": "A person is here."},
  "processing_time_ms": 1200,
  "error": null
}
```

The observation strings are an example of the shape. The model writes them from the image; they are not hardcoded. The reaction comes from rules in `brain/decision/engine.py`, not from the model.

`expression` is one of `neutral`, `happy`, `curious`, `surprised`, `sleepy`, `sad`.

Failures use the same body with `success: false`, `observation: null`, `reaction: null`, and `error` set. A failed analysis does not change BEEBO's mood.

| Status | When |
| --- | --- |
| 400 | Empty upload, or not JPEG/PNG |
| 413 | Larger than `BEEBO_BRAIN_MAX_IMAGE_BYTES` |
| 422 | The `image` field is missing |
| 429 | Another analysis is already running |
| 502 | Ollama replied with unusable JSON |
| 503 | Ollama is down, or the model is not pulled |
| 504 | Ollama exceeded `BEEBO_BRAIN_OLLAMA_TIMEOUT_SECONDS` |
| 500 | Unexpected failure (details stay in the log) |

Schema: `shared.schemas.VisionAnalyzeResponse`.

## GET /api/v1/robot/state
Current mood (each level 0–1, already adjusted for elapsed time), the last reaction and observation, and how many images have been analyzed since BRAIN started.
```json
{
  "mood": {"energy": 0.72, "happiness": 0.75, "curiosity": 0.4},
  "last_reaction": {"expression": "happy", "reason": "A person is here."},
  "last_observation": {"description": "...", "objects": ["person"], "scene": "indoor"},
  "looks": 12
}
```
Schema: `shared.schemas.RobotState`.
