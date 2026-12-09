# API

Schemas live in `shared/schemas` and are the contract both apps validate against.

## GET /health
Liveness check. BODY calls it at start-up and while the camera is off.
```json
{"status": "ok", "service": "beebo-brain", "version": "1.0.0"}
```
Schema: `shared.schemas.HealthResponse`.

## POST /api/v1/vision/analyze
Send one JPEG or PNG as multipart field `image`. BRAIN sends it to Gemini, then the personality turns the observation into a reaction. `processing_time_ms` is the Gemini round trip only.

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
| 502 | Gemini replied with unusable JSON |
| 503 | Gemini is down, or the API key is missing or invalid |
| 504 | Gemini exceeded `BEEBO_BRAIN_GEMINI_TIMEOUT_SECONDS` |
| 500 | Unexpected failure (details stay in the log) |

Schema: `shared.schemas.VisionAnalyzeResponse`.

## POST /api/v1/chat
Form fields: `text` (required), `image` (optional JPEG/PNG), `allow_capture` (`true`/`false`, default `true`).

- Text only: the AI decides whether it needs a photo. It can call a skill from the `skills/` folder. If the skill needs a photo, the response has `reply: null` and `requested_action: "capture_image"`. BODY then takes a photo and sends the same text again with `image` and `allow_capture=false`.
- With `image`: BRAIN answers with a reply and a short description of the photo.

```json
{"success": true, "reply": "Ek kap dikh raha hai!", "requested_action": null, "reaction": {"expression": "curious", "reason": "Cup."}, "processing_time_ms": 900, "error": null}
```

Schema: `shared.schemas.ChatResponse`. Failure statuses match `/vision/analyze`.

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
