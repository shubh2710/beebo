# API

Schemas live in `shared/schemas` and are the contract both apps validate against.

## GET /health
Liveness check.
```json
{"status": "ok", "service": "beebo-brain", "version": "0.1.0"}
```
Schema: `shared.schemas.HealthResponse`.

## POST /api/v1/vision/analyze
Send one JPEG or PNG as multipart field `image`. BRAIN forwards it to local Ollama and returns an observation. `processing_time_ms` is the Ollama round trip only.

Success (`200`):
```json
{
  "success": true,
  "observation": {
    "description": "A person is sitting nearby.",
    "objects": ["person", "chair"],
    "scene": "indoor"
  },
  "processing_time_ms": 1200,
  "error": null
}
```

Those observation strings are an example of the shape. The model writes them from the image; they are not hardcoded.

`reaction` is not part of this response. Milestone 5 adds it from a separate decision engine.

Failures use the same body with `success: false`, `observation: null`, and `error` set:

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

Planned (not implemented): `GET /api/v1/robot/state`.
