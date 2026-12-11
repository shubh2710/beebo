"""Tests for session-only file upload, reading tool, and isolation from long-term memory."""

from pathlib import Path

from fastapi.testclient import TestClient

from brain.files.reader import ActiveFileStore
from brain.main import create_app
from brain.memory.vector_store import LightweightVectorMemory
from brain.skills.actions import ActionContext, build_builtin_actions


def test_session_file_store_and_read_action(tmp_path: Path) -> None:
    mem = LightweightVectorMemory(tmp_path / "m.db")
    files = ActiveFileStore()
    uploaded = files.add_bytes("notes.txt", b"Line 1: battery is 12V\nLine 2: L298N pins 17,27")
    assert uploaded.filename == "notes.txt"
    assert mem.count() == 0  # Files are NEVER auto-saved to long-term memory

    actions = build_builtin_actions()
    ctx = ActionContext(can_capture=False, vector_memory=mem, file_store=files)
    res = actions.run("read_file", {"filename": "notes.txt", "query": "battery"}, ctx)
    assert "battery is 12V" in res.result
    assert mem.count() == 0
    mem.close()


def test_files_rest_api(tmp_path: Path) -> None:
    app = create_app()
    app.state.vector_memory = LightweightVectorMemory(tmp_path / "m2.db")
    app.state.file_store = ActiveFileStore()
    client = TestClient(app)

    up = client.post(
        "/api/v1/files/upload",
        files={"file": ("sensor_log.csv", b"time,cm\n1,42.5\n2,18.0\n", "text/csv")},
    )
    assert up.status_code == 200
    file_id = up.json()["file_id"]

    listed = client.get("/api/v1/files")
    assert listed.status_code == 200
    assert len(listed.json()["files"]) == 1

    # Ensure long-term memory stayed empty
    assert app.state.vector_memory.count() == 0

    rem = client.delete(f"/api/v1/files/{file_id}")
    assert rem.status_code == 200
    assert client.get("/api/v1/files").json()["files"] == []
    app.state.vector_memory.close()
