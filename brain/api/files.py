"""REST API for session-only file uploads (used for current task, never saved to memory)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from brain.files.reader import ActiveFileStore
from shared.constants import API_V1_PREFIX

router = APIRouter(prefix=f"{API_V1_PREFIX}/files", tags=["files"])


@router.get("")
async def list_files(request: Request) -> dict[str, object]:
    store: ActiveFileStore = request.app.state.file_store
    return {
        "files": [
            {
                "file_id": f.file_id,
                "filename": f.filename,
                "size_bytes": f.size_bytes,
                "char_count": len(f.content),
                "uploaded_at": f.uploaded_at,
            }
            for f in store.list_files()
        ]
    }


@router.post("/upload")
async def upload_file(
    request: Request,
    file: Annotated[UploadFile, File(description="Text, Markdown, CSV, JSON, code, or PDF file.")],
) -> dict[str, object]:
    store: ActiveFileStore = request.app.state.file_store
    raw = await file.read()
    try:
        item = store.add_bytes(file.filename or "uploaded.txt", raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "file_id": item.file_id,
        "filename": item.filename,
        "size_bytes": item.size_bytes,
        "char_count": len(item.content),
        "uploaded_at": item.uploaded_at,
        "preview": item.content[:180],
    }


@router.delete("/{file_id}")
async def delete_file(request: Request, file_id: str) -> dict[str, object]:
    store: ActiveFileStore = request.app.state.file_store
    if not store.remove(file_id):
        raise HTTPException(status_code=404, detail="File not found.")
    return {"deleted": True, "file_id": file_id}
