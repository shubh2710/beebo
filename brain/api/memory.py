"""REST API for managing BEEBO's lightweight persistent vector memory."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from brain.memory.vector_store import LightweightVectorMemory
from shared.constants import API_V1_PREFIX

router = APIRouter(prefix=f"{API_V1_PREFIX}/memory", tags=["memory"])


class MemoryCreateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=300)
    category: str = Field(default="general", max_length=32)


@router.get("")
async def list_memories(request: Request, query: str = "") -> dict[str, object]:
    store: LightweightVectorMemory = request.app.state.vector_memory
    if query.strip():
        matches = store.search(query.strip(), top_k=20, min_score=0.1)
        items = [
            {
                "id": item.id,
                "text": item.text,
                "category": item.category,
                "created_at": item.created_at,
                "score": round(score, 3),
            }
            for item, score in matches
        ]
    else:
        items = [
            {
                "id": item.id,
                "text": item.text,
                "category": item.category,
                "created_at": item.created_at,
            }
            for item in store.list_all(limit=100)
        ]
    return {
        "count": store.count(),
        "summary": store.get_session_summary(),
        "items": items,
    }


@router.post("")
async def create_memory(request: Request, payload: MemoryCreateRequest) -> dict[str, object]:
    store: LightweightVectorMemory = request.app.state.vector_memory
    item, created = store.add(payload.text, category=payload.category)
    return {
        "created": created,
        "item": {
            "id": item.id,
            "text": item.text,
            "category": item.category,
            "created_at": item.created_at,
        },
        "count": store.count(),
    }


@router.delete("/{memory_id}")
async def delete_memory(request: Request, memory_id: int) -> dict[str, object]:
    store: LightweightVectorMemory = request.app.state.vector_memory
    deleted = store.delete(memory_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Memory item not found.")
    return {"deleted": True, "id": memory_id, "count": store.count()}


@router.delete("")
async def clear_memories(request: Request) -> dict[str, object]:
    store: LightweightVectorMemory = request.app.state.vector_memory
    removed = store.clear()
    return {"cleared": removed, "count": store.count()}
