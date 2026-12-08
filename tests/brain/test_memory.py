"""Conversation memory tests: 10-chat window + compact summary with image notes."""

import asyncio

from brain.personality.memory import MAX_SUMMARY_CHARS, ChatExchange, ConversationMemory


def test_keeps_last_10_chats_and_compacts_older_ones_locally() -> None:
    memory = ConversationMemory(max_chats=10)
    for i in range(12):
        memory.record_exchange(f"hi {i}", f"hello {i}", image_note=f"desk {i}")
    compacted = asyncio.run(memory.compact_if_needed())

    assert compacted is True
    assert memory.exchange_count == 10
    assert "hi 0" in memory.summary
    assert "desk 0" in memory.summary
    assert len(memory.summary) <= MAX_SUMMARY_CHARS
    prompt = memory.format_for_prompt()
    assert "Memory:" in prompt
    assert "U: hi 11" in prompt


def test_compacts_using_async_summarizer_when_provided() -> None:
    seen: list[list[ChatExchange]] = []

    async def fake_summarizer(existing: str, dropped: list[ChatExchange]) -> str:
        seen.append(dropped)
        return "User showed a red mug and asked Beebo's name."

    memory = ConversationMemory(max_chats=2)
    memory.record_exchange("what is this?", "A red mug!", image_note="red mug on desk")
    memory.record_exchange("your name?", "I am Beebo!")
    memory.record_exchange("hello", "Hi hi!")
    assert asyncio.run(memory.compact_if_needed(summarizer=fake_summarizer)) is True
    assert len(seen) == 1 and len(seen[0]) == 1
    assert memory.summary == "User showed a red mug and asked Beebo's name."
    assert memory.exchange_count == 2
