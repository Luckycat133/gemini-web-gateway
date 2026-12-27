"""Unit tests for the lightweight Gemini Web HTTP API with sticky sessions."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("init_fails", [False, True])
def _make_fake_client(calls: list[dict], *, images_on_turn: bool = False):
    class FakeChat:
        def __init__(self, metadata=None, model=None):
            self.metadata = list(metadata) if metadata else []
            self.model = model

    class FakeImage:
        title = "Render"

        async def save(self, path="temp", filename=None, verbose=False, client=None):
            target = Path(path) / (filename or "gen.png")
            target.write_bytes(b"PNGDATA")
            return str(target)

    class FakeClient:
        client = object()

        def start_chat(self, **kwargs):
            return FakeChat(**kwargs)

        async def generate_content_stream(self, **kwargs):
            chat = kwargs["chat"]
            calls.append({**kwargs, "initial_metadata": list(chat.metadata)})
            is_followup = bool(chat.metadata)
            if not is_followup:
                chat.metadata = ["c_sticky_1", "r_1", "rc_1"]
                yield SimpleNamespace(
                    thoughts_delta="plan...",
                    thoughts="plan...",
                    text_delta="Hello <Foll",
                    text="Hello <Foll",
                    metadata=chat.metadata,
                    images=[],
                )
                yield SimpleNamespace(
                    thoughts_delta="",
                    thoughts="plan...",
                    text_delta='owUp label="Next" query="q"/>world',
                    text='Hello <FollowUp label="Next" query="q"/>world',
                    metadata=chat.metadata,
                    images=[FakeImage()] if images_on_turn else [],
                )
            else:
                chat.metadata = ["c_sticky_1", "r_2", "rc_2"]
                yield SimpleNamespace(
                    thoughts_delta="",
                    thoughts="",
                    text_delta="Second turn!",
                    text="Second turn!",
                    metadata=chat.metadata,
                    images=[],
                )

        async def generate_content(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                text="",
                metadata=["c_img_only", "r_i", "rc_i"],
                images=[FakeImage()],
            )

    return FakeClient()
