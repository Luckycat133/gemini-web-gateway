"""Shared lightweight test fakes for Gemini Web HTTP API tests."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any


class FakeChat:
    """Minimal chat stub supporting metadata and model attributes."""

    def __init__(self, metadata: Any = None, model: Any = None) -> None:
        self.metadata = list(metadata) if metadata else []
        self.model = model


class FakeImage:
    """Minimal generated image stub writing deterministic bytes to disk."""

    def __init__(self, *, title: str = "Render", payload: bytes = b"PNGDATA") -> None:
        self.title = title
        self._payload = payload

    async def save(
        self,
        path: str = "temp",
        filename: str | None = None,
        verbose: bool = False,
        client: Any = None,
    ) -> str:
        target = Path(path) / (filename or "gen.png")
        target.write_bytes(self._payload)
        return str(target)


class FakeImageScopeClient:
    """Minimal image generation/edit client stub recording scope and prompt calls."""

    _running = True
    client = None

    def __init__(self, captured: dict[str, object], *, image: FakeImage, check_files_bytes: bytes | None = None):
        self._captured = captured
        self._image = image
        self._check_files_bytes = check_files_bytes

    def start_chat(self, model: Any = None) -> SimpleNamespace:
        return SimpleNamespace(model=model)

    @contextmanager
    def image_generation_scope(
        self,
        *,
        aspect_ratio: str | None = None,
        resolution: str | None = None,
        output_format: str | None = None,
    ):
        self._captured["aspect_ratio"] = aspect_ratio
        self._captured["resolution"] = resolution
        self._captured["output_format"] = output_format
        yield

    async def generate_content(
        self,
        *,
        prompt: str,
        files: list[str] | None = None,
        model: Any = None,
        chat: Any = None,
        temporary: bool = False,
        timeout: Any = None,
    ) -> SimpleNamespace:
        self._captured["prompt"] = prompt
        self._captured["model"] = model
        if self._check_files_bytes is not None:
            self._captured["files_count"] = len(files or [])
            self._captured["files_exist"] = [Path(f).read_bytes() == self._check_files_bytes for f in (files or [])]
        return SimpleNamespace(images=[self._image], metadata=["c_0123456789abcdef"], text="")


def _make_fake_client(calls: list[dict], *, images_on_turn: bool = False):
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
