"""Tests for POST /v1/images/generations Gemini Web Mode 14 routing and option parsing."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from starlette.testclient import TestClient

from gemini_web_gateway import http_api
from gemini_web_gateway.routes_inference import _parse_image_generation_options


def test_parse_image_generation_options_maps_size_resolution_and_gif_constraints():
    assert _parse_image_generation_options({"size": "2048x2048"}) == ("1:1", "2K", None, None)
    assert _parse_image_generation_options({"size": "1792x1024", "resolution": "2k"}) == ("16:9", "2K", None, None)
    assert _parse_image_generation_options({"aspect_ratio": "9:16", "output_format": "gif"}) == (
        "9:16",
        None,
        "gif",
        None,
    )
    assert _parse_image_generation_options({"output_format": "gif", "resolution": "2K"})[3] is not None
    assert _parse_image_generation_options({"output_format": "gif", "aspect_ratio": "1:1"})[3] is not None
    assert _parse_image_generation_options({"resolution": "4K"})[3] is not None
    assert _parse_image_generation_options({"size": "999x999"})[3] is not None


def test_images_generations_enters_image_generation_scope_and_saves_gif(monkeypatch, tmp_path: Path):
    captured: dict[str, object] = {}

    class _FakeImage:
        title = "Animated"

        async def save(self, *, path: str, filename: str, verbose: bool = False, client=None):
            out = Path(path) / filename
            out.write_bytes(
                b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff!\xf9\x04\x01\x00\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"
            )
            return str(out)

    class _FakeClient:
        _running = True
        client = None

        def start_chat(self, model=None):
            return SimpleNamespace(model=model)

        @contextmanager
        def image_generation_scope(self, *, aspect_ratio=None, resolution=None, output_format=None):
            captured["aspect_ratio"] = aspect_ratio
            captured["resolution"] = resolution
            captured["output_format"] = output_format
            yield

        async def generate_content(self, *, prompt, model, chat, temporary, timeout):
            captured["prompt"] = prompt
            captured["model"] = model
            return SimpleNamespace(images=[_FakeImage()], metadata=["c_0123456789abcdef"], text="")

    async def _fake_init():
        return _FakeClient()

    async def _fake_cleanup(cids, retry_delay=1.5):
        captured["cleaned"] = list(cids)

    monkeypatch.setattr(http_api, "initialize_client", _fake_init)
    monkeypatch.setattr(http_api, "_cleanup_chat_ids", _fake_cleanup)
    monkeypatch.setattr(http_api, "_media_dir", lambda: tmp_path)

    app = http_api.create_app()
    with TestClient(app) as tc:
        # 1. Valid 2K image request
        resp = tc.post(
            "/v1/images/generations",
            json={
                "prompt": "a glowing prism",
                "aspect_ratio": "16:9",
                "resolution": "2K",
            },
        )
        assert resp.status_code == 200
        assert captured["aspect_ratio"] == "16:9"
        assert captured["resolution"] == "2K"
        assert captured["output_format"] is None
        assert resp.json()["data"][0]["url"].endswith(".gif")

        # 2. Valid GIF image request
        resp_gif = tc.post(
            "/v1/images/generations",
            json={
                "prompt": "bouncing cat",
                "aspect_ratio": "9:16",
                "output_format": "gif",
            },
        )
        assert resp_gif.status_code == 200
        assert captured["output_format"] == "gif"
        assert captured["resolution"] is None
        assert captured["prompt"] == "Generate a GIF: bouncing cat"

        # 3. Invalid GIF + resolution rejected with HTTP 400
        resp_bad = tc.post(
            "/v1/images/generations",
            json={
                "prompt": "bouncing cat",
                "output_format": "gif",
                "resolution": "2K",
            },
        )
        assert resp_bad.status_code == 400


def test_images_edits_supports_multipart_and_json_base64(monkeypatch, tmp_path: Path):
    import base64

    captured: dict[str, object] = {}
    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00"
        b"\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )

    class _FakeImage:
        title = "Edited"

        async def save(self, *, path: str, filename: str, verbose: bool = False, client=None):
            out = Path(path) / filename
            out.write_bytes(png_bytes)
            return str(out)

    class _FakeClient:
        _running = True
        client = None

        def start_chat(self, model=None):
            return SimpleNamespace(model=model)

        @contextmanager
        def image_generation_scope(self, *, aspect_ratio=None, resolution=None, output_format=None):
            captured["aspect_ratio"] = aspect_ratio
            captured["resolution"] = resolution
            captured["output_format"] = output_format
            yield

        async def generate_content(self, *, prompt, files=None, model=None, chat=None, temporary=False, timeout=None):
            captured["prompt"] = prompt
            captured["files_count"] = len(files or [])
            captured["files_exist"] = [Path(f).read_bytes() == png_bytes for f in (files or [])]
            return SimpleNamespace(images=[_FakeImage()], metadata=["c_0123456789abcdef"], text="")

    async def _fake_init():
        return _FakeClient()

    async def _fake_cleanup(cids, retry_delay=1.5):
        captured["cleaned"] = list(cids)

    monkeypatch.setattr(http_api, "initialize_client", _fake_init)
    monkeypatch.setattr(http_api, "_cleanup_chat_ids", _fake_cleanup)
    monkeypatch.setattr(http_api, "_media_dir", lambda: tmp_path)

    app = http_api.create_app()
    with TestClient(app) as tc:
        # 1. Multipart upload with 2 images
        resp = tc.post(
            "/v1/images/edits",
            data={"prompt": "blend into watercolor", "aspect_ratio": "4:3", "resolution": "2K"},
            files=[
                ("image[]", ("first.png", png_bytes, "image/png")),
                ("image[]", ("second.png", png_bytes, "image/png")),
            ],
        )
        assert resp.status_code == 200
        assert captured["files_count"] == 2
        assert captured["files_exist"] == [True, True]
        assert captured["aspect_ratio"] == "4:3"
        assert captured["resolution"] == "2K"
        assert str(captured["prompt"]).startswith("Edit the first attached image")
        assert resp.json()["data"][0]["url"].endswith(".png")

        # 2. JSON base64 data URL + b64_json response
        b64 = base64.b64encode(png_bytes).decode("ascii")
        resp_json = tc.post(
            "/v1/images/edits",
            json={
                "prompt": "make it night",
                "image": f"data:image/png;base64,{b64}",
                "response_format": "b64_json",
            },
        )
        assert resp_json.status_code == 200
        assert captured["files_count"] == 1
        assert str(captured["prompt"]).startswith("Edit this image:")
        assert resp_json.json()["data"][0]["b64_json"] == b64

        # 3. Missing image rejected with HTTP 400
        resp_missing = tc.post("/v1/images/edits", json={"prompt": "edit"})
        assert resp_missing.status_code == 400

        # 4. Invalid GIF + resolution rejected with HTTP 400
        resp_bad = tc.post(
            "/v1/images/edits",
            json={"prompt": "animate", "image": b64, "output_format": "gif", "resolution": "2K"},
        )
        assert resp_bad.status_code == 400

        # 5. Empty prompt rejected with HTTP 400
        resp_empty_prompt = tc.post(
            "/v1/images/edits",
            json={"prompt": "   ", "image": b64},
        )
        assert resp_empty_prompt.status_code == 400
