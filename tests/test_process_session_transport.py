"""Offline unit tests for /v1/processSession transport and HTTP API routing."""

from __future__ import annotations

import base64
import asyncio
import json
import urllib.parse
from types import SimpleNamespace

import pytest

from gemini_web_gateway import http_api
from gemini_web_core.services import process_session_transport as ps


@pytest.mark.parametrize(
    "phase",
    [
        "complete",
        "partial",
        "no_cid",
        "account_changed",
        "files",
        "handshake_failed",
        "init_failed",
        "repeat_400",
        "cid_changed",
        "rid_changed",
        "unattributed",
        "remaining_budget",
        "unobserved_continuation",
        "rcid_changed",
        "divergent_text",
        "divergent_thoughts",
        "handshake_exception",
        "init_exception",
        "unknown_handshake",
        "recovery_owner_changed",
        "invalid_cid",
        "terminal_short_text",
        "terminal_short_thoughts",
        "observed_continuation",
    ],
)
def test_expired_sid_recovers_only_the_observed_original_request(monkeypatch, tmp_path, phase):
    from gemini_web_core import client_manager
    from curl_cffi import requests
    from gemini_web_core.services.cleanup_scope import observe_cleanup_frames

    monkeypatch.setenv("GEMINI_PSID", "sid-owner")
    cookies = {"__Secure-1PSID": "sid-owner", "SAPISID": "synthetic-auth"}
    cid, rid = "c_0123456789abcdef", "r_0123456789abcdef"
    client = SimpleNamespace(
        _running=True, _live_client=object(), push_id="feeds/test", cookies=cookies, build_label="boq_test"
    )
    prompt = "synthetic original prompt"
    posts, polls, observed = [], [], []
    dispatched = asyncio.Event()
    offset = [0.0]
    monotonic, wall_time = ps.time.monotonic, ps.time.time
    monkeypatch.setattr(ps, "time", SimpleNamespace(monotonic=lambda: monotonic() + offset[0], time=wall_time))

    async def shell(*_args):
        return "synthetic-api-key", None

    async def upload(*_args, **_kwargs):
        return "/contrib_service/ttl_1d/synthetic_attachment"

    def batch(items):
        value = json.dumps(items)
        return f"{len(value)}\n{value}\n".encode()

    class Response:
        headers = {}

        def __init__(self, number):
            self.number = number
            self.status_code = (
                400 if number == 2 or phase == "no_cid" or (number == 3 and phase == "repeat_400") else 200
            )

        async def __aenter__(self):
            if self.number == 2 and phase == "account_changed":
                monkeypatch.setenv("GEMINI_PSID", "different-owner")
            if self.number == 2 and phase == "remaining_budget":
                offset[0] += 115
            return self

        async def __aexit__(self, *_args):
            pass

        async def aiter_content(self):
            await dispatched.wait()
            if self.number == 1:
                yield batch([[7, [base64.b64encode(b"original-identity").decode()]]])
            else:
                if phase == "partial":
                    yield batch([[1, [base64.b64encode(b"replayed-partial").decode()]]])
                yield batch([[2, [base64.b64encode(b"recovered-final").decode()]]])

    class Session:
        handshakes = 0

        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            pass

        async def post(self, *_args, **kwargs):
            posts.append(kwargs)
            form = urllib.parse.parse_qs(kwargs.get("data", ""))
            if form.get("count") == ["0"]:
                self.handshakes += 1
                if self.handshakes == 2 and phase == "handshake_exception":
                    raise requests.exceptions.Timeout("synthetic recovery handshake failure", code=28)
                if self.handshakes == 2 and phase == "handshake_failed":
                    return SimpleNamespace(status_code=503, headers={}, text="")
                if self.handshakes == 2 and phase == "unknown_handshake":
                    return SimpleNamespace(status_code=200, headers={}, text="unknown handshake shape")
                if self.handshakes == 2 and phase == "recovery_owner_changed":
                    monkeypatch.setenv("GEMINI_PSID", "different-owner")
                if self.handshakes == 2 and phase == "remaining_budget":
                    offset[0] += 2
                payload = batch([[0, ["c", f"sid-{self.handshakes}"]]]).decode()
                return SimpleNamespace(
                    status_code=200, headers={"x-http-session-id": f"gsession-{self.handshakes}"}, text=payload
                )
            if form.get("ofs") == ["1"] or form.get("count") == ["2"]:
                dispatched.set()
            if self.handshakes == 2 and phase == "init_exception" and form.get("ofs") == ["0"]:
                raise requests.exceptions.Timeout("synthetic recovery init failure", code=28)
            status = 500 if phase == "init_failed" and self.handshakes == 2 and form.get("ofs") == ["0"] else 200
            return SimpleNamespace(status_code=status, headers={}, text="")

        def stream(self, *_args, **kwargs):
            polls.append(kwargs)
            return Response(len(polls))

    def frame(raw):
        if raw in {b"original-identity", b"replayed-partial"}:
            if phase == "unobserved_continuation":
                return ps.ProcessSessionFrame()
            if raw == b"replayed-partial" and phase == "partial":
                return ps.ProcessSessionFrame(cid=cid, rid=rid, rcid="rc_original", text="Part")
            return ps.ProcessSessionFrame(
                cid="c_unverified_shape" if phase == "invalid_cid" else cid,
                rid=rid,
                rcid="rc_original",
                text="Partial answer"
                if phase == "terminal_short_text"
                else "Partial "
                if phase in {"partial", "divergent_text"}
                else "",
                thoughts="Reasoning extended"
                if phase == "terminal_short_thoughts"
                else "Reasoning "
                if phase == "divergent_thoughts"
                else "",
            )
        return ps.ProcessSessionFrame(
            cid=("c_fedcba9876543210" if phase == "cid_changed" else None if phase == "unattributed" else cid),
            rid="r_changed" if phase == "rid_changed" else rid,
            rcid="rc_changed" if phase == "rcid_changed" else "rc_original",
            text="Partial"
            if phase == "terminal_short_text"
            else "Partial answer"
            if phase == "partial"
            else "Recovered answer",
            thoughts="Reasoning"
            if phase == "terminal_short_thoughts"
            else "Different reasoning"
            if phase == "divergent_thoughts"
            else "",
            continuation_token="SAME_TURN_DONE",
        )

    monkeypatch.setattr(client_manager, "get_extra_cookies", lambda: cookies)
    monkeypatch.setattr(ps, "_ensure_shell_config", shell)
    from gemini_web_core.services import process_session_shell as ps_shell

    monkeypatch.setattr(ps_shell, "_sdk_upload_file", upload)
    monkeypatch.setattr(ps, "parse_process_session_frame", frame)
    monkeypatch.setattr(requests, "AsyncSession", Session)
    attachment = tmp_path / "message.txt"
    attachment.write_text("synthetic context")
    chunks = []
    successful = phase in {"complete", "partial", "remaining_budget", "observed_continuation"}

    async def run():
        with observe_cleanup_frames(lambda item: observed.append(item.cid)):
            stream = ps.stream_process_session(
                client=client,
                prompt=prompt,
                model="carbon",
                thinking_level="high",
                temporary=True,
                timeout=120 if phase == "remaining_budget" else 0,
                continuation=(cid, "PREVIOUS_TURN")
                if phase in {"unobserved_continuation", "observed_continuation"}
                else None,
                files=[str(attachment)] if phase == "files" else None,
            )
            if successful:
                async for item in stream:
                    chunks.append(item)
            else:
                with pytest.raises(
                    ps.ProcessSessionUncertainError, match="^processSession GET stream failed \\(HTTP 400\\)$"
                ):
                    async for item in stream:
                        chunks.append(item)

    asyncio.run(run())
    forms = [urllib.parse.parse_qs(item.get("data", "")) for item in posts]
    handshakes = [item for item, form in zip(posts, forms) if form.get("count") == ["0"]]
    recovery_allowed = phase not in {"no_cid", "account_changed", "files", "unobserved_continuation", "invalid_cid"}
    assert len(handshakes) == (2 if recovery_allowed else 1)
    assert sum(form.get("ofs") == ["1"] for form in forms) == (0 if phase == "files" else 1)
    if successful:
        assert chunks[-1].cid == cid and chunks[-1].rid == rid
        assert chunks[-1].continuation_token == "SAME_TURN_DONE"
        assert chunks[-1].text == ("Partial answer" if phase == "partial" else "Recovered answer")
        accumulator = http_api._FieldDeltaAccumulator()
        assert "".join(accumulator.consume(chunk) for chunk in chunks) == chunks[-1].text
        assert len(chunks) == (2 if phase == "partial" else 1)
    if phase in {"divergent_text", "divergent_thoughts"}:
        assert len(chunks) == 1
        assert chunks[0].text == ("Partial " if phase == "divergent_text" else "")
    if phase in {"terminal_short_text", "terminal_short_thoughts"}:
        assert len(chunks) == 1
        assert not chunks[0].is_final
        assert chunks[0].text == ("Partial answer" if phase == "terminal_short_text" else "")
        assert chunks[0].thoughts == ("Reasoning extended" if phase == "terminal_short_thoughts" else "")
    if recovery_allowed and phase not in {
        "handshake_failed",
        "handshake_exception",
        "unknown_handshake",
        "recovery_owner_changed",
    }:
        initial = next(form for form in forms if form.get("ofs") == ["0"])
        recovered = [form for form in forms if form.get("ofs") == ["0"]][1]

        def nested(data, *path):
            for number in path:
                data = next(value for field, wire, value in ps.iter_pb_fields(data) if field == number and wire == 2)
            return data

        init, resume = [base64.b64decode(form["req0___data__"][0]) for form in [initial, recovered]]
        original_inner, inner = [nested(raw, 1, 8, 5, 1) for raw in [init, resume]]
        fields = {number: value for number, _wire, value in ps.iter_pb_fields(inner)}
        assert recovered["count"] == ["2"] and recovered["ofs"] == ["0"]
        original_prompt = next(form["req0___data__"] for form in forms if form.get("ofs") == ["1"])
        assert recovered["req1___data__"] == original_prompt
        assert nested(inner, 1, 1).decode() == prompt
        assert nested(inner, 72, 1).decode() == cid
        assert [number for number, _wire, _value in ps.iter_pb_fields(fields[72])] == [1]
        assert next(value for number, _wire, value in ps.iter_pb_fields(nested(inner, 18, 1)) if number == 1) == 0
        assert fields[97] == 0 and fields[100] == 2 and fields[104] == 1
        original_fields = {number: value for number, _wire, value in ps.iter_pb_fields(original_inner)}
        assert fields[46] == 1 and fields[80] == original_fields[80] and fields[81] == original_fields[81]
        assert nested(inner, 60) == nested(original_inner, 60) == nested(resume, 1, 1, 4)
        assert nested(inner, 5) != nested(original_inner, 5)
        if phase == "observed_continuation":
            assert nested(original_inner, 72, 8) == b"PREVIOUS_TURN"
            assert (
                next(value for number, _wire, value in ps.iter_pb_fields(nested(original_inner, 18, 1)) if number == 1)
                == 1
            )
        assert (
            handshakes[0]["params"]["$httpHeaders"].split("\r\n")[1:]
            == handshakes[1]["params"]["$httpHeaders"].split("\r\n")[1:]
        )
        if len(polls) >= 3:
            assert polls[2]["params"]["SID"] == "sid-2" and polls[2]["params"]["AID"] == "0"
    cleanup = [
        item
        for item in posts
        if item.get("params", {}).get("TYPE") == "terminate"
        or urllib.parse.parse_qs(item.get("data", "")).get("ofs") == ["2"]
    ]
    assert all(item["params"]["SID"] == "sid-2" for item in cleanup)
    assert len(cleanup) == (2 if successful else 0)
    if phase == "cid_changed":
        assert observed == [cid, "c_fedcba9876543210"]
    if phase == "remaining_budget":
        assert 0 < handshakes[1]["timeout"] < 6
        recovery_post = next(
            item for item in posts if urllib.parse.parse_qs(item.get("data", "")).get("count") == ["2"]
        )
        assert 0 < recovery_post["timeout"] < 4
