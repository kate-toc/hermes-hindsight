"""Offline contracts for the opt-in Hindsight review fork."""

import json
import threading
from types import SimpleNamespace

import pytest

import hindsight_hermes as plugin
from conftest import FakeClient


class Context:
    plugin_id = "hindsight"

    def __init__(self):
        self.forks = []
        self.hooks = {}
        self.tools = {}
        self.handle = None

    def has_capability(self, name):
        return name == "llm.session_fork"

    def register_memory_provider(self, provider):
        self.provider = provider

    def register_hook(self, name, callback):
        self.hooks[name] = callback

    def register_tool(self, name, toolset, schema, handler, **kwargs):
        self.tools[name] = handler

    def fork_session(self, token, prompt, **options):
        self.forks.append((token, prompt, options))
        return self.handle

    def turn(self, block="", *, due=True, session="session-1", enabled=True, token="lease", message="hello"):
        row = {"role": "user", "content": message}
        if block:
            row["api_content"] = f"{message}\n\n<memory-context>\n{block}\n</memory-context>"
        self.hooks["post_llm_call"](
            session_id=session, user_message=message, conversation_history=[row], side_question_token=token,
            review_signals=dict(memory_review_due=due, skill_review_due=True, background_review_enabled=enabled),
        )


@pytest.fixture
def ctx(hermes_env, monkeypatch):
    from plugins import memory

    monkeypatch.setattr(memory, "import_provider_module", lambda name: plugin, raising=False)
    ctx = Context()
    plugin.register(ctx)
    return ctx


class Recall(FakeClient):
    def __init__(self):
        super().__init__()
        self.rows = [SimpleNamespace(id="abc", text="The test server is blue.", type="world")]

    async def arecall(self, **kwargs):
        return SimpleNamespace(results=self.rows)


def make(provider, **config):
    return provider({"mode": "local_external", "review_mode": "shadow", "recall_sync": True,
                     "bank_id": "demo", **config}, client=Recall())


def test_memory_signal_only_across_turns(provider, ctx):
    p, client = make(provider)
    block = p.prefetch("server")
    assert "abc" not in block
    ctx.turn(block, due=False)
    ctx.turn(p.prefetch("again"), due=False)
    ctx.turn(session="other")
    ctx.turn(enabled=False)
    ctx.turn(token=None)
    assert ctx.forks == []
    ctx.turn()
    assert len(ctx.forks) == 1
    token, prompt, options = ctx.forks[0]
    assert token == "lease" and options["tools"] == ["hindsight_curate"]
    assert prompt.count("The test server is blue.") == 1
    assert "abc" not in prompt.split("Claims: ")[1]
    p.shutdown()


class Handle:
    def __init__(self):
        self.ready = threading.Event()
        self.outcome = "ok"

    def wait(self, timeout):
        return self.ready.wait(timeout)


def begin(ctx, p):
    ctx.handle = Handle()
    ctx.turn(p.prefetch("color"), message="The test server is green.")
    ticket = ctx.forks[0][1].split("Review ticket: ")[1].split()[0]
    return dict(ticket=ticket, ref="1", action="invalidate", evidence="The test server is green.")


def stage(ctx, args, origin="plugin_fork:hindsight", session="session-1"):
    return json.loads(ctx.tools["hindsight_curate"](args, turn_origin=origin, session_id=session))["accepted"]


def finish(ctx, p):
    ctx.handle.ready.set()
    assert p._review.idle.wait(2)


def test_fork_scoped_evidence_and_shadow(provider, ctx, caplog):
    p, _ = make(provider)
    args = begin(ctx, p)
    assert not stage(ctx, args, origin=None)
    assert not stage(ctx, args, session="other")
    for overrides in (dict(ref="abc"), dict(ticket="other"), dict(evidence="Invented answer"),
                      dict(action="delete"), dict(action="correct", replacement="unrelated"), dict(bank="other")):
        assert not stage(ctx, {**args, **overrides})
    with caplog.at_level("INFO"):
        assert stage(ctx, args)
        assert not stage(ctx, args)
        finish(ctx, p)
    assert "shadow" in caplog.text and "invalidate" in caplog.text
    assert "test server" not in caplog.text
    assert not stage(ctx, args)
    ctx.turn()
    assert len(ctx.forks) == 1
    p.shutdown()


@pytest.fixture
def rest(monkeypatch):
    import http.client

    calls = []
    row = dict(id="abc", type="world", text="The test server is blue.", state="valid")

    class Connection:
        def __init__(self, host, port, timeout):
            assert (host, port) == ("test.invalid", 8888)

        def request(self, method, path, body=None, headers=None):
            assert headers["Authorization"] == "Bearer test-key"
            assert path == "/v1/default/banks/demo/memories/abc"
            payload = json.loads(body) if body else {}
            calls.append((method, payload))
            if method == "PATCH" and row.get("ambiguous"):
                raise TimeoutError("private details")
            row.update(payload)

        def getresponse(self):
            return SimpleNamespace(status=200, read=lambda limit: json.dumps(row).encode())

        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPConnection", Connection)
    return calls, row


@pytest.mark.parametrize("action", ["invalidate", "correct"])
def test_apply_reads_before_and_after(provider, ctx, rest, action, caplog):
    calls, row = rest
    p, _ = make(provider, review_mode="apply", api_url="http://test.invalid:8888")
    args = begin(ctx, p)
    if action == "correct":
        args.update(action=action, replacement=args["evidence"])
    assert stage(ctx, args)
    assert not calls
    with caplog.at_level("INFO"):
        finish(ctx, p)
    assert [op for op, _ in calls] == ["GET", "PATCH", "GET"]
    if action == "correct":
        assert calls[1][1] == {"text": args["evidence"]}
    else:
        assert calls[1][1]["state"] == "invalidated" and "text" not in calls[1][1]
    assert "verified" in caplog.text
    p.shutdown()


@pytest.mark.parametrize("change", [{"id": "xyz"}, {"type": "observation"}, {"state": "invalidated"},
                                    {"text": "different"}, {"ambiguous": True}])
def test_no_stale_edits_or_retries(provider, ctx, rest, change, caplog):
    calls, row = rest
    p, _ = make(provider, review_mode="apply", api_url="http://test.invalid:8888")
    assert stage(ctx, begin(ctx, p))
    row.update(change)
    finish(ctx, p)
    assert [op for op, _ in calls] == (["GET", "PATCH"] if "ambiguous" in change else ["GET"])
    assert "private details" not in caplog.text
    p.shutdown()


def test_review_mode_is_opt_in_on_both_config_surfaces(provider, ctx):
    from hindsight_hermes.config_schema import CONFIG_SCHEMA

    p, _ = make(provider, review_mode="off")
    ctx.turn(p.prefetch("server"))
    assert not ctx.forks and p._review is None
    for fields in (CONFIG_SCHEMA["fields"], p.get_config_schema()):
        setting = next(f for f in fields if f["key"] == "review_mode")
        assert setting["default"] == "off"
    p.shutdown()


def test_async_only_after_real_injection(provider, ctx):
    p, _ = make(provider, recall_sync=False)
    p.queue_prefetch("server")
    p._join_prefetch(2)
    ctx.turn()
    assert not ctx.forks
    block = p.prefetch("server")
    ctx.turn(message=f"<memory-context>\n{block}\n</memory-context>")
    assert not ctx.forks
    p.queue_prefetch("again")
    p._join_prefetch(2)
    ctx.turn(p.prefetch("again"))
    assert len(ctx.forks) == 1
    p.shutdown()


def test_failed_recall_blocks_pending_until_reconnected(provider, ctx):
    p, _ = make(provider)
    ctx.turn(p.prefetch("server"), due=False)
    ctx.turn(p._finish_prefetch(plugin._RECALL_FAILED_NOTE, 0))
    ctx.turn()
    assert not ctx.forks
    ctx.turn(p.prefetch("again"))
    assert len(ctx.forks) == 1
    p.shutdown()


def test_no_review_for_observations_or_unknown_ids(provider, ctx):
    p, client = make(provider)
    client.rows = [SimpleNamespace(id="obs", type="observation", text="A summary."),
                   SimpleNamespace(id=None, type="world", text="Unknown fact.")]
    ctx.turn(p.prefetch("server"))
    assert not ctx.forks
    p.shutdown()


@pytest.mark.parametrize("cancel", [True, False])
def test_cancel_or_switch_discards_staged_changes(provider, ctx, rest, cancel):
    p, _ = make(provider, review_mode="apply", api_url="http://test.invalid:8888")
    assert stage(ctx, begin(ctx, p))
    old = p._review
    if cancel:
        ctx.handle.outcome = "cancelled"
    else:
        p.on_session_switch("next-session")
    ctx.handle.ready.set()
    assert old.idle.wait(2)
    assert not rest[0]
    p.shutdown()


def test_missing_capability_does_not_register_review(hermes_env):
    ctx = Context()
    ctx.has_capability = lambda name: False
    plugin.register(ctx)
    assert not ctx.hooks and not ctx.tools
    assert ctx.provider.name == "hindsight"


def test_another_bank_is_never_a_candidate(provider, ctx, monkeypatch):
    p, client = make(provider, recall_additional_banks=["read-only"])

    async def recall(bank_id, **kwargs):
        return SimpleNamespace(results=[] if bank_id == "demo" else client.rows)

    monkeypatch.setattr(client, "arecall", recall)
    block = p.prefetch("server")
    assert "test server" in block
    ctx.turn(block)
    assert not ctx.forks
    p.shutdown()


def test_apply_suppressed_if_access_changes(provider, ctx, rest):
    p, _ = make(provider, review_mode="apply", api_url="http://test.invalid:8888")
    assert stage(ctx, begin(ctx, p))
    ctx.has_capability = lambda name: False
    finish(ctx, p)
    assert not rest[0]
    p.shutdown()


def test_review_cap_and_overlap(provider, ctx):
    p, client = make(provider)
    client.rows = [SimpleNamespace(id=str(i), text=f"Claim {i}", type="experience") for i in range(6)]
    args = begin(ctx, p)
    ctx.turn()
    assert len(ctx.forks) == 1
    for i in range(1, 5):
        assert stage(ctx, {**args, "ref": str(i)}) == (i <= 3)
    finish(ctx, p)
    p.shutdown()
