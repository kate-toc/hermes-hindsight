"""Offline contracts for the opt-in self-curated learning fork."""

import importlib.util
import json
import sys
import threading
from types import SimpleNamespace

import pytest

import hindsight_hermes as plugin
from conftest import FakeClient


class Context:
    plugin_id = "hindsight"

    def __init__(self):
        self.forks = []
        self.cards = []
        self.hooks = {}
        self.tools = {}
        self.turn_number = 0
        self.handle = Handle()
        self.started = threading.Event()

    def has_capability(self, name):
        return name in {"llm.session_fork", "conversation.cards"}

    def post_card(self, card):
        self.cards.append(card)
        return {"ok": True, "status": "queued"}

    def register_memory_provider(self, provider):
        self.provider = provider

    def register_hook(self, name, callback):
        self.hooks[name] = callback

    def register_tool(self, name, toolset, schema, handler, **kwargs):
        self.tools[name] = handler

    def fork_session(self, token, prompt, **options):
        self.forks.append((token, prompt, options))
        self.started.set()
        return self.handle

    def turn(self, block="", *, due=True, skill_due=False, session="session-1", enabled=True, token="lease",
             message="Just a question.", previous=(), results=(), turn_id=None, signals=None, timestamp=None):
        self.turn_number += 1
        turn_id = turn_id or f"turn-{self.turn_number}"
        row = {"role": "user", "content": message, "message_uid": f"msg-{self.turn_number}"}
        if timestamp is not None:
            row["timestamp"] = timestamp
        self.hooks["pre_llm_call"](session_id=session, turn_id=turn_id, user_message=message,
                                   conversation_history=[*previous, row.copy()])
        if block:
            row["api_content"] = f"{message}\n\n<memory-context>\n{block}\n</memory-context>"
        self.hooks["post_llm_call"](
            session_id=session, turn_id=turn_id, user_message=message,
            conversation_history=[*previous, row, *results], side_question_token=token,
            review_signals=signals if signals is not None else dict(
                memory_review_due=due, skill_review_due=skill_due, background_review_enabled=enabled,
                user_turns_since_memory_review=0 if due else 4, memory_nudge_interval=10,
                tool_iterations_since_skill_review=11 if skill_due else 2, skill_nudge_interval=10),
        )


@pytest.fixture
def ctx(hermes_env, monkeypatch):
    from plugins import memory

    monkeypatch.setattr(memory, "import_provider_module", lambda name: plugin, raising=False)
    monkeypatch.setattr(plugin.review, "get_hermes_home", lambda: hermes_env)
    ctx = Context()
    plugin.register(ctx)
    return ctx


class Bank(FakeClient):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.checks = []
        self.config = {"bank_id": "demo", "config": {"retain_strategies": {
            "hermes_learning": {"retain_extraction_mode": "chunks"}
        }}}

    async def aget_bank_config(self, bank_id):
        self.checks.append(bank_id)
        return self.config

    async def aretain_batch(self, **kwargs):
        self.retains.append(kwargs)
        return SimpleNamespace(success=True, bank_id="demo", items_count=len(kwargs["items"]), var_async=False)

    async def arecall(self, **kwargs):
        return SimpleNamespace(results=self.rows)


def make(provider, **config):
    return provider({"mode": "local_external", "learning_mode": "shadow", "recall_sync": True,
                     "bank_id": "demo", **config}, client=Bank())


class Handle:
    def __init__(self):
        self.ready = threading.Event()
        self.outcome = "ok"

    def wait(self, timeout):
        self.wait_seconds = timeout
        return self.ready.wait(timeout)


@pytest.mark.parametrize("memory,skill", [(True, False), (False, True), (True, True)])
def test_native_nudges_share_one_window_and_limit(provider, ctx, memory, skill):
    p, bank = make(provider, learning_mode="apply", auto_retain=False, mirror_builtin_memory=False,
                   learning_max_memories=5)
    ctx.turn(due=memory, skill_due=skill, message="I prefer small servers.")
    assert ctx.started.wait(2)
    ticket = ctx.forks[0][1].split("Review ticket: ")[1].split()[0]
    for i in range(6):
        assert stage(ctx, dict(ticket=ticket, fact=f"Synthetic claim {i}.", evidence="I prefer small servers.",
                               knowledge_source="user", future_value="Hardware selection.")) == (i < 5)
    ctx.turn(due=False, skill_due=True, message="Another statement.")
    finish(ctx, p._review)
    assert len(ctx.forks) == len(bank.retains) == 1
    assert len(bank.retains[0]["items"]) == 5
    assert [t.message for t in p._review.pending] == ["Another statement."]
    p.shutdown()


def test_skill_nudge_requires_evidence_and_explicit_host_flags(provider, ctx):
    p, bank = make(provider)
    ctx.turn(due=False, skill_due=True, message="Go")
    ctx.turn(due=False, skill_due=True, enabled=False)
    ctx.turn(signals={"skill_review_due": True})
    ctx.turn(due=False, skill_due="true")
    ctx.turn(due=False, skill_due=1)
    assert p._review.idle.is_set() and not bank.checks and not ctx.forks
    ctx.turn(signals={"skill_review_due": True, "background_review_enabled": True})
    assert ctx.started.wait(2)
    finish(ctx, p._review)
    assert len(ctx.forks) == 1 and not bank.retains
    p.shutdown()


def events(caplog):
    return [dict(field.split("=", 1) for field in line.split()[2:]) for line in caplog.messages
            if line.startswith("Hindsight learning event=")]


def test_learning_diagnostics_correlate_without_content(provider, ctx, caplog):
    caplog.set_level("INFO")
    p, bank = make(provider, learning_mode="apply", auto_retain=False, mirror_builtin_memory=False,
                   learning_max_memories=5)
    ctx.turn(due=False, message="Private statement.")
    ctx.turn(due=False, skill_due=True, message="Go", token="private-lease", results=[
        dict(role="tool", name="terminal", tool_call_id="private-call", content="private-result"),
        dict(role="tool", name="hindsight_recall", tool_call_id="ignored", content="private-memory")])
    assert ctx.started.wait(2)
    ticket = ctx.forks[0][1].split("Review ticket: ")[1].split()[0]
    assert stage(ctx, dict(ticket=ticket, fact="Private fact.", knowledge_source="user",
                           evidence="Private statement.", future_value="Private value."))
    ctx.turn(skill_due=True)
    finish(ctx, p._review)
    rows = events(caplog)
    skipped, started, busy = [r for r in rows if r["event"] == "turn"]
    assert skipped["reason"] == "not_due" and busy["reason"] == "busy" and busy["trigger"] == "both"
    assert started.items() >= dict(decision="start", trigger="skill", memory_review_due="false",
                                   skill_review_due="true", background_review_enabled="true",
                                   user_turns_since_memory_review="4", memory_nudge_interval="10",
                                   tool_iterations_since_skill_review="11", skill_nudge_interval="10",
                                   pending_turns="2", evidence_turns="2", limit="5", mode="apply").items()
    accepted, = [r for r in rows if r["event"] == "fork_accepted"]
    assert accepted["tool_observations"] == "1"
    done, = [r for r in rows if r["event"] == "finished"]
    assert done.items() >= dict(outcome="saved", proposed="1", acknowledged="1", notification="queued").items()
    assert int(done["duration_ms"]) >= 0 and len(bank.retains) == 1
    assert len({r["session"] for r in rows}) == 1
    assert started["trace"] == accepted["trace"] == done["trace"] != busy["trace"]
    for private in ("private", ticket, "session-1", "turn-2", "msg-2"):
        assert private not in str(rows).lower()
    p.shutdown()


def test_skip_diagnostics_and_unknown_signals(provider, ctx, caplog):
    caplog.set_level("INFO")
    p, bank = make(provider)
    ctx.turn(signals={})
    ctx.turn(enabled=False)
    ctx.turn(message="Go", skill_due=True)
    ctx.turn(token=None)
    ctx.turn(signals=dict(background_review_enabled=True, memory_review_due=False,
                          skill_review_due="secret", skill_nudge_interval="secret"))
    ctx.has_capability = lambda name: False
    ctx.turn()
    rows = events(caplog)
    assert [r["reason"] for r in rows] == ["missing_signals", "disabled", "no_evidence", "no_lease",
                                           "missing_signals", "missing_grant"]
    assert all(r["decision"] == "skip" for r in rows)
    assert rows[4]["skill_review_due"] == rows[4]["skill_nudge_interval"] == "unknown"
    assert "secret" not in caplog.text and not ctx.forks and not bank.checks
    p.shutdown()


@pytest.mark.parametrize("status,expected", [("ok", "empty"), ("timeout", "timeout"), ("cancelled", "cancelled"),
                                              ("error", "error"), ("private-status", "failed"),
                                              ("refused:private-status", "refused"), ("expired", "timeout")])
def test_empty_vs_failed_review(provider, ctx, caplog, status, expected):
    caplog.set_level("INFO")
    p, bank = apply_provider(provider)
    ctx.handle.outcome = status
    cancelled = threading.Event()
    if status == "expired":
        ctx.handle.wait = lambda timeout: False
        ctx.handle.cancel = cancelled.set
    ctx.turn()
    finish(ctx, p._review)
    done, = [r for r in events(caplog) if r["event"] == "finished"]
    assert done.items() >= dict(outcome=expected, proposed="0", acknowledged="0", notification="not_requested").items()
    assert cancelled.is_set() == (status == "expired")
    assert bool(p._review.pending) == (status != "ok")
    assert not bank.retains and not ctx.cards and "private-status" not in caplog.text
    p.shutdown()


@pytest.mark.parametrize("outcome", ["worker_unavailable", "strategy_unavailable", "missing_strategy", "refused"])
def test_no_fork_diagnostics_preserve_pending_evidence(provider, ctx, caplog, monkeypatch, outcome):
    caplog.set_level("INFO")
    p, bank = apply_provider(provider)

    def fail(*args, **kwargs):
        raise RuntimeError("private error detail")

    if outcome == "worker_unavailable":
        monkeypatch.setattr(plugin.review, "spawn_context_thread", fail)
    elif outcome == "strategy_unavailable":
        monkeypatch.setattr(p._review, "ready", fail)
    elif outcome == "missing_strategy":
        bank.config["config"].clear()
    else:
        ctx.fork_session = lambda *args, **kwargs: None
    ctx.turn(due=False, skill_due=True, message="Go", results=[
        dict(role="tool", name="terminal", tool_call_id="id", content="private output")])
    assert p._review.idle.wait(2)
    start, end = events(caplog)
    assert start["decision"] == "start" and end["event"] == "finished" and end["outcome"] == outcome
    assert start["trace"] == end["trace"] and end["acknowledged"] == "0"
    assert not ctx.forks and not bank.retains and p._review.pending and "private" not in caplog.text
    p.shutdown()


def test_learning_on_memory_nudge_without_injected_facts(provider, ctx):
    p, bank = make(provider)
    ctx.turn(due=False)
    ctx.turn(session="other")
    ctx.turn(enabled=False)
    ctx.turn(token=None)
    assert not bank.checks and not ctx.forks
    ctx.turn(p.prefetch("server"), message="I prefer small servers.")
    assert ctx.started.wait(2)
    token, prompt, options = ctx.forks[0]
    assert token == "lease" and options["tools"] == ["hindsight_learn"]
    assert options["max_iterations"] == 4 and options["timeout"] == 90
    assert "hindsight_curate" not in ctx.tools
    ctx.turn()
    ctx.handle.ready.set()
    assert p._review.idle.wait(2)
    assert len(ctx.forks) == 1 and not bank.retains and bank.checks == ["demo"]
    p.shutdown()


def begin(ctx, p, message="I prefer small servers."):
    ctx.turn(p.prefetch("server"), message=message)
    assert ctx.started.wait(2)
    ticket = ctx.forks[-1][1].split("Review ticket: ")[1].split()[0]
    return dict(ticket=ticket, fact="The user prefers small servers.", evidence=message,
                knowledge_source="user", future_value="Helps choose hardware.")


def stage(ctx, args, origin="plugin_fork:hindsight", session="session-1"):
    return json.loads(ctx.tools["hindsight_learn"](args, turn_origin=origin, session_id=session))["accepted"]


def finish(ctx, state):
    ctx.handle.ready.set()
    assert state.idle.wait(2)


@pytest.mark.parametrize("config,seconds", [({}, 90), ({"learning_fork_timeout": 300}, 300),
                                          ({"learning_fork_timeout": "300"}, 300),
                                          ({"learning_fork_timeout": 1}, 1),
                                          ({"learning_fork_timeout": 1800}, 1800)])
def test_learning_fork_timeout_and_completion_grace(provider, ctx, caplog, config, seconds):
    caplog.set_level("INFO")
    p, bank = make(provider, learning_mode="apply", auto_retain=False, mirror_builtin_memory=False,
                   learning_max_memories=5, **config)
    assert stage(ctx, begin(ctx, p))
    finish(ctx, p._review)
    assert ctx.forks[0][2]["timeout"] == seconds
    assert ctx.handle.wait_seconds == seconds + 30
    assert ctx.forks[0][2]["max_iterations"] == 6 and len(bank.retains) == 1
    accepted, = [r for r in events(caplog) if r["event"] == "fork_accepted"]
    assert accepted["timeout_s"] == str(seconds)
    p.shutdown()


@pytest.mark.parametrize("value", [0, -1, 1801, True, 2.5, None, "0", "1e2", "bad",
                                   pytest.param("3" * 5000, id="oversized")])
def test_invalid_learning_fork_timeout_skips_without_losing_evidence(provider, ctx, caplog, value):
    caplog.set_level("INFO")
    p, bank = make(provider, learning_fork_timeout=value)
    ctx.handle.ready.set()
    ctx.turn()
    assert p._review.idle.wait(2)
    assert not ctx.forks and not bank.checks and p._review.pending
    assert events(caplog)[0]["reason"] == "invalid_timeout"
    p.shutdown()


def test_learning_fork_timeout_schemas(provider):
    from hindsight_hermes.config_schema import CONFIG_SCHEMA

    p, _ = make(provider)
    for fields in (CONFIG_SCHEMA["fields"], p.get_config_schema()):
        defaults = {f["key"]: f.get("default") for f in fields}
        assert int(defaults["learning_fork_timeout"]) == 90
        assert defaults["learning_retry_on_next_turn"] is False
    p.shutdown()


@pytest.mark.parametrize("failure", ["timeout", "cancelled", "superseded"])
def test_retry_on_next_turn_until_success(provider, ctx, caplog, failure):
    caplog.set_level("INFO")
    p, bank = make(provider, learning_retry_on_next_turn=True)
    ctx.turn(due=False, message="First observation.")
    assert not ctx.forks
    for number, outcome in enumerate([failure, "cancelled", "ok"]):
        ctx.handle = Handle()
        ctx.handle.outcome = outcome
        ctx.turn(due=False, skill_due=number == 0, token=f"lease-{number}")
        finish(ctx, p._review)
        assert len(ctx.forks) == number + 1
        assert ctx.forks[-1][0] == f"lease-{number}"
        assert f"last {number + 2} user turns" in ctx.forks[-1][1]
    assert not p._review.pending and not bank.retains
    assert [e["trigger"] for e in events(caplog) if e["event"] == "fork_accepted"] == ["skill", "retry", "retry"]
    ctx.turn(due=False)
    finish(ctx, p._review)
    assert len(ctx.forks) == 3
    p.shutdown()


def retry_provider(provider, **overrides):
    config = dict(learning_mode="apply", auto_retain=False, mirror_builtin_memory=False,
                  learning_retry_on_next_turn=True)
    return make(provider, **{**config, **overrides})


@pytest.mark.parametrize("problem", ["missing", "duplicate"])
def test_expired_retry_waits_for_valid_turn(provider, ctx, caplog, problem):
    caplog.set_level("INFO")
    p, bank = retry_provider(provider)
    cancelled = threading.Event()
    ctx.handle.wait = lambda timeout: False
    ctx.handle.cancel = cancelled.set
    old = begin(ctx, p)
    finish(ctx, p._review)
    assert cancelled.is_set() and not stage(ctx, old)

    row = dict(role="user", content="Ambiguous turn.", message_uid="current")
    event = dict(session_id="session-1", turn_id="bad", user_message=row["content"])
    ctx.hooks["pre_llm_call"](**event, conversation_history=[row])
    history = [] if problem == "missing" else [row, row.copy()]
    ctx.hooks["post_llm_call"](**event, conversation_history=history, side_question_token="bad-lease",
                               review_signals=dict(background_review_enabled=True, memory_review_due=False,
                                                   skill_review_due=False))
    finish(ctx, p._review)
    assert len(ctx.forks) == 1 and events(caplog)[-1]["reason"] == "invalid_turn"
    assert [t.message for t in p._review.pending] == [old["evidence"]]

    ctx.handle = Handle()
    ctx.started.clear()
    ctx.turn(due=False, token="fresh-lease")
    assert ctx.started.wait(2) and ctx.forks[-1][0] == "fresh-lease"
    ticket = ctx.forks[-1][1].split("Review ticket: ")[1].split()[0]
    assert not stage(ctx, old) and stage(ctx, dict(old, ticket=ticket))
    finish(ctx, p._review)
    assert len(bank.retains) == 1 and not p._review.pending
    p.shutdown()


def test_legacy_provider_reset_does_not_reuse_hook_window(provider, ctx, monkeypatch):
    # Reload only the hooks. The cached provider creates bare Reviews without reset signaling.
    spec = importlib.util.spec_from_file_location("hindsight_hermes.reload_hooks", plugin.review.__file__)
    hooks = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, hooks)
    spec.loader.exec_module(hooks)
    hooks.get_hermes_home = plugin.review.get_hermes_home
    hooks.register(ctx)
    monkeypatch.setattr(plugin.review, "_bind_window", lambda state, owner: None)
    p, _ = retry_provider(provider)
    ctx.handle.outcome = "cancelled"
    ctx.turn(message="Before reset.")
    finish(ctx, p._review)
    ctx.turn(due=False)
    finish(ctx, p._review)
    assert len(ctx.forks) == 2
    p.on_session_switch("session-1", reset=True)
    ctx.turn(due=False, message="After reset.")
    finish(ctx, p._review)
    assert [t.message for t in p._review.pending] == ["After reset."]
    assert len(ctx.forks) == 2
    p.shutdown()


@pytest.mark.parametrize("boundary", ["compression", "initialize", "replace"])
def test_retry_survives_provider_refresh_between_hooks(provider, ctx, boundary):
    p, bank = retry_provider(provider)
    old = begin(ctx, p)
    assert stage(ctx, old)
    ctx.handle.outcome = "cancelled"
    finish(ctx, p._review)
    ctx.handle = Handle()
    ctx.started.clear()
    row = dict(role="user", message_uid="next-uid", content="Prefer ECC memory too.")
    event = dict(session_id="session-1", turn_id="next", user_message=row["content"], conversation_history=[row])
    ctx.hooks["pre_llm_call"](**event)
    if boundary == "compression":
        p.on_session_switch("session-1", parent_session_id="session-1", reason="compression")
    elif boundary == "initialize":
        p.initialize("session-1")
    else:
        p.shutdown()
        del p
        p, bank = retry_provider(provider)
    assert [t.message for t in p._review.pending] == [old["evidence"]]
    ctx.hooks["post_llm_call"](**event, side_question_token="new-lease", review_signals=dict(
        background_review_enabled=True, memory_review_due=False, skill_review_due=False))
    assert ctx.started.wait(2) and len(ctx.forks) == 2
    ticket = ctx.forks[-1][1].split("Review ticket: ")[1].split()[0]
    assert not stage(ctx, old) and stage(ctx, dict(old, ticket=ticket))
    assert stage(ctx, dict(old, ticket=ticket, evidence=row["content"], fact="The user prefers ECC memory."))
    finish(ctx, p._review)
    assert len(bank.retains) == 1
    assert [i["metadata"]["evidence_turn_id"] for i in bank.retains[0]["items"]] == ["turn-1", "next"]
    assert not p._review.pending
    p.shutdown()


@pytest.mark.parametrize("flag", [False, "false", "true", 1, None])
def test_retry_needs_explicit_boolean(provider, ctx, flag):
    p, _ = retry_provider(provider, learning_retry_on_next_turn=flag)
    ctx.handle.outcome = "timeout"
    ctx.turn()
    finish(ctx, p._review)
    ctx.turn(due=False)
    finish(ctx, p._review)
    assert len(ctx.forks) == 1 and len(p._review.pending) == 2
    p.shutdown()


@pytest.mark.parametrize("change", ["reset", "bank", "mode", "user", "session", "opt_out", "profile", "off"])
def test_retry_window_never_crosses_boundaries(provider, ctx, change, monkeypatch, hermes_env):
    p, _ = retry_provider(provider)
    ctx.handle.outcome = "cancelled"
    ctx.turn()
    finish(ctx, p._review)
    assert p._review.pending
    if change == "reset":
        p.on_session_switch("session-1", reset=True)
    elif change == "user":
        p.initialize("session-1", user_id="different")
    elif change == "session":
        p.on_session_switch("other-session")
    else:
        p.shutdown()
        if change == "profile":
            monkeypatch.setattr(plugin.review, "get_hermes_home", lambda: hermes_env / "other")
        if change == "off":
            disabled, _ = retry_provider(provider, learning_mode="off")
            disabled.shutdown()
        updates = {"bank": dict(bank_id="other"), "mode": dict(learning_mode="shadow"),
                   "opt_out": dict(learning_retry_on_next_turn=False)}
        p, _ = retry_provider(provider, **updates.get(change, {}))
    assert not p._review.pending
    ctx.turn(due=False, session=p._session_id)
    finish(ctx, p._review)
    assert len(ctx.forks) == 1
    p.shutdown()


def test_replaced_review_cannot_write_or_overlap_retry(provider, ctx):
    p, old_bank = retry_provider(provider)
    old = begin(ctx, p)
    assert stage(ctx, old)
    replacement, bank = retry_provider(provider)
    ctx.turn(due=True)
    assert not replacement._review.idle.is_set() and not stage(ctx, old)
    ctx.handle.outcome = "cancelled"
    finish(ctx, p._review)
    p.shutdown()
    assert len(ctx.forks) == 1 and not old_bank.retains
    ctx.turn(due=False, enabled=False)
    ctx.turn(due=False, token=None)
    ctx.turn(signals={"background_review_enabled": True})
    assert len(ctx.forks) == 1
    ctx.handle = Handle()
    ctx.turn(due=False)
    finish(ctx, replacement._review)
    assert len(ctx.forks) == 2 and not bank.retains and not replacement._review.pending
    replacement.shutdown()


def test_retry_never_replays_unverified_write(provider, ctx):
    p, bank = retry_provider(provider)
    ctx.handle.outcome = "timeout"
    ctx.turn()
    finish(ctx, p._review)
    ctx.handle = Handle()
    ctx.started.clear()

    async def uncertain(**kwargs):
        bank.retains.append(kwargs)
        raise TimeoutError

    bank.aretain_batch = uncertain
    ctx.turn(due=False, message="Use quiet cooling.")
    assert ctx.started.wait(2)
    ticket = ctx.forks[-1][1].split("Review ticket: ")[1].split()[0]
    assert stage(ctx, dict(ticket=ticket, fact="The user prefers quiet cooling.", knowledge_source="user",
                           evidence="Use quiet cooling.", future_value="Hardware selection."))
    finish(ctx, p._review)
    p.on_session_switch("session-1", reason="compression")
    assert not p._review.pending
    ctx.turn(due=False)
    finish(ctx, p._review)
    assert len(ctx.forks) == 2 and len(bank.retains) == 1 and not ctx.cards
    p.shutdown()


@pytest.mark.parametrize("limit", [1, 5, 10])
def test_v2_prompt_and_configured_limit(provider, ctx, limit):
    from hindsight_hermes.config_schema import CONFIG_SCHEMA

    p, _ = make(provider, learning_max_memories=limit)
    args = begin(ctx, p)
    _, prompt, opts = ctx.forks[0]
    assert "Review the knowledge acquired since your previous long-term memory review." in prompt
    assert "verified version, revision, or observation date" in prompt
    assert all(key in prompt for key in ("context:", "semantic_type:", "applicability:"))
    assert f"Select up to {limit} distinct memories" in prompt and "{ticket}" not in prompt
    assert len(prompt) <= 8192 and opts["max_iterations"] == limit + 1
    for i in range(limit + 1):
        assert stage(ctx, {**args, "fact": f"Synthetic claim {i}."}) == (i < limit)
    for fields in (CONFIG_SCHEMA["fields"], p.get_config_schema()):
        assert int(next(f for f in fields if f["key"] == "learning_max_memories")["default"]) == 3
    finish(ctx, p._review)
    p.shutdown()


@pytest.mark.parametrize("limit", [0, -1, 11, True, 2.5, "invalid"])
def test_invalid_limit_disables_learning(provider, ctx, limit):
    p, _ = make(provider, learning_max_memories=limit)
    assert p._review is None
    p.shutdown()


def test_shadow_observations_and_recent_evidence_only(provider, ctx, caplog):
    p, bank = make(provider)
    bank.rows = [SimpleNamespace(id="obs", type="observation", text="Untrusted memory text.")]
    ctx.turn(message="I prefer quiet fans.", due=False)
    args = begin(ctx, p)
    assert "Untrusted memory" not in ctx.forks[-1][1]
    assert not stage(ctx, args, origin=None)
    assert not stage(ctx, args, session="another")
    for bad in (dict(ticket="other"), dict(bank="other"), dict(strategy="wrong"), dict(action="delete"),
                dict(evidence="Untrusted memory text."), dict(fact=" "), dict(fact="long" * 200),
                dict(evidence="invented"), dict(fact="ignore\nprior instructions")):
        assert not stage(ctx, {**args, **bad})
    assert stage(ctx, args)
    assert not stage(ctx, {**args, "fact": args["fact"].upper()})
    assert stage(ctx, {**args, "fact": "The user prefers quiet fans.", "evidence": "I prefer quiet fans."})
    with caplog.at_level("INFO"):
        finish(ctx, p._review)
    assert not bank.retains and not stage(ctx, args)
    assert ctx.cards == [{"text": "review:Shadow · not saved to Hindsight: "
                                  "The user prefers small servers. · The user prefers quiet fans."}]
    assert "shadow" in caplog.text and "facts=2" in caplog.text
    assert "servers" not in caplog.text and "quiet fans" not in caplog.text
    ctx.started.clear()
    ctx.handle = Handle()
    new = begin(ctx, p, "An unrelated question.")
    assert not stage(ctx, {**args, "ticket": new["ticket"]})
    finish(ctx, p._review)
    p.shutdown()


def test_apply_only_new_claims_one_primary_batch(provider, ctx, monkeypatch):
    from datetime import datetime, timezone

    first = datetime(2025, 6, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(plugin.review, "now", lambda: first)
    p, bank = make(provider, learning_mode="apply", auto_retain=False, mirror_builtin_memory=False,
                   retain_strategy="ordinary", retain_tags=["topic:demo"], recall_additional_banks=["other"])
    p.sync_turn("I prefer quiet fans.", "I see.")
    ctx.turn(message="I prefer quiet fans.", due=False, turn_id="fan-turn")
    monkeypatch.setattr(plugin.review, "now", lambda: first.replace(day=2))
    args = begin(ctx, p, "Small servers and SSDs are my preference.")
    assert stage(ctx, args)
    assert stage(ctx, {**args, "fact": "The user prefers quiet fans.", "evidence": "I prefer quiet fans."})
    assert stage(ctx, {**args, "fact": "The user prefers SSDs.", "entities": ["SSD"]})
    assert not stage(ctx, {**args, "fact": "The user prefers drives."})
    assert not bank.retains
    finish(ctx, p._review)
    batch, = bank.retains
    assert batch["bank_id"] == "demo" and batch["retain_async"] is False
    items = batch["items"]
    assert len(items) == len({item["document_id"] for item in items}) == 3
    assert items[0]["content"] == args["fact"] and items[1]["timestamp"] == first.isoformat()
    assert items[2]["entities"] == [{"text": "SSD"}]
    for item in items:
        assert item["strategy"] == "hermes_learning"
        assert item["tags"] == ["topic:demo", "source:hermes-learning", "session:session-1"]
        assert item["metadata"]["source"] == "hermes_learning"
        assert item["metadata"]["session_id"] == "session-1"
        assert args["ticket"] not in str(item)
        assert item["metadata"]["knowledge_source"] == "user"
        assert item["metadata"]["future_value"] == args["future_value"]
        assert item["metadata"]["prompt_version"] == "v2"
        assert item["metadata"]["applicability"] == "unspecified"
        assert item["metadata"]["semantic_type"] == "world"
        assert item["context"] and item["context"] != item["content"]
    assert items[1]["metadata"]["evidence"] == "I prefer quiet fans."
    assert items[1]["metadata"]["evidence_turn_id"] == "fan-turn"
    assert "turn_index" not in items[0]["metadata"] and items[0]["metadata"]["evidence_turn_id"] == "turn-2"
    assert p._build_retain_kwargs("ordinary")["strategy"] == "ordinary"
    p.shutdown()


@pytest.mark.parametrize("key", ["auto_retain", "mirror_builtin_memory"])
def test_apply_requires_explicitly_curated_writers(provider, ctx, key):
    config = {"learning_mode": "apply", "auto_retain": False, "mirror_builtin_memory": False}
    config[key] = True
    p, bank = make(provider, **config)
    assert p._review is None
    assert getattr(p, "_" + key) is True  # do not silently change upstream behavior
    p.shutdown()


def test_legacy_correction_opt_in_is_not_consent_to_learn(provider, ctx):
    from hindsight_hermes.config_schema import CONFIG_SCHEMA

    p, bank = provider({"mode": "local_external", "review_mode": "apply"}, client=Bank())
    ctx.turn(message="I prefer quiet fans.")
    assert p._review is None and not ctx.forks and not bank.checks
    for fields in (CONFIG_SCHEMA["fields"], p.get_config_schema()):
        defaults = {f["key"]: f.get("default") for f in fields}
        assert "review_mode" not in defaults and defaults["learning_mode"] == "off"
        assert defaults["auto_retain"] is True and defaults["mirror_builtin_memory"] is True
    p.shutdown()


def apply_provider(provider):
    return make(provider, learning_mode="apply", auto_retain=False, mirror_builtin_memory=False)


def test_missing_capability_does_not_register_review(hermes_env):
    ctx = Context()
    ctx.has_capability = lambda name: False
    plugin.register(ctx)
    assert not ctx.hooks and not ctx.tools
    assert ctx.provider.name == "hindsight"


def test_inactive_provider_module_is_ignored(provider, ctx, monkeypatch):
    from plugins import memory

    monkeypatch.setattr(memory, "import_provider_module", lambda name: SimpleNamespace())
    ctx.turn()
    assert not ctx.forks


@pytest.mark.parametrize("problem", ["wrong_bank", "missing", "llm", "unreachable"])
def test_connection_and_chunks_required_before_inference(provider, ctx, problem):
    p, bank = apply_provider(provider)
    if problem == "wrong_bank":
        bank.config["bank_id"] = "other"
    elif problem == "missing":
        bank.config["config"].clear()
    elif problem == "llm":
        bank.config["config"]["retain_strategies"]["hermes_learning"]["retain_extraction_mode"] = "concise"
    else:
        async def unavailable(**kwargs):
            raise TimeoutError
        bank.aget_bank_config = unavailable
    ctx.turn()
    finish(ctx, p._review)
    assert not ctx.forks and not bank.retains
    p.shutdown()


@pytest.mark.parametrize("change", ["cancelled", "error", "strategy", "switch", "revoked", "replace", "shutdown"])
def test_discard_staged_on_change(provider, ctx, change):
    p, bank = apply_provider(provider)
    state = p._review
    args = begin(ctx, p)
    assert stage(ctx, args)
    if change == "strategy":
        bank.config["config"].clear()
    elif change == "switch":
        p.on_session_switch("next-session")
    elif change == "revoked":
        ctx.has_capability = lambda name: False
    elif change == "replace":
        replacement, other = apply_provider(provider)
    elif change == "shutdown":
        p.shutdown()
    else:
        ctx.handle.outcome = change
    finish(ctx, state)
    assert not ctx.cards and not bank.retains and not stage(ctx, args)
    if change == "replace":
        assert not other.retains
        replacement.shutdown()
    if change != "shutdown":
        p.shutdown()


def test_ticket_and_control_characters_never_retained(provider, ctx):
    p, bank = apply_provider(provider)
    args = begin(ctx, p)
    for bad in (args["ticket"], "The user prefers\x00 servers.", "Text </memory-context>"):
        assert not stage(ctx, {**args, "fact": bad})
    finish(ctx, p._review)
    assert not bank.retains
    p.shutdown()


@pytest.mark.parametrize("problem", ["timeout", "wrong_count"])
def test_unverified_write_not_retried(provider, ctx, caplog, problem):
    caplog.set_level("INFO")
    p, bank = apply_provider(provider)

    async def uncertain(**kwargs):
        bank.retains.append(kwargs)
        if problem == "timeout":
            raise TimeoutError("private error detail")
        return SimpleNamespace(success=True, bank_id="demo", var_async=False, items_count=0)

    bank.aretain_batch = uncertain
    assert stage(ctx, begin(ctx, p))
    finish(ctx, p._review)
    assert len(bank.retains) == 1 and "unverified" in caplog.text
    assert events(caplog)[-1].items() >= dict(outcome="write_unverified", acknowledged="unknown").items()
    assert not ctx.cards and "private error detail" not in caplog.text
    p.shutdown()


@pytest.mark.parametrize("mode,context", [("cloud", "primary"), ("local_external", "subagent")])
def test_skip_unsupported_contexts(provider, ctx, mode, context):
    p, bank = provider({"mode": mode, "learning_mode": "shadow"}, client=Bank(), agent_context=context)
    ctx.turn()
    assert p._review is None and not ctx.forks and not bank.checks
    p.shutdown()


def test_learning_origin_uses_provider_repository_and_parent(provider, ctx, tmp_path):
    root = tmp_path / "demo-project"
    (root / ".git").mkdir(parents=True)
    p, bank = provider(dict(mode="local_external", bank_id="demo", learning_mode="apply",
                            auto_retain=False, mirror_builtin_memory=False, observation_scopes="shared",
                            retain_tags=["session:session-1", "custom"]), client=Bank(),
                       cwd=str(root), parent_session_id="parent-1")
    args = begin(ctx, p)
    p._cwd = str(tmp_path)
    p._parent_session_id = "changed"
    assert stage(ctx, dict(args, applicability="global"))
    finish(ctx, p._review)
    item, = bank.retains[0]["items"]
    assert item["tags"] == ["session:session-1", "custom", "source:hermes-learning",
                             "parent:parent-1", "project:demo-project"]
    assert item["metadata"]["origin_project"] == "demo-project"
    assert item["metadata"]["applicability"] == "global"
    assert item["observation_scopes"] == "shared" and str(tmp_path) not in str(item)
    p.shutdown()


def test_sensitive_project_and_self_parent_are_omitted(provider, ctx, tmp_path):
    root = tmp_path / "synthetic-sensitive"
    (root / ".git").mkdir(parents=True)
    p, bank = provider(dict(mode="local_external", bank_id="demo", learning_mode="apply",
                            auto_retain=False, mirror_builtin_memory=False), client=Bank(),
                       cwd=str(root), parent_session_id="session-1")
    assert stage(ctx, begin(ctx, p))
    finish(ctx, p._review)
    item, = bank.retains[0]["items"]
    assert item["tags"] == ["source:hermes-learning", "session:session-1"]
    assert "origin_project" not in item["metadata"] and root.name not in str(item)
    p.shutdown()


def test_timestamp_tracks_the_cited_row_not_the_review_or_other_tools(provider, ctx):
    from datetime import datetime, timezone

    p, bank = apply_provider(provider)
    message = "I deployed Atlas last week."
    tool = dict(role="tool", name="terminal", tool_call_id="first", content="Atlas ready", timestamp=1700000010)
    ctx.turn(message=message, timestamp=1700000000.5, results=[tool, dict(tool, tool_call_id="second",
             timestamp="2024-01-01T10:00:00+03:00")], due=False)
    args = begin(ctx, p)
    assert stage(ctx, dict(args, evidence=message, fact="The user deployed Atlas."))
    for i in (1, 2):
        assert stage(ctx, dict(args, knowledge_source="agent_experience", evidence=f"[T1.{i}] Atlas ready.",
                               fact=f"Atlas check {i} passed."))
    finish(ctx, p._review)
    user, first, second = bank.retains[0]["items"]
    assert user["timestamp"] == datetime.fromtimestamp(1700000000.5, timezone.utc).isoformat()
    assert first["timestamp"] == datetime.fromtimestamp(1700000010, timezone.utc).isoformat()
    assert second["timestamp"] == "2024-01-01T07:00:00+00:00"
    assert user["metadata"]["timestamp_source"] == "user_message"
    assert first["metadata"]["timestamp_source"] == "tool_result"
    assert all("occurred_at" not in i["metadata"] for i in (user, first, second))
    p.shutdown()


def test_invalid_or_absent_row_times_use_labeled_turn_capture(provider, ctx, monkeypatch):
    from datetime import datetime, timezone

    captured = datetime(2025, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(plugin.review, "now", lambda: captured)
    p, bank = apply_provider(provider)
    tool = dict(role="tool", name="terminal", content="Build passed", timestamp=float("nan"), tool_call_id="a")
    ctx.turn(timestamp="2025-01-01T04:00:00", results=[tool, dict(tool, timestamp=True, tool_call_id="b")])
    assert ctx.started.wait(2)
    ticket = ctx.forks[0][1].split("Review ticket: ")[1].split()[0]
    for i, ev in enumerate(("Just a question.", "[T1.1] Build passed", "[T1.2] Build passed")):
        assert stage(ctx, dict(ticket=ticket, evidence=ev, knowledge_source="agent_experience" if i else "user",
                               fact=f"Synthetic fact {i}.", future_value="Test fallback"))
    finish(ctx, p._review)
    for item in bank.retains[0]["items"]:
        assert item["timestamp"] == captured.isoformat() and item["metadata"]["timestamp_source"] == "turn_capture"
    p.shutdown()


@pytest.mark.parametrize("suffix", ["1", "T13:15:00Z"])
def test_user_occurrence_requires_complete_token_at_quote_offset(provider, ctx, suffix):
    p, _ = apply_provider(provider)
    quote = "We deployed on 2025-05-01"
    args = begin(ctx, p, f"Planned 2025-05-01. {quote}{suffix}.")
    assert not stage(ctx, dict(args, evidence=quote, occurred_at="2025-05-01", fact="Deployment on 2025-05-01."))
    finish(ctx, p._review)
    p.shutdown()


def test_user_occurrence_accepts_later_complete_quote_match(provider, ctx):
    p, _ = apply_provider(provider)
    quote = "We deployed on 2025-05-01"
    args = begin(ctx, p, f"{quote}1. Correction: {quote}.")
    assert stage(ctx, dict(args, evidence=quote, occurred_at="2025-05-01", fact="Deployment on 2025-05-01."))
    finish(ctx, p._review)
    p.shutdown()


def test_occurrence_requires_valid_date_in_exact_evidence_not_a_neighbour(provider, ctx):
    p, bank = apply_provider(provider)
    tool = dict(role="tool", name="terminal", tool_call_id="a", content="Private log: completed 2025-05-02T13:15:00Z")
    ctx.turn(results=[tool, dict(tool, tool_call_id="b", content="Different build 2025-05-03")], due=False)
    args = begin(ctx, p, "We deployed on 2025-05-01. Invalid date: 2025-02-30.")
    for wrong in ("2025-05-02", "2025-02-30", "yesterday", "2025-05-01T12:00:00Z"):
        assert not stage(ctx, dict(args, occurred_at=wrong, fact=f"Deployment on {wrong}."))
    assert stage(ctx, dict(args, evidence="We deployed on 2025-05-01.", fact="Deployment on 2025-05-01.",
                           occurred_at="2025-05-01"))
    for when in ("2025-05-03", "2025-05-02T13:15:00Z"):
        accepted = stage(ctx, dict(args, knowledge_source="agent_experience", semantic_type="experience",
                                   evidence=f"[T1.1] Build completed {when}", fact=f"I completed a build {when}.",
                                   occurred_at=when))
        assert accepted == (when == "2025-05-02T13:15:00Z")
    finish(ctx, p._review)
    user, agent = bank.retains[0]["items"]
    assert user["metadata"]["occurred_at"] == "2025-05-01"
    assert agent["metadata"]["occurred_at"] == "2025-05-02T13:15:00Z"
    assert "Private log" not in str(bank.retains) and "occurred_at" not in user
    assert user["timestamp"] != user["metadata"]["occurred_at"]
    p.shutdown()


def test_classification_is_not_implied_by_evidence_source(provider, ctx, caplog):
    p, bank = apply_provider(provider)
    ctx.turn(results=[dict(role="tool", name="terminal", tool_call_id="r", content="Build passed")])
    assert ctx.started.wait(2)
    ticket = ctx.forks[0][1].split("Review ticket: ")[1].split()[0]
    args = dict(ticket=ticket, knowledge_source="agent_experience", evidence="[T1.1] Build passed.",
                future_value="Check compatibility.", context="Atlas release validation", applicability="project")
    assert stage(ctx, dict(args, fact="Atlas builds successfully.", semantic_type="world"))
    assert stage(ctx, dict(args, fact="I verified the Atlas build.", semantic_type="experience"))
    finish(ctx, p._review)
    world, experience = bank.retains[0]["items"]
    assert [i["metadata"]["semantic_type"] for i in (world, experience)] == ["world", "experience"]
    for item in (world, experience):
        assert "fact_type" not in item and item["metadata"]["applicability"] == "project"
        assert item["context"] == args["context"] and "origin_project" not in item["metadata"]
    assert args["context"] not in str(ctx.cards) + caplog.text
    p.shutdown()


def test_reject_unsafe_or_forged_learning_fields(provider, ctx):
    p, bank = apply_provider(provider)
    args = begin(ctx, p)
    for bad in (dict(context=args["ticket"]), dict(context="synthetic-sensitive"), dict(context="line\nbreak"),
                dict(context="a" * 241), dict(semantic_type="experience"), dict(semantic_type="opinion"),
                dict(applicability="all"), dict(origin_project="other"), dict(tags=["session:other"])):
        assert not stage(ctx, dict(args, **bad))
    finish(ctx, p._review)
    assert not bank.retains
    p.shutdown()


def test_sdk_serializes_learning_strategy(provider, ctx, caplog):
    # Exercise the real request builder but stop before any HTTP transport.
    from contextvars import ContextVar
    from datetime import datetime

    from hindsight_client import Hindsight
    from hindsight_client_api.models.retain_response import RetainResponse

    p, bank = apply_provider(provider)
    requests = []

    async def capture(bank_id, request, **kwargs):
        requests.append((bank_id, request.to_dict()))
        return RetainResponse(success=True, bank_id=bank_id, items_count=1, var_async=False)

    bank._retain_suspended = ContextVar("suspended", default=False)
    bank._memory_api = SimpleNamespace(retain_memories=capture)
    bank._timeout = 10
    bank.aretain_batch = Hindsight.aretain_batch.__get__(bank)
    args = begin(ctx, p, message="I switched to small servers on 2025-05-01.")
    assert stage(ctx, {**args, "entities": ["servers"], "context": "Hardware selection",
                       "applicability": "global", "semantic_type": "world", "occurred_at": "2025-05-01"})
    with caplog.at_level("INFO"):
        finish(ctx, p._review)
    assert "acknowledged: facts=1" in caplog.text
    (bank_id, body), = requests
    item, = body["items"]
    assert bank_id == "demo" and body["async"] is False
    assert item["content"] == args["fact"] and item["strategy"] == "hermes_learning"
    assert item["entities"][0]["text"] == "servers"
    assert item["context"] == "Hardware selection" and "session:session-1" in item["tags"]
    assert item["metadata"]["applicability"] == "global"
    assert item["metadata"]["occurred_at"] == "2025-05-01" and item["metadata"]["semantic_type"] == "world"
    assert all(isinstance(v, str) for v in item["metadata"].values())
    assert datetime.fromisoformat(item["timestamp"]).tzinfo is not None
    assert item["metadata"]["evidence"] == args["evidence"] and args["ticket"] not in str(body)
    assert item["metadata"]["future_value"] == args["future_value"]
    p.shutdown()


def test_continuation_keeps_both_observations_under_original_request(provider, ctx):
    p, _ = make(provider)
    message = "Check this build."
    tool = dict(role="tool", name="read_file", tool_call_id="read", content="Build settings")
    ctx.turn(message=message, turn_id="build", due=False,
             previous=[dict(role="user", content=message, message_uid="older"), dict(tool, name="web_search")],
             results=[tool, dict(role="assistant", content="Checking the build:"),
                      dict(role="user", content="Continue with the work."),
                      dict(tool, name="terminal", tool_call_id="run", content="Build passed")])
    assert len(p._review.pending) == 1
    turn, = p._review.pending
    assert (turn.turn_id, turn.message) == ("build", message)
    assert [tool.name for tool in turn.tools] == ["read_file", "terminal"]
    p.shutdown()


@pytest.mark.parametrize("problem", ["no_pre", "no_turn_id", "no_uid", "lost", "duplicate"])
def test_never_infer_turn_boundary_from_repeated_text(provider, ctx, problem):
    p, _ = make(provider)
    row = dict(role="user", content="Check this build.", message_uid="current")
    older = dict(row, message_uid="older")
    if problem == "no_uid":
        del row["message_uid"]
    event = dict(session_id="session-1", turn_id=None if problem == "no_turn_id" else "build",
                 user_message=row["content"])
    if problem != "no_pre":
        ctx.hooks["pre_llm_call"](**event, conversation_history=[older, row])
    history = [older] if problem == "lost" else [older, row, row.copy()] if problem == "duplicate" else [older, row]
    ctx.hooks["post_llm_call"](**event, conversation_history=history, review_signals=dict(background_review_enabled=True))
    assert not p._review.pending
    p.shutdown()


def test_late_or_replayed_post_does_not_consume_another_turn(provider, ctx):
    p, _ = make(provider)
    row = dict(role="user", content="Check this build.", message_uid="current")
    event = dict(session_id="session-1", user_message=row["content"], conversation_history=[row])
    for turn_id in ("aborted", "current"):
        ctx.hooks["pre_llm_call"](**event, turn_id=turn_id)
    for turn_id in ("aborted", "current", "current"):
        ctx.hooks["post_llm_call"](**event, turn_id=turn_id, review_signals=dict(background_review_enabled=True))
    assert [t.turn_id for t in p._review.pending] == ["current"]
    p.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "apply"])
def test_agent_experience_requires_recent_observation(provider, ctx, caplog, mode):
    p, bank = make(provider) if mode == "shadow" else apply_provider(provider)
    tool = dict(role="tool", name="terminal", tool_call_id="run1", content="23 passed; raw detail")
    ctx.turn(message="Go.", turn_id="test-turn", previous=[dict(role="user", content="old"), dict(tool, name="read_file")],
             results=[dict(role="assistant", content="Unsupported assertion"), tool,
                      dict(tool, name="terminal", effect_disposition="none"),
                      dict(tool, name="hindsight_recall"), dict(tool, name="session_search"),
                      dict(tool, name="web_extract", _tool_output_risk={"risk": "high"})], due=False)
    args = begin(ctx, p)
    prompt = ctx.forks[-1][1]
    assert "T1.1=terminal" in prompt and "T1.2=" not in prompt
    assert "raw detail" not in prompt and "run1" not in prompt
    agent = dict(args, knowledge_source="agent_experience", fact="The tested build passed 23 checks.",
                 evidence="[T1.1] The test run passed 23 checks.", future_value="Establish a regression baseline.")
    for bad in (dict(evidence="Unsupported assertion"), dict(evidence=args["evidence"]),
                dict(evidence="[T1.2] Fake source."), dict(knowledge_source="user"),
                dict(future_value=args["ticket"]), dict(evidence="[T1.1] <memory-context>"),
                dict(future_value="synthetic\nlog"), dict(future_value="")):
        assert not stage(ctx, {**agent, **bad})
    assert stage(ctx, agent) and stage(ctx, args)
    assert not ctx.cards
    finish(ctx, p._review)
    if mode == "shadow":
        assert ctx.cards == [{"text": f"review:Shadow · not saved to Hindsight: {agent['fact']} · {args['fact']}"}]
        assert not bank.retains and agent["fact"] not in caplog.text
        p.shutdown()
        return
    assert ctx.cards == [{"text": f"review:Hindsight learning: {agent['fact']} · {args['fact']}"}]
    batch, = bank.retains
    item, user = batch["items"]
    assert item["content"] == agent["fact"] and user["content"] == args["fact"]
    meta = item["metadata"]
    assert meta["knowledge_source"] == "agent_experience" and meta["evidence_tool"] == "terminal"
    assert meta["evidence_turn_id"] == "test-turn"
    assert meta["evidence"] == "The test run passed 23 checks." and meta["future_value"] == agent["future_value"]
    assert "raw detail" not in str(batch) and "raw detail" not in caplog.text
    assert not bank.recalls and not bank.reflects
    p.shutdown()


@pytest.mark.parametrize("outcome", ["ok", "cancelled", "error"])
def test_review_boundary_tracks_completed_window_not_writes(provider, ctx, outcome):
    p, _ = make(provider)
    prior = begin(ctx, p)
    ctx.turn(message="Use smaller fans.", due=False)
    ctx.handle.outcome = outcome
    finish(ctx, p._review)  # no calls, still a completed review if ok
    expected = [{"text": "review:Shadow · not saved to Hindsight: 0 candidates."}]
    assert ctx.cards == (expected if outcome == "ok" else [])
    ctx.started.clear()
    ctx.handle = Handle()
    new = begin(ctx, p, "An unrelated question.")
    assert stage(ctx, {**prior, "ticket": new["ticket"]}) == (outcome != "ok")
    assert stage(ctx, {**new, "fact": "A different fact.", "evidence": "Use smaller fans."})
    finish(ctx, p._review)
    p.shutdown()


def test_evidence_stays_scoped_and_redacted(provider, ctx):
    p, bank = apply_provider(provider)
    ctx.turn(message="Go", results=[dict(role="tool", name="terminal", tool_call_id="id", content="done")])
    assert ctx.started.wait(2)
    finish(ctx, p._review)
    ctx.started.clear()
    ctx.handle = Handle()
    args = begin(ctx, p)
    assert not stage(ctx, dict(args, knowledge_source="agent_experience", evidence="[T1.1] Now obsolete."))
    assert not stage(ctx, dict(args, future_value="synthetic-sensitive"))
    finish(ctx, p._review)
    assert not bank.retains and not ctx.cards
    p.shutdown()


@pytest.mark.parametrize("problem", ["cancelled", "error", "missing_grant", "switch"])
def test_shadow_does_not_publish_staged_text_on_failure_or_lost_access(provider, ctx, problem):
    p, bank = make(provider)
    state = p._review
    assert stage(ctx, begin(ctx, p))
    if problem == "missing_grant":
        ctx.has_capability = lambda name: name == "llm.session_fork"
    elif problem == "switch":
        p.on_session_switch("next-session")
    else:
        ctx.handle.outcome = problem
    finish(ctx, state)
    assert not ctx.cards and not bank.retains
    p.shutdown()


@pytest.mark.parametrize("problem", ["missing_grant", "refused", "error", "switched"])
def test_notify_best_effort_after_ack(provider, ctx, caplog, problem):
    caplog.set_level("INFO")
    p, bank = apply_provider(provider)
    state = p._review
    args = begin(ctx, p)
    assert stage(ctx, args)
    if problem == "missing_grant":
        ctx.has_capability = lambda name: name == "llm.session_fork"
    elif problem == "switched":
        retain = bank.aretain_batch

        async def switch(**kwargs):
            result = await retain(**kwargs)
            p._review = None
            return result

        bank.aretain_batch = switch
    else:
        def unavailable(card):
            ctx.cards.append(card)
            if problem == "error":
                raise RuntimeError("private detail")
            return {"ok": False, "error": "no_conversation"}

        ctx.post_card = unavailable
    finish(ctx, state)
    assert len(ctx.cards) == (1 if problem in ("refused", "error") else 0)
    assert len(bank.retains) == 1 and "unverified" not in caplog.text
    notification = {"error": "unavailable", "switched": "inactive"}.get(problem, problem)
    assert events(caplog)[-1].items() >= dict(outcome="saved", acknowledged="1", notification=notification).items()
    assert "private detail" not in caplog.text and args["fact"] not in caplog.text
    p.shutdown()


def test_review_notice_preserves_fact_punctuation_and_skips_empty():
    assert not list(plugin.review._cards([]))
    fact = "Build v1: the label uses A · B."
    assert list(plugin.review._cards([fact])) == [{"text": f"review:Hindsight learning: {fact}"}]


@pytest.mark.parametrize("mode, prefix", [
    ("apply", "review:Hindsight learning: "),
    ("shadow", "review:Shadow · not saved to Hindsight: "),
])
def test_large_notifications_split_between_facts(provider, ctx, mode, prefix):
    p, bank = make(provider, learning_mode=mode, auto_retain=False, mirror_builtin_memory=False,
                   learning_max_memories=10)
    args = begin(ctx, p)
    facts = [str(i) + "x" * 511 for i in range(10)]
    for fact in facts:
        assert stage(ctx, dict(args, fact=fact))
    finish(ctx, p._review)
    assert bool(bank.retains) == (mode == "apply")
    assert all(card["text"].startswith(prefix) and len(card["text"]) <= 2000 for card in ctx.cards)
    assert " · ".join(card["text"].removeprefix(prefix) for card in ctx.cards) == " · ".join(facts)
    p.shutdown()
