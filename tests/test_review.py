"""Offline contracts for the opt-in self-curated learning fork."""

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

    def turn(self, block="", *, due=True, session="session-1", enabled=True, token="lease",
             message="Just a question.", previous=(), results=(), turn_id=None):
        self.turn_number += 1
        turn_id = turn_id or f"turn-{self.turn_number}"
        row = {"role": "user", "content": message, "message_uid": f"msg-{self.turn_number}"}
        self.hooks["pre_llm_call"](session_id=session, turn_id=turn_id, user_message=message,
                                   conversation_history=[*previous, row.copy()])
        if block:
            row["api_content"] = f"{message}\n\n<memory-context>\n{block}\n</memory-context>"
        self.hooks["post_llm_call"](
            session_id=session, turn_id=turn_id, user_message=message,
            conversation_history=[*previous, row, *results], side_question_token=token,
            review_signals=dict(memory_review_due=due, skill_review_due=True, background_review_enabled=enabled),
        )


@pytest.fixture
def ctx(hermes_env, monkeypatch):
    from plugins import memory

    monkeypatch.setattr(memory, "import_provider_module", lambda name: plugin, raising=False)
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
        return self.ready.wait(timeout)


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


@pytest.mark.parametrize("limit", [1, 5, 10])
def test_v1_prompt_and_configured_limit(provider, ctx, limit):
    from hindsight_hermes.config_schema import CONFIG_SCHEMA

    p, _ = make(provider, learning_max_memories=limit)
    args = begin(ctx, p)
    _, prompt, opts = ctx.forks[0]
    assert "Review the knowledge acquired since your previous long-term memory review." in prompt
    assert "verified version, revision, or observation date" in prompt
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
        assert item["strategy"] == "hermes_learning" and item["tags"] == ["topic:demo"]
        assert item["metadata"]["source"] == "hermes_learning"
        assert item["metadata"]["session_id"] == "session-1"
        assert args["ticket"] not in str(item)
        assert item["metadata"]["knowledge_source"] == "user"
        assert item["metadata"]["future_value"] == args["future_value"]
        assert item["metadata"]["prompt_version"] == "v1"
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
    assert not ctx.cards and "private error detail" not in caplog.text
    p.shutdown()


@pytest.mark.parametrize("mode,context", [("cloud", "primary"), ("local_external", "subagent")])
def test_skip_unsupported_contexts(provider, ctx, mode, context):
    p, bank = provider({"mode": mode, "learning_mode": "shadow"}, client=Bank(), agent_context=context)
    ctx.turn()
    assert p._review is None and not ctx.forks and not bank.checks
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
    args = begin(ctx, p)
    assert stage(ctx, {**args, "entities": ["servers"]})
    with caplog.at_level("INFO"):
        finish(ctx, p._review)
    assert "acknowledged: facts=1" in caplog.text
    (bank_id, body), = requests
    item, = body["items"]
    assert bank_id == "demo" and body["async"] is False
    assert item["content"] == args["fact"] and item["strategy"] == "hermes_learning"
    assert item["entities"][0]["text"] == "servers"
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
    assert (turn.turn_id, turn.message, turn.tools) == ("build", message, ("read_file", "terminal"))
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
