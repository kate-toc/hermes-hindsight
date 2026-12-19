"""Learn from recent user statements and tool observations on native memory nudges."""

from __future__ import annotations

import logging
import secrets
import threading
import uuid
import weakref
from collections import deque
from typing import Literal, NamedTuple

from agent.memory_provider import spawn_context_thread
from agent.redact import redact_sensitive_text
from hermes_constants import get_hermes_home
from hermes_time import now
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import learning_prompt

logger = logging.getLogger(__name__)
_TOOL = "hindsight_learn"
_STRATEGY = "hermes_learning"
_sessions = weakref.WeakValueDictionary()
_lock = threading.RLock()


class Learning(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    ticket: str = Field(min_length=32, max_length=32)
    fact: str = Field(min_length=8, max_length=512, description="One self-contained, attributed fact")
    knowledge_source: Literal["user", "agent_experience"]
    evidence: str = Field(min_length=8, max_length=512, description="Exact user quote or [Tn.m] observation summary")
    future_value: str = Field(min_length=1, max_length=512)
    entities: list[str] = Field(default_factory=list, max_length=6, description="Optional entity names in the fact")


class Turn(NamedTuple):
    message: str
    timestamp: str
    tools: tuple[str, ...]
    turn_id: str


# Keep only observation locators, never a second copy of tool outputs. No memory,
# session search, delegate summaries, or generic dispatch tools as independent sources.
_OBSERVABLE = {"terminal", "execute_code", "read_file", "search_files", "patch", "write_file",
               "web_extract", "web_search", "browser_exec", "vision_analyze"}


def _turn(message, history, turn_id, uid):
    if not isinstance(message, str) or "<memory-context" in message.casefold():
        return None
    # Continuation nudges also have role=user. Only the opening UID defines the boundary.
    starts = [i for i, row in enumerate(history or ()) if isinstance(row, dict) and row.get("message_uid") == uid]
    if len(starts) != 1:
        return None
    start = starts[0]
    opening = history[start]
    if opening.get("role") != "user" or opening.get("display_kind") or opening.get("content") != message:
        return None
    tools = []
    for row in reversed(history[start + 1:]):
        if not isinstance(row, dict):
            continue
        name = row.get("tool_name") or row.get("name")
        content = row.get("content")
        risk = row.get("_tool_output_risk") or {}
        if (row.get("role") == "tool" and isinstance(name, str) and name in _OBSERVABLE
                and row.get("tool_call_id") and row.get("effect_disposition") != "none"
                and isinstance(content, str) and content.strip() and len(tools) < 32
                and isinstance(risk, dict) and risk.get("risk") != "high"
                and "<memory-context" not in content.casefold()):
            tools.append(name)
    return Turn(message if 8 <= len(message) <= 16384 else "", now().isoformat(), tuple(reversed(tools)), turn_id)


def _observations(turns):
    # Limit the runtime index so even a busy session fits Hermes' fork prompt cap.
    refs = [(f"T{i}.{j}", (turn, name)) for i, turn in enumerate(turns, 1)
            for j, name in enumerate(turn.tools, 1)]
    return dict(refs[-96:])


def _ground(item, turns, observations):
    if item.knowledge_source == "user":
        for turn in reversed(turns):
            if item.evidence in turn.message:
                return turn, {"evidence": item.evidence}
    else:
        ref, _, summary = item.evidence.partition(" ")
        source = observations.get(ref[1:-1])
        if source and ref.startswith("[") and ref.endswith("]") and len(summary.strip()) >= 8:
            turn, name = source
            return turn, {"evidence": summary.strip(), "evidence_tool": name}
    return None


def _safe(value, ticket):
    text = value.casefold()
    return (value.isprintable() and ticket not in text and "<memory-context" not in text
            and "</memory-context" not in text
            and redact_sensitive_text(value, force=True, redact_url_credentials=True) == value)


def _cards(facts, *, shadow=False):
    # Desktop and Web App recognize review: rows and group adjacent notices.
    heading = "review:Shadow · not saved to Hindsight: " if shadow else "review:Hindsight learning: "
    text = ""
    for fact in facts:
        candidate = f"{text} · {fact}" if text else heading + fact
        if len(candidate) > 2000:  # Hermes card limit; each fact is at most 512 characters.
            yield {"text": text}
            candidate = heading + fact
        text = candidate
    if text:
        yield {"text": text}
    elif shadow:
        yield {"text": heading + "0 candidates."}


def attach(provider):
    mode = (provider._config or {}).get("learning_mode")
    if provider._agent_context != "primary" or not provider._session_id:
        return None
    with _lock:
        _sessions.pop((str(get_hermes_home()), provider._session_id), None)
    if mode not in ("shadow", "apply") or provider._mode != "local_external":
        return None
    if mode == "apply" and (provider._auto_retain or provider._mirror_builtin_memory):
        logger.warning("Hindsight learning disabled: apply requires auto_retain and mirror_builtin_memory off")
        return None
    limit = provider._config.get("learning_max_memories", 3)
    if isinstance(limit, str) and limit in {str(n) for n in range(1, 11)}:
        limit = int(limit)
    if type(limit) is not int or not 1 <= limit <= 10:
        logger.warning("Hindsight learning disabled: learning_max_memories must be 1–10")
        return None
    state = Review(provider, mode, limit)
    with _lock:
        _sessions[state.key] = state
    return state


class Review:
    def __init__(self, provider, mode, limit):
        self.limit = limit
        self.owner = weakref.ref(provider)
        self.key = (str(get_hermes_home()), provider._session_id)
        self.bank = provider._bank_id
        self.url = provider._api_url
        self.mode = mode
        self.opening: tuple[str, str] | None = None  # (turn_id, message_uid), not a copy of the prompt
        self.pending = deque(maxlen=32)
        self.idle = threading.Event()
        self.idle.set()

    def active(self):
        with _lock:
            if _sessions.get(self.key) is not self:
                return False
        p = self.owner()
        return (p is not None and p._review is self and p._bank_id == self.bank and p._api_url == self.url
                and p._session_id == self.key[1] and not p._shutting_down.is_set()
                and p._mode == "local_external" and (p._config or {}).get("learning_mode") == self.mode
                and p._agent_context == "primary" and not p._writes_disabled
                and (self.mode != "apply" or not (p._auto_retain or p._mirror_builtin_memory)))

    def ready(self):
        # Unknown strategy names otherwise fall back to normal extraction without an API error.
        provider = self.owner()
        if provider is None:
            return False
        result = provider._run_hindsight_operation(
            lambda client: client.aget_bank_config(bank_id=self.bank), repeatable=False
        )
        strategies = result["config"].get("retain_strategies") or {}
        return (result["bank_id"] == self.bank
                and strategies.get(_STRATEGY, {}).get("retain_extraction_mode") == "chunks")

    def retain(self, staged, ctx):
        provider = self.owner()
        # Recheck after inference: a changed strategy could silently re-enable extraction.
        if provider is None or not self.ready():
            logger.warning("Hindsight learning skipped: missing chunks strategy")
            return
        items = []
        for claim, turn, evidence in staged.values():
            item = provider._build_retain_kwargs(claim.fact, occurred_at=turn.timestamp)
            # The auto-retain counter does not advance in curated mode.
            item["metadata"].pop("turn_index", None)
            item["metadata"].update(source=_STRATEGY, evidence_turn_id=turn.turn_id, prompt_version=learning_prompt.VERSION,
                                    knowledge_source=claim.knowledge_source, future_value=claim.future_value,
                                    **evidence)
            item["strategy"] = _STRATEGY
            item["document_id"] = f"hermes-learning-{uuid.uuid4().hex}"
            if claim.entities:
                item["entities"] = [{"text": text} for text in dict.fromkeys(claim.entities)]
            items.append(item)
        if not self.active() or not ctx.has_capability("llm.session_fork"):
            return
        # One synchronous batch in this background thread. Never spool/replay ambiguous writes.
        try:
            result = provider._run_hindsight_operation(
                lambda client: client.aretain_batch(bank_id=self.bank, items=items, retain_async=False),
                repeatable=False,
            )
            if (result.success is True and result.bank_id == self.bank and result.var_async is False
                    and result.items_count == len(items)):
                logger.info("Hindsight learning acknowledged: facts=%d", len(items))
                self._notify(ctx, [item["content"] for item in items])
                return
        except Exception:
            pass  # SDK errors may include submitted text.
        logger.warning("Hindsight learning write unverified; not retrying")

    def _notify(self, ctx, facts):
        # spawn_context_thread preserves the originating conversation binding.
        # Never guess a destination or turn a display failure into a write retry.
        try:
            for card in _cards(facts, shadow=self.mode == "shadow"):
                if not self.active() or not ctx.has_capability("conversation.cards"):
                    return
                if ctx.post_card(card).get("ok") is not True:
                    logger.warning("Hindsight learning notification refused")
                    return
        except Exception:
            logger.warning("Hindsight learning notification unavailable")


def register(ctx):
    runs = {}
    lock = threading.Lock()

    def learn(args, *, turn_origin=None, session_id=None, **kwargs):
        denied = '{"accepted":false}'
        if turn_origin != f"plugin_fork:{ctx.plugin_id}":
            return denied
        try:
            item = Learning.model_validate(args)
        except ValidationError:
            return denied
        with lock:
            run = runs.get(item.ticket)
            if not run:
                return denied
            state, turns, observations, staged = run
            if not state.active() or session_id != state.key[1] or len(staged) >= state.limit:
                return denied
            key = " ".join(item.fact.casefold().split())
            if key in staged or not all(_safe(v, item.ticket) for v in
                                        (item.fact, item.evidence, item.future_value, *item.entities)):
                return denied
            if any(not 1 <= len(name) <= 96 or name not in item.fact for name in item.entities):
                return denied
            evidence = _ground(item, turns, observations)
            if not evidence:
                return denied
            staged[key] = (item, *evidence)
            return '{"accepted":true}'

    ctx.register_tool(name=_TOOL, toolset="hindsight_review", handler=learn, schema={
        "name": _TOOL, "description": "Only for the Hindsight learning fork. Stage a new, evidence-backed fact.",
        "parameters": Learning.model_json_schema(),
    })

    def provider_review():
        # The memory loader and general plugin manager import separate package instances.
        try:
            from plugins.memory import import_provider_module

            return import_provider_module("hindsight").review
        except (ImportError, AttributeError):
            return None

    def pre_llm_call(*, session_id, turn_id=None, conversation_history=None, **kwargs):
        module = provider_review()
        if module is None:
            return
        with module._lock:
            state = module._sessions.get((str(get_hermes_home()), session_id))
            if not state or not state.active():
                return
            # A new turn replaces an abandoned one, even if the new row lacks a UID.
            state.opening = None
            row = conversation_history[-1] if conversation_history else None
            uid = row.get("message_uid") if isinstance(row, dict) else None
            if isinstance(turn_id, str) and turn_id and isinstance(uid, str) and uid:
                state.opening = (turn_id, uid)

    def post_llm_call(*, session_id, user_message, conversation_history=None, turn_id=None,
                      review_signals=None, side_question_token=None, **kwargs):
        flags = review_signals or {}
        module = provider_review()
        if module is None:
            return
        with module._lock:
            state = module._sessions.get((str(get_hermes_home()), session_id))
            if not state or not state.active() or not state.opening or state.opening[0] != turn_id:
                return
            _, uid = state.opening
            state.opening = None
            if flags.get("background_review_enabled") is not True or not ctx.has_capability("llm.session_fork"):
                return
            turn = _turn(user_message, conversation_history, turn_id, uid)
            if turn is not None:
                state.pending.append(turn)
            if not (flags.get("memory_review_due") is True and side_question_token and state.idle.is_set()
                    and any(t.message or t.tools for t in state.pending)):
                return
            state.idle.clear()
            turns = tuple(state.pending)

        def run():
            ticket = secrets.token_hex(16)
            staged = {}
            try:
                if not state.active() or not state.ready() or not state.active():
                    logger.warning("Hindsight learning skipped: inactive or missing chunks strategy")
                    return
                observations = _observations(turns)
                with lock:
                    runs[ticket] = state, turns, observations, staged
                prompt = learning_prompt.PROMPT.format(ticket=ticket, max_memories=state.limit)
                prompt += f"\nReview window: last {len(turns)} user turns, oldest first."
                if observations:
                    prompt += ("\nFor agent experience prefix evidence with [Tn.m] from this index "
                               "(turn.result, eligible results in order). Cite only results you can inspect: "
                               + ", ".join(f"{ref}={name}" for ref, (_, name) in observations.items()))
                else:
                    prompt += "\nNo eligible tool observations in this window."
                handle = ctx.fork_session(side_question_token, prompt, tools=[_TOOL],
                                          max_iterations=state.limit + 1, timeout=90)
                if handle is None:
                    return
                if not handle.wait(120):
                    handle.cancel()
                    return
                if handle.outcome != "ok" or not state.active() or not ctx.has_capability("llm.session_fork"):
                    return
                with lock:
                    runs.pop(ticket, None)
                # Even an empty successful review closes its window. Keep arrivals
                # during inference, including identical messages and deque overflow.
                with module._lock:
                    reviewed = {id(turn) for turn in turns}
                    while state.pending and id(state.pending[0]) in reviewed:
                        state.pending.popleft()
                logger.info("Hindsight learning %s: facts=%d", state.mode, len(staged))
                if state.mode == "shadow":
                    state._notify(ctx, [claim.fact for claim, _, _ in staged.values()])
                elif state.mode == "apply" and staged:
                    state.retain(staged, ctx)
            except Exception:
                logger.warning("Hindsight learning unavailable")
            finally:
                with lock:
                    runs.pop(ticket, None)
                state.idle.set()

        try:
            spawn_context_thread(run, name="hindsight-learning").start()
        except Exception:
            state.idle.set()
            logger.warning("Hindsight learning worker unavailable")

    ctx.register_hook("pre_llm_call", pre_llm_call)
    ctx.register_hook("post_llm_call", post_llm_call)
