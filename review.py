"""Learn from recent user statements and tool observations on native memory or skill nudges."""

from __future__ import annotations

import hashlib
import logging
import re
import secrets
import threading
import time
import uuid
import weakref
from collections import OrderedDict, deque
from datetime import datetime, timezone
from itertools import islice
from typing import Literal, NamedTuple

from agent.memory_provider import spawn_context_thread
from agent.redact import redact_sensitive_text
from hermes_constants import get_hermes_home
from hermes_time import now
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import learning_prompt
from .settings import _project_name, _repository_root

logger = logging.getLogger(__name__)
_TOOL = "hindsight_learn"
_STRATEGY = "hermes_learning"
_sessions = weakref.WeakValueDictionary()
_lock = threading.RLock()
_windows = OrderedDict()
_MAX_WINDOWS = 32


class _Result(NamedTuple):
    outcome: str
    acknowledged: int | str = 0
    notification: str = "not_requested"


def _trigger(flags):
    memory, skill = flags.get("memory_review_due"), flags.get("skill_review_due")
    if memory is True:
        return "both" if skill is True else "memory"
    if skill is True:
        return "skill"
    return "none" if memory is False and skill is False else "unknown"


class _Trace:
    """Only bounded counts, opaque IDs and fixed labels cross the log boundary."""

    def __init__(self, session_id, trigger, flags):
        self.started = time.monotonic_ns()
        self.trigger = trigger
        self.session = hashlib.sha256(session_id.encode()).hexdigest()[:16]
        self.trace = uuid.uuid4().hex[:12]  # Never use the staging ticket for correlation.
        self.signals = {}
        for key in ("memory_review_due", "skill_review_due", "background_review_enabled"):
            value = flags.get(key)
            self.signals[key] = str(value).lower() if type(value) is bool else "unknown"
        for key in ("user_turns_since_memory_review", "memory_nudge_interval",
                    "tool_iterations_since_skill_review", "skill_nudge_interval"):
            value = flags.get(key)
            self.signals[key] = value if type(value) is int and 0 <= value < 2**63 else "unknown"

    def event(self, event, **fields):
        try:
            logger.info("Hindsight learning event=%s session=%s trace=%s trigger=%s %s",
                        event, self.session, self.trace, self.trigger,
                        " ".join(f"{key}={value}" for key, value in fields.items()))
        except Exception:
            pass  # A logging failure must not change admission, retention or cleanup.

    def turn(self, state, reason):
        self.event("turn", decision="start" if reason == "eligible" else "skip", reason=reason,
                   mode=state.mode, limit=state.limit, pending_turns=len(state.pending),
                   evidence_turns=sum(bool(t.message or t.tools) for t in state.pending), **self.signals)

    def finish(self, result, proposed):
        self.event("finished", duration_ms=(time.monotonic_ns() - self.started) // 1_000_000,
                   proposed=proposed, **result._asdict())


def _fork_failure(status):
    if type(status) is str:
        if status in {"cancelled", "superseded", "timeout", "budget_exhausted", "error", "error:spawn"}:
            return status
        if status.startswith("refused:"):
            return "refused"
    return "failed"


class Learning(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    ticket: str = Field(min_length=32, max_length=32)
    fact: str = Field(min_length=8, max_length=512, description="One self-contained, attributed fact")
    knowledge_source: Literal["user", "agent_experience"]
    semantic_type: Literal["world", "experience"] = "world"
    context: str = Field(default="", max_length=240)
    applicability: Literal["global", "project", "unspecified"] = "unspecified"
    occurred_at: str = Field(default="", max_length=32, description="Explicit ISO date or zoned timestamp, if known")
    evidence: str = Field(min_length=8, max_length=512, description="Exact user quote or [Tn.m] observation summary")
    future_value: str = Field(min_length=1, max_length=512)
    entities: list[str] = Field(default_factory=list, max_length=6, description="Optional entity names in the fact")


class ToolResult(NamedTuple):
    name: str
    timestamp: str | None
    dates: frozenset[str]


class Turn(NamedTuple):
    message: str
    timestamp: str | None
    captured_at: str
    tools: tuple[ToolResult, ...]
    turn_id: str


# Keep locators, timestamps and bounded date tokens, never a second copy of tool outputs. No memory,
# session search, delegate summaries, or generic dispatch tools as independent sources.
_OBSERVABLE = {"terminal", "execute_code", "read_file", "search_files", "patch", "write_file",
               "web_extract", "web_search", "browser_exec", "vision_analyze"}


_EVENT_TIME = re.compile(
    r"(?<!\w)[0-9]{4}-[0-9]{2}-[0-9]{2}"
    r"(?:T[0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]{1,6})?)?(?:Z|[+-][0-9]{2}:[0-5][0-9]))?(?!\w)"
)


def _event_times(text):
    # Keep original precision/offset. Neither the message nor review clock proves an event date.
    tokens = set()
    for match in islice(_EVENT_TIME.finditer(text, 0, 65536), 16):
        token = match.group()
        try:
            datetime.fromisoformat(token).utcoffset()
        except ValueError:
            continue
        tokens.add(token)
    return frozenset(tokens)


def _row_time(row):
    value = row.get("timestamp")
    try:
        if type(value) in (int, float):  # Hermes stamps live messages in Unix seconds.
            return datetime.fromtimestamp(value, timezone.utc).isoformat()
        if isinstance(value, str) and len(value) <= 40:
            dt = datetime.fromisoformat(value)
            if dt.tzinfo is not None:
                return dt.astimezone(timezone.utc).isoformat()
    except (ValueError, OverflowError, OSError):
        pass
    return None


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
            tools.append(ToolResult(name, _row_time(row), _event_times(content)))
    return Turn(message if 8 <= len(message) <= 16384 else "", _row_time(opening), now().isoformat(),
                tuple(reversed(tools)), turn_id)


def _observations(turns):
    # Limit the runtime index so even a busy session fits Hermes' fork prompt cap.
    refs = [(f"T{i}.{j}", (turn, tool)) for i, turn in enumerate(turns, 1)
            for j, tool in enumerate(turn.tools, 1)]
    return dict(refs[-96:])


def _matches_user_quote(message, quote, occurred_at):
    if not occurred_at:
        return quote in message
    offsets = [m.start() for m in _EVENT_TIME.finditer(quote) if m.group() == occurred_at]
    start = message.find(quote)
    while start != -1:
        # Match against the unsliced message so both token boundaries remain visible.
        for offset in offsets:
            token = _EVENT_TIME.match(message, start + offset)
            if token and token.group() == occurred_at:
                return True
        start = message.find(quote, start + 1)
    return False


def _ground(item, turns, observations):
    if item.occurred_at and item.occurred_at not in _event_times(item.evidence):
        return None
    if item.knowledge_source == "user":
        turn = next((t for t in reversed(turns)
                     if _matches_user_quote(t.message, item.evidence, item.occurred_at)), None)
        if turn is None:
            return None
        timestamp, origin = turn.timestamp, "user_message"
        metadata = dict(evidence=item.evidence)
    else:
        ref, _, summary = item.evidence.partition(" ")
        source = observations.get(ref[1:-1])
        if not source or not ref.startswith("[") or not ref.endswith("]") or len(summary.strip()) < 8:
            return None
        turn, tool = source
        if item.occurred_at and item.occurred_at not in tool.dates:
            return None
        timestamp, origin = tool.timestamp, "tool_result"
        metadata = dict(evidence=summary.strip(), evidence_tool=tool.name)
    metadata.update(evidence_turn_id=turn.turn_id, timestamp_source=origin if timestamp else "turn_capture")
    if item.occurred_at:
        metadata["occurred_at"] = item.occurred_at
    return timestamp or turn.captured_at, metadata


def _safe(value, ticket=None):
    text = value.casefold()
    return (value.isprintable() and (not ticket or ticket not in text) and "<memory-context" not in text
            and "</memory-context" not in text
            and redact_sensitive_text(value, force=True, redact_url_credentials=True) == value)


def _origin_project(provider):
    # The provider only fills {project} when a bank/tag template needs it.
    try:
        name = provider._project
        if not name and provider._cwd:
            name = _project_name(_repository_root(provider._cwd))
        if name and len(name) <= 96 and _safe(name) and not any(c in name for c in "/\\,:"):
            return name
    except (OSError, ValueError, RuntimeError):
        pass  # An unreadable worktree isn't a reason to lose the review.
    return ""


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


class _Window:
    """Only evidence and coordination survive provider replacement, never write authority."""

    def __init__(self, state, provider):
        self.scope = (state.bank, state.url, state.mode, state.project, provider._platform,
                      provider._chat_id, provider._thread_id, provider._user_id, provider._agent_identity,
                      provider._agent_workspace, tuple(provider._retain_tags), provider._observation_scopes)
        self.opening = getattr(state, "opening", None)  # (turn_id, message_uid), not a prompt
        self.pending = state.pending
        self.idle = state.idle
        self.retry = False


def _bind_window(state, provider):
    # Under the provider lock. Keep a bounded handoff even if the weakly registered
    # Review has gone away. Never cache the provider, tickets, leases or staged claims.
    previous = _windows.pop(state.key, None)
    window = _Window(state, provider)
    if provider._config.get("learning_retry_on_next_turn") is True:
        if previous is not None and previous.scope == window.scope:
            window = previous
            state.pending, state.idle = window.pending, window.idle
        _windows[state.key] = window
        if len(_windows) > _MAX_WINDOWS:
            _windows.popitem(last=False)
    state.window = window
    return window


def _hook_window(state):
    # Cached legacy providers cannot signal resets. Never share their evidence
    # across Reviews, even when the session ID is unchanged.
    if not hasattr(state, "window"):
        state.window = _Window(state, state.owner())
    return state.window


def attach(provider, *, reset=False):
    mode = (provider._config or {}).get("learning_mode")
    if provider._agent_context != "primary" or not provider._session_id:
        return None
    with _lock:
        key = (str(get_hermes_home()), provider._session_id)
        _sessions.pop(key, None)
        state = _new_review(provider, mode)
        if reset or state is None:
            _windows.pop(key, None)
        if state is not None:
            _bind_window(state, provider)
            _sessions[key] = state
        return state


def _new_review(provider, mode):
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
    return Review(provider, mode, limit)


class Review:
    def __init__(self, provider, mode, limit):
        self.limit = limit
        self.owner = weakref.ref(provider)
        self.key = (str(get_hermes_home()), provider._session_id)
        # Bind provenance to this session, never to a background worker's cwd.
        self.project = _origin_project(provider)
        self.tags = ["source:hermes-learning", f"session:{provider._session_id}"]
        parent = provider._parent_session_id
        if parent and parent != provider._session_id:
            self.tags.append(f"parent:{parent}")
        if self.project:
            self.tags.append(f"project:{self.project}")
        self.bank = provider._bank_id
        self.url = provider._api_url
        self.mode = mode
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

    def strategy_failure(self, *, recheck=False):
        try:
            if self.ready():
                return None
        except Exception:
            logger.warning("Hindsight learning skipped: strategy unavailable")
            return _Result("strategy_unavailable")
        logger.warning("Hindsight learning skipped: missing chunks strategy")
        return _Result("strategy_changed" if recheck else "missing_strategy")

    def retain(self, staged, ctx):
        provider = self.owner()
        # Recheck after inference: a changed strategy could silently re-enable extraction.
        if provider is None:
            return _Result("inactive")
        failure = self.strategy_failure(recheck=True)
        if failure:
            return failure
        items = []
        for claim, timestamp, evidence in staged.values():
            context = claim.context or ("User statement in conversation with Hermes" if claim.knowledge_source == "user"
                                        else f"Hermes verification via {evidence['evidence_tool']}")
            item = provider._build_retain_kwargs(claim.fact, context=context, tags=self.tags, occurred_at=timestamp)
            if self.project:
                item["metadata"]["origin_project"] = self.project
            # The auto-retain counter does not advance in curated mode.
            item["metadata"].pop("turn_index", None)
            item["metadata"].update(source=_STRATEGY, prompt_version=learning_prompt.VERSION,
                                    knowledge_source=claim.knowledge_source, future_value=claim.future_value,
                                    semantic_type=claim.semantic_type, applicability=claim.applicability,
                                    **evidence)
            item["strategy"] = _STRATEGY
            item["document_id"] = f"hermes-learning-{uuid.uuid4().hex}"
            if claim.entities:
                item["entities"] = [{"text": text} for text in dict.fromkeys(claim.entities)]
            items.append(item)
        if not self.active() or not ctx.has_capability("llm.session_fork"):
            return _Result("access_lost")
        # One synchronous batch in this background thread. Never spool/replay ambiguous writes.
        try:
            result = provider._run_hindsight_operation(
                lambda client: client.aretain_batch(bank_id=self.bank, items=items, retain_async=False),
                repeatable=False,
            )
            if (result.success is True and result.bank_id == self.bank and result.var_async is False
                    and result.items_count == len(items)):
                logger.info("Hindsight learning acknowledged: facts=%d", len(items))
                return _Result("saved", len(items), self._notify(ctx, [item["content"] for item in items]))
        except Exception:
            pass  # SDK errors may include submitted text.
        logger.warning("Hindsight learning write unverified; not retrying")
        return _Result("write_unverified", "unknown")

    def _notify(self, ctx, facts):
        # spawn_context_thread preserves the originating conversation binding.
        # Never guess a destination or turn a display failure into a write retry.
        sent = 0
        queued = True
        try:
            for card in _cards(facts, shadow=self.mode == "shadow"):
                if not self.active():
                    return "partial" if sent else "inactive"
                if not ctx.has_capability("conversation.cards"):
                    return "partial" if sent else "missing_grant"
                receipt = ctx.post_card(card)
                if receipt.get("ok") is not True:
                    logger.warning("Hindsight learning notification refused")
                    return "partial" if sent else "refused"
                sent += 1
                queued = queued and receipt.get("status") == "queued"
        except Exception:
            logger.warning("Hindsight learning notification unavailable")
            return "partial" if sent else "unavailable"
        if not sent:
            return "not_requested"
        return "queued" if queued else "accepted"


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
                                        (item.fact, item.context, item.evidence, item.future_value, *item.entities)):
                return denied
            if item.semantic_type == "experience" and item.knowledge_source != "agent_experience":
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
            window = _hook_window(state)
            window.opening = None
            row = conversation_history[-1] if conversation_history else None
            uid = row.get("message_uid") if isinstance(row, dict) else None
            if isinstance(turn_id, str) and turn_id and isinstance(uid, str) and uid:
                window.opening = (turn_id, uid)

    def post_llm_call(*, session_id, user_message, conversation_history=None, turn_id=None,
                      review_signals=None, side_question_token=None, **kwargs):
        flags = review_signals if isinstance(review_signals, dict) else {}
        module = provider_review()
        if module is None:
            return
        with module._lock:
            state = module._sessions.get((str(get_hermes_home()), session_id))
            if not state:
                return
            trigger = _trigger(flags)
            trace = _Trace(session_id, trigger, flags)
            if not state.active():
                return trace.turn(state, "inactive")
            window = _hook_window(state)
            if not window.opening or window.opening[0] != turn_id:
                return trace.turn(state, "unmatched_turn")
            _, uid = window.opening
            window.opening = None
            enabled = flags.get("background_review_enabled")
            if enabled is not True:
                return trace.turn(state, "disabled" if enabled is False else "missing_signals")
            if not ctx.has_capability("llm.session_fork"):
                return trace.turn(state, "missing_grant")
            turn = _turn(user_message, conversation_history, turn_id, uid)
            if turn is not None:
                state.pending.append(turn)
            owner = state.owner()
            if owner is None:
                return trace.turn(state, "inactive")
            retry_enabled = owner._config.get("learning_retry_on_next_turn") is True
            if trigger == "none" and retry_enabled and window.retry:
                if turn is None:
                    return trace.turn(state, "invalid_turn")
                trigger = trace.trigger = "retry"
            if trigger not in ("memory", "skill", "both", "retry"):
                return trace.turn(state, "not_due" if trigger == "none" else "missing_signals")
            if not side_question_token:
                return trace.turn(state, "no_lease")
            if not state.idle.is_set():
                return trace.turn(state, "busy")
            if not any(t.message or t.tools for t in state.pending):
                return trace.turn(state, "no_evidence" if turn is not None else "invalid_turn")
            # The provider may predate a hook reload. Read its resolved session config
            # rather than relying on a new attribute on the provider's Review object.
            timeout = owner._config.get("learning_fork_timeout", 90)
            if isinstance(timeout, str) and re.fullmatch(r"[1-9][0-9]{0,3}", timeout):
                timeout = int(timeout)
            # Hermes treats nonpositive timeouts as unbounded and caps them at 1800s.
            if type(timeout) is not int or not 1 <= timeout <= 1800:
                return trace.turn(state, "invalid_timeout")
            state.idle.clear()
            turns = tuple(state.pending)
            trace.turn(state, "eligible")

        def run():
            ticket = None
            staged = {}
            result = _Result("error")
            try:
                if not state.active():
                    result = _Result("inactive")
                    return
                failure = state.strategy_failure()
                if failure:
                    result = failure
                    return
                if not state.active() or not ctx.has_capability("llm.session_fork"):
                    result = _Result("access_lost")
                    return
                ticket = secrets.token_hex(16)
                observations = _observations(turns)
                with lock:
                    runs[ticket] = state, turns, observations, staged
                prompt = learning_prompt.PROMPT.format(ticket=ticket, max_memories=state.limit)
                prompt += f"\nReview window: last {len(turns)} user turns, oldest first."
                if observations:
                    prompt += ("\nFor agent experience prefix evidence with [Tn.m] from this index "
                               "(turn.result, eligible results in order). Cite only results you can inspect: "
                               + ", ".join(f"{ref}={tool.name}" for ref, (_, tool) in observations.items()))
                else:
                    prompt += "\nNo eligible tool observations in this window."
                handle = ctx.fork_session(side_question_token, prompt, tools=[_TOOL],
                                          max_iterations=state.limit + 1, timeout=timeout)
                if handle is None:
                    result = _Result("refused")
                    return
                trace.event("fork_accepted", tool_observations=len(observations), timeout_s=timeout,
                            deferred=handle.outcome == "deferred")
                if not handle.wait(timeout + 30):
                    result = _Result("timeout")
                    handle.cancel()
                    return
                if handle.outcome != "ok":
                    result = _Result(_fork_failure(handle.outcome))
                    return
                if not state.active() or not ctx.has_capability("llm.session_fork"):
                    result = _Result("access_lost")
                    return
                with lock:
                    runs.pop(ticket, None)
                # Even an empty successful review closes its window. Keep arrivals
                # during inference, including identical messages and deque overflow.
                with module._lock:
                    if not state.active():
                        result = _Result("access_lost")
                        return
                    reviewed = {id(turn) for turn in turns}
                    while state.pending and id(state.pending[0]) in reviewed:
                        state.pending.popleft()
                logger.info("Hindsight learning %s: facts=%d", state.mode, len(staged))
                if state.mode == "shadow":
                    notice = state._notify(ctx, [claim.fact for claim, _, _ in staged.values()])
                    result = _Result("shadow" if staged else "empty", notification=notice)
                elif state.mode == "apply" and staged:
                    result = state.retain(staged, ctx)
                else:
                    result = _Result("empty")
            except Exception:
                logger.warning("Hindsight learning unavailable")
            finally:
                with lock:
                    runs.pop(ticket, None)
                trace.finish(result, len(staged))
                with module._lock:
                    window.retry = retry_enabled and result.outcome in {"cancelled", "superseded", "timeout"}
                    state.idle.set()

        try:
            spawn_context_thread(run, name="hindsight-learning").start()
        except Exception:
            trace.finish(_Result("worker_unavailable"), 0)
            state.idle.set()
            logger.warning("Hindsight learning worker unavailable")

    ctx.register_hook("pre_llm_call", pre_llm_call)
    ctx.register_hook("post_llm_call", post_llm_call)
