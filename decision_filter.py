"""Optional second-stage recall scoring through a profile's System One endpoint."""

import logging
from collections import Counter
from datetime import date, datetime, timezone
from threading import Lock
from urllib.parse import urlsplit

from .settings import _local_date

logger = logging.getLogger(__name__)
_TIMEOUT = 1.5
_TASK = "Showing this memory to someone answering the question would help them, rather than distract them."


def _document(hit):
    timestamp = getattr(hit, "occurred_start", None) or getattr(hit, "mentioned_at", None)
    day = _local_date(timestamp, timezone.utc)
    if not day:
        return hit.text
    return f"[Date: {date.fromisoformat(day):%B %d, %Y} ({day})] {hit.text}"


async def _scores(query, hits, url, key):
    import aiohttp

    questions = {
        f"m{i}": {"type": "noul", "instructions": {"task": _TASK, "memory": _document(hit)}}
        for i, hit in enumerate(hits)
    }
    payload = {
        "model": "spark-decide",
        "state": f"Current date: {datetime.now(timezone.utc).date()}\n\nQuestion: {query}",
        "questions": questions,
    }
    async with aiohttp.ClientSession(trust_env=False, timeout=aiohttp.ClientTimeout(total=_TIMEOUT)) as session:
        async with session.post(
            url, json=payload, headers={"Authorization": f"Bearer {key}"}, allow_redirects=False
        ) as response:
            if response.status != 200 or not response.headers.get("x-hindsight-decision-model"):
                raise ValueError("Unexpected decision response")
            answers = (await response.json())["answers"]
    if not isinstance(answers, dict) or answers.keys() != questions.keys():
        raise ValueError("Mismatched decision batch")
    scores = [answers[k]["noul"] for k in questions]
    if not all(type(score) in (int, float) and 0 <= score <= 1 for score in scores):
        raise ValueError("Invalid decision score")
    return scores


class DecisionFilter:
    def __init__(self, threshold):
        self._lock = Lock()
        self._counts = Counter(successes=0, fallbacks=0, skipped_empty=0, candidates=0, kept=0, removed=0)
        self.threshold = None
        if threshold in (None, ""):
            return
        try:
            value = float(threshold)
            if not isinstance(threshold, bool) and 0 <= value <= 1:
                self.threshold = value
                return
        except (TypeError, ValueError, OverflowError):
            pass
        logger.warning("Invalid recall_decision_threshold; decision filtering disabled")

    def snapshot(self):
        with self._lock:
            return dict(self._counts)

    def apply(self, query, hits, run_sync):
        if self.threshold is None:
            return hits
        if not hits:
            with self._lock:
                self._counts["skipped_empty"] += 1
            return hits

        try:
            # Resolve in the caller's profile, not in the shared event loop.
            from agent.secret_scope import get_secret

            # Only trust the profile, never a project or recall argument, to route the key.
            url = get_secret("HINDSIGHT_DECISION_URL", "") or ""
            parsed = urlsplit(url)
            if (
                parsed.scheme != "https" or not parsed.hostname or parsed.port == 0
                or parsed.username is not None or parsed.query or parsed.fragment
                or "\\" in url or any(c.isspace() or not c.isprintable() for c in url)
            ):
                raise ValueError("Missing or invalid decision endpoint")
            key = get_secret("SPARK_ALL_API_KEY", "")
            if not key:
                raise ValueError("Missing decision credential")
            scores = run_sync(_scores(query, hits, url, key), timeout=_TIMEOUT + 0.25)
            ranked = sorted(zip(scores, hits, strict=True), key=lambda pair: pair[0], reverse=True)
            kept = [hit for score, hit in ranked if score >= self.threshold]
            outcome = "successes"
        except Exception:
            # Never log the exception: HTTP errors may contain private data.
            kept = hits
            outcome = "fallbacks"

        with self._lock:
            self._counts[outcome] += 1
            self._counts.update(candidates=len(hits), kept=len(kept), removed=len(hits) - len(kept))
            warn = outcome == "fallbacks" and self._counts[outcome] == 1
        if warn:
            logger.warning("Recall decision filter unavailable; returning first-pass results")
        logger.debug("Recall decision %s: kept %d of %d", outcome, len(kept), len(hits))
        return kept
