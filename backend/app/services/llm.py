"""Configurable LLM provider abstraction with shared RPM pacing, Retry-After, and quota detection."""
import asyncio
import json
import logging
import random
import re
import time
from collections import deque
from dataclasses import dataclass
from email.utils import parsedate_to_datetime

import httpx

logger = logging.getLogger(__name__)


class LLMUnavailableError(RuntimeError):
    """Raised when no LLM provider is configured or the provider fails."""


class LLMRateLimitError(LLMUnavailableError):
    """Raised when temporary rate limits persist after configured retries."""


class LLMQuotaExhaustedError(LLMUnavailableError):
    """Raised when daily or billing quota is exhausted (non-retryable)."""


@dataclass
class LLMConfig:
    provider: str
    api_key: str
    base_url: str
    model: str
    timeout_seconds: float = 90.0
    max_retries: int = 5
    base_backoff_seconds: float = 4.0
    max_backoff_seconds: float = 65.0
    rpm_limit: int = 10


class AsyncLLMRateLimiter:
    """Shared sliding-window RPM rate limiter with minimum spacing between requests."""

    def __init__(self, rpm_limit: int = 10):
        self.rpm_limit = max(0, rpm_limit)
        self._lock = asyncio.Lock()
        self._timestamps: deque[float] = deque()
        self._cooldown_until: float = 0.0

    async def acquire(self) -> None:
        if self.rpm_limit <= 0:
            return
        while True:
            async with self._lock:
                now = time.monotonic()
                if now < self._cooldown_until:
                    wait = self._cooldown_until - now
                else:
                    cutoff = now - 60.0
                    while self._timestamps and self._timestamps[0] < cutoff:
                        self._timestamps.popleft()
                    if len(self._timestamps) < self.rpm_limit:
                        self._timestamps.append(now)
                        return
                    wait = max(0.25, 60.0 - (now - self._timestamps[0]) + 0.1)
            await asyncio.sleep(wait)

    async def set_cooldown(self, seconds: float) -> None:
        if seconds <= 0:
            return
        async with self._lock:
            target = time.monotonic() + seconds
            if target > self._cooldown_until:
                self._cooldown_until = target


def parse_retry_after(headers: httpx.Headers | dict, body_text: str = "") -> float | None:
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw:
        raw_s = str(raw).strip()
        try:
            return max(0.0, float(raw_s))
        except ValueError:
            try:
                dt = parsedate_to_datetime(raw_s)
                return max(0.0, dt.timestamp() - time.time())
            except Exception:
                pass
    # Gemini often includes "Please retry in 34.56s." in the error JSON body
    m = re.search(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)\s*s", body_text, re.IGNORECASE)
    if m:
        return max(0.0, float(m.group(1)))
    return None


def is_daily_quota_exhausted(body_text: str) -> bool:
    low = body_text.lower()
    if any(tok in low for tok in ("perday", "requestsperday", "tokensperday", "insufficient_quota", "billing")):
        return True
    if "limit: 0" in low and "retry in" not in low:
        return True
    return False


class LLMClient:
    def __init__(self, config: LLMConfig):
        self.config = config
        self._rate_limiter = AsyncLLMRateLimiter(rpm_limit=config.rpm_limit)
        self.last_retry_count = 0

    @property
    def is_configured(self) -> bool:
        return self.config.provider != "none" and bool(self.config.api_key)

    def _compute_backoff(self, attempt: int, retry_after: float | None = None) -> float:
        exp = min(self.config.max_backoff_seconds, self.config.base_backoff_seconds * (2 ** attempt))
        jitter = random.uniform(0.2, 1.5)
        delay = exp + jitter
        if retry_after is not None:
            delay = max(delay, min(self.config.max_backoff_seconds, retry_after + random.uniform(0.3, 1.0)))
        return delay

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> str:
        if not self.is_configured:
            raise LLMUnavailableError(
                "LLM provider is not configured. Set LLM_API_KEY (and optionally LLM_BASE_URL / LLM_MODEL) in .env."
            )

        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict = {
            "model": self.config.model,
            "temperature": temperature,
            "max_tokens": max(max_tokens, 1024),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        self.last_retry_count = 0
        async with httpx.AsyncClient(timeout=self.config.timeout_seconds) as client:
            resp: httpx.Response | None = None
            max_attempts = max(1, self.config.max_retries + 1)

            for attempt in range(max_attempts):
                await self._rate_limiter.acquire()
                try:
                    resp = await client.post(url, headers=headers, json=payload)
                except httpx.HTTPError as exc:
                    if attempt < self.config.max_retries:
                        self.last_retry_count += 1
                        delay = self._compute_backoff(attempt)
                        logger.warning("LLM transport error (%s); retrying in %.1fs", exc, delay)
                        await asyncio.sleep(delay)
                        continue
                    raise LLMUnavailableError(f"LLM request failed after retries: {exc}") from exc

                if resp.status_code == 400 and json_mode and "response_format" in payload:
                    payload.pop("response_format", None)
                    await self._rate_limiter.acquire()
                    resp = await client.post(url, headers=headers, json=payload)

                if resp.status_code == 429:
                    body = resp.text[:1500]
                    if is_daily_quota_exhausted(body):
                        logger.error("LLM daily/billing quota exhausted: %s", body[:400])
                        raise LLMQuotaExhaustedError(
                            "LLM daily or billing quota is exhausted. Check your provider plan/quota and try again later."
                        )
                    retry_after = parse_retry_after(resp.headers, body)
                    if attempt < self.config.max_retries:
                        self.last_retry_count += 1
                        delay = self._compute_backoff(attempt, retry_after=retry_after)
                        logger.warning(
                            "LLM HTTP 429 rate limit (attempt %d/%d, retry_after=%s). Waiting %.1fs.",
                            attempt + 1,
                            self.config.max_retries,
                            retry_after,
                            delay,
                        )
                        await self._rate_limiter.set_cooldown(delay)
                        await asyncio.sleep(delay)
                        continue
                    logger.warning("LLM HTTP 429 persisted after %d retries: %s", self.config.max_retries, body[:400])
                    raise LLMRateLimitError(
                        f"LLM rate limit (HTTP 429) persisted after {self.config.max_retries} retries."
                    )

                if resp.status_code in (502, 503, 504):
                    if attempt < self.config.max_retries:
                        self.last_retry_count += 1
                        delay = self._compute_backoff(attempt)
                        logger.warning("LLM HTTP %s; retrying in %.1fs", resp.status_code, delay)
                        await asyncio.sleep(delay)
                        continue

                break

            assert resp is not None
            if resp.status_code >= 400:
                logger.warning("LLM API error %s: %s", resp.status_code, resp.text[:400])
                raise LLMUnavailableError(f"LLM provider returned HTTP {resp.status_code}")

            data = resp.json()
            try:
                content = data["choices"][0]["message"]["content"]
                if not content:
                    raise LLMUnavailableError("LLM returned empty content.")
                return content
            except (KeyError, IndexError, TypeError) as exc:
                raise LLMUnavailableError(f"Unexpected LLM response structure: {exc}") from exc

    async def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> dict:
        raw = await self.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )
        try:
            return parse_json_response(raw)
        except LLMUnavailableError:
            retry_raw = await self.complete(
                system_prompt=system_prompt + "\n\nCRITICAL: Output ONLY a valid JSON object. No markdown or prose.",
                user_prompt=user_prompt,
                temperature=0.0,
                max_tokens=max(max_tokens, 2560),
                json_mode=True,
            )
            return parse_json_response(retry_raw)


def parse_json_response(raw: str) -> dict:
    cleaned = raw.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
        return {"items": parsed}
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                pass
        raise LLMUnavailableError("LLM returned non-JSON output when structured JSON was required.")
