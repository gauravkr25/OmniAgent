"""Multi-provider LLM abstraction with RPM pacing, Retry-After, quota detection, and automatic failover."""
import asyncio
import json
import logging
import random
import re
import time
from collections import deque
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime

import httpx

logger = logging.getLogger(__name__)


class LLMUnavailableError(RuntimeError):
    """Raised when no LLM provider is configured or a transient provider failure persists."""


class LLMAuthError(LLMUnavailableError):
    """Raised on permanent auth/configuration/request errors (401/403/400/404); never triggers failover."""


class LLMRateLimitError(LLMUnavailableError):
    """Raised when temporary rate limits persist after configured retries."""


class LLMQuotaExhaustedError(LLMUnavailableError):
    """Raised when daily or billing quota is exhausted (non-retryable on that provider)."""


@dataclass
class LLMConfig:
    provider: str
    api_key: str
    base_url: str
    model: str
    name: str = ""
    timeout_seconds: float = 90.0
    max_retries: int = 3
    base_backoff_seconds: float = 3.0
    max_backoff_seconds: float = 45.0
    rpm_limit: int = 10

    def __post_init__(self):
        if not self.name:
            self.name = self.provider


class AsyncLLMRateLimiter:
    """Shared sliding-window RPM rate limiter with cooldown support."""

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
        jitter = random.uniform(0.2, 1.2)
        delay = exp + jitter
        if retry_after is not None:
            delay = max(delay, min(self.config.max_backoff_seconds, retry_after + random.uniform(0.2, 0.8)))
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
                f"LLM provider '{self.config.name}' is not configured."
            )

        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        if "openrouter.ai" in self.config.base_url.lower():
            headers["HTTP-Referer"] = "https://omniagent.local"
            headers["X-Title"] = "OmniAgent"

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
                        logger.warning("[%s] transport error (%s); retrying in %.1fs", self.config.name, exc, delay)
                        await asyncio.sleep(delay)
                        continue
                    raise LLMUnavailableError(f"[{self.config.name}] request failed after retries: {exc}") from exc

                if resp.status_code == 400 and json_mode and "response_format" in payload:
                    payload.pop("response_format", None)
                    await self._rate_limiter.acquire()
                    resp = await client.post(url, headers=headers, json=payload)

                if resp.status_code in (401, 403):
                    raise LLMAuthError(
                        f"[{self.config.name}] authentication failed (HTTP {resp.status_code}). Verify API key configuration."
                    )

                if resp.status_code in (400, 404, 422):
                    raise LLMAuthError(
                        f"[{self.config.name}] permanent request/model error (HTTP {resp.status_code}). Check model '{self.config.model}' and request parameters."
                    )

                if resp.status_code == 429:
                    body = resp.text[:1500]
                    if is_daily_quota_exhausted(body):
                        logger.warning("[%s] daily/billing quota exhausted", self.config.name)
                        raise LLMQuotaExhaustedError(
                            f"[{self.config.name}] daily or billing quota is exhausted."
                        )
                    retry_after = parse_retry_after(resp.headers, body)
                    if attempt < self.config.max_retries:
                        self.last_retry_count += 1
                        delay = self._compute_backoff(attempt, retry_after=retry_after)
                        logger.warning(
                            "[%s] HTTP 429 rate limit (attempt %d/%d, retry_after=%s). Waiting %.1fs.",
                            self.config.name,
                            attempt + 1,
                            self.config.max_retries,
                            retry_after,
                            delay,
                        )
                        await self._rate_limiter.set_cooldown(delay)
                        await asyncio.sleep(delay)
                        continue
                    raise LLMRateLimitError(
                        f"[{self.config.name}] rate limit (HTTP 429) persisted after {self.config.max_retries} retries."
                    )

                if resp.status_code in (500, 502, 503, 504):
                    if attempt < self.config.max_retries:
                        self.last_retry_count += 1
                        delay = self._compute_backoff(attempt)
                        logger.warning("[%s] HTTP %s; retrying in %.1fs", self.config.name, resp.status_code, delay)
                        await asyncio.sleep(delay)
                        continue
                    raise LLMUnavailableError(f"[{self.config.name}] returned HTTP {resp.status_code} after retries.")

                break

            assert resp is not None
            if resp.status_code >= 400:
                raise LLMUnavailableError(f"[{self.config.name}] returned HTTP {resp.status_code}")

            data = resp.json()
            try:
                content = data["choices"][0]["message"]["content"]
                if not content:
                    raise LLMUnavailableError(f"[{self.config.name}] returned empty content.")
                return content
            except (KeyError, IndexError, TypeError) as exc:
                raise LLMUnavailableError(f"[{self.config.name}] unexpected response structure: {exc}") from exc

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


@dataclass
class ProviderStats:
    requests: int = 0
    successes: int = 0
    rate_limits: int = 0
    quota_exhausted: int = 0
    failures: int = 0
    last_error: str | None = None


class LLMProviderManager:
    """Centralized multi-provider manager with priority-ordered automatic failover."""

    def __init__(self, clients: list[LLMClient]):
        self.clients = [c for c in clients if c.is_configured]
        self.stats: dict[str, ProviderStats] = {c.config.name: ProviderStats() for c in self.clients}
        self.last_provider: str | None = None
        self.last_model: str | None = None
        self.last_fallback_from: str | None = None
        self.last_retry_count: int = 0

    @classmethod
    def from_settings(cls, s) -> "LLMProviderManager":
        if getattr(s, "llm_provider", "openai") == "none":
            return cls([])

        candidates: dict[str, LLMClient] = {}
        # If GEMINI_API_KEY is unset but legacy LLM_API_KEY points to Google Gemini, treat it as Gemini
        gemini_key = s.gemini_api_key or (
            s.llm_api_key if "generativelanguage.googleapis.com" in (s.llm_base_url or "") else ""
        )
        gemini_url = s.gemini_base_url if s.gemini_api_key else (
            s.llm_base_url if gemini_key else s.gemini_base_url
        )
        gemini_model = s.gemini_model if s.gemini_api_key else (
            s.llm_model if gemini_key else s.gemini_model
        )

        if gemini_key:
            candidates["gemini"] = LLMClient(
                LLMConfig(
                    provider="openai",
                    name="gemini",
                    api_key=gemini_key,
                    base_url=gemini_url,
                    model=gemini_model,
                    timeout_seconds=s.llm_timeout_seconds,
                    max_retries=s.llm_max_retries,
                    base_backoff_seconds=s.llm_base_backoff_seconds,
                    max_backoff_seconds=s.llm_max_backoff_seconds,
                    rpm_limit=s.llm_rpm_limit,
                )
            )
        if s.groq_api_key:
            candidates["groq"] = LLMClient(
                LLMConfig(
                    provider="openai",
                    name="groq",
                    api_key=s.groq_api_key,
                    base_url=s.groq_base_url,
                    model=s.groq_model,
                    timeout_seconds=s.llm_timeout_seconds,
                    max_retries=s.llm_max_retries,
                    base_backoff_seconds=s.llm_base_backoff_seconds,
                    max_backoff_seconds=s.llm_max_backoff_seconds,
                    rpm_limit=s.llm_rpm_limit,
                )
            )
        if s.openrouter_api_key:
            candidates["openrouter"] = LLMClient(
                LLMConfig(
                    provider="openai",
                    name="openrouter",
                    api_key=s.openrouter_api_key,
                    base_url=s.openrouter_base_url,
                    model=s.openrouter_model,
                    timeout_seconds=s.llm_timeout_seconds,
                    max_retries=s.llm_max_retries,
                    base_backoff_seconds=s.llm_base_backoff_seconds,
                    max_backoff_seconds=s.llm_max_backoff_seconds,
                    rpm_limit=s.llm_rpm_limit,
                )
            )

        ordered: list[LLMClient] = []
        for name in [p.strip().lower() for p in (s.llm_provider_priority or "").split(",") if p.strip()]:
            if name in candidates:
                ordered.append(candidates.pop(name))
        ordered.extend(candidates.values())

        # Legacy generic OpenAI-compatible fallback if none of the 3 named providers matched
        if not ordered and s.llm_api_key:
            ordered.append(
                LLMClient(
                    LLMConfig(
                        provider=s.llm_provider,
                        name="openai_compatible",
                        api_key=s.llm_api_key,
                        base_url=s.llm_base_url,
                        model=s.llm_model,
                        timeout_seconds=s.llm_timeout_seconds,
                        max_retries=s.llm_max_retries,
                        base_backoff_seconds=s.llm_base_backoff_seconds,
                        max_backoff_seconds=s.llm_max_backoff_seconds,
                        rpm_limit=s.llm_rpm_limit,
                    )
                )
            )
        return cls(ordered)

    @property
    def is_configured(self) -> bool:
        return len(self.clients) > 0

    def configured_providers(self) -> list[dict[str, str]]:
        return [{"name": c.config.name, "model": c.config.model} for c in self.clients]

    def get_stats(self) -> dict[str, dict]:
        return {
            name: {
                "requests": st.requests,
                "successes": st.successes,
                "rate_limits": st.rate_limits,
                "quota_exhausted": st.quota_exhausted,
                "failures": st.failures,
                "last_error": st.last_error,
            }
            for name, st in self.stats.items()
        }

    def last_execution_meta(self) -> dict:
        return {
            "provider": self.last_provider,
            "model": self.last_model,
            "fallback_from": self.last_fallback_from,
            "retries": self.last_retry_count,
        }

    async def _run_with_failover(self, call_fn) -> object:
        if not self.clients:
            raise LLMUnavailableError(
                "No LLM provider is configured. Set GEMINI_API_KEY, GROQ_API_KEY, or OPENROUTER_API_KEY in .env."
            )

        errors: list[tuple[str, Exception]] = []
        first_failed_name: str | None = None

        for idx, client in enumerate(self.clients):
            name = client.config.name
            st = self.stats.setdefault(name, ProviderStats())
            st.requests += 1
            try:
                result = await call_fn(client)
                st.successes += 1
                self.last_provider = name
                self.last_model = client.config.model
                self.last_fallback_from = first_failed_name if idx > 0 else None
                self.last_retry_count = client.last_retry_count
                return result
            except LLMAuthError as exc:
                st.failures += 1
                st.last_error = str(exc)
                # Permanent auth/config error: do NOT fail over
                raise
            except LLMQuotaExhaustedError as exc:
                st.quota_exhausted += 1
                st.last_error = str(exc)
                if first_failed_name is None:
                    first_failed_name = name
                errors.append((name, exc))
                logger.warning("Provider '%s' quota exhausted; failing over if backup available.", name)
            except LLMRateLimitError as exc:
                st.rate_limits += 1
                st.last_error = str(exc)
                if first_failed_name is None:
                    first_failed_name = name
                errors.append((name, exc))
                logger.warning("Provider '%s' rate-limited; failing over if backup available.", name)
            except LLMUnavailableError as exc:
                st.failures += 1
                st.last_error = str(exc)
                if first_failed_name is None:
                    first_failed_name = name
                errors.append((name, exc))
                logger.warning("Provider '%s' unavailable (%s); failing over if backup available.", name, exc)

        summary = "; ".join(f"{n}: {e}" for n, e in errors)
        if all(isinstance(e, LLMQuotaExhaustedError) for _, e in errors):
            raise LLMQuotaExhaustedError(f"All configured LLM providers exhausted quota ({summary})")
        if any(isinstance(e, LLMRateLimitError) for _, e in errors):
            raise LLMRateLimitError(f"All configured LLM providers failed ({summary})")
        raise LLMUnavailableError(f"All configured LLM providers failed ({summary})")

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> str:
        return await self._run_with_failover(
            lambda c: c.complete(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
            )
        )

    async def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> dict:
        return await self._run_with_failover(
            lambda c: c.complete_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        )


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
