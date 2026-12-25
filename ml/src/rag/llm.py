"""Pluggable LLM provider supporting Gemini, OpenAI-compatible APIs, and grounded local synthesis."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    estimated_cost_usd: float


def _approx_tokens(text: str) -> int:
    return max(1, len(text.split()) * 4 // 3)


def _estimate_cost(provider: str, prompt_toks: int, comp_toks: int) -> float:
    # Conservative approximate public pricing per 1M tokens (0 for local/extractive)
    rates = {
        "gemini": (0.15, 0.60),
        "openai": (0.15, 0.60),
        "groq": (0.05, 0.10),
        "extractive_local": (0.0, 0.0),
    }
    in_r, out_r = rates.get(provider, (0.0, 0.0))
    return round((prompt_toks * in_r + comp_toks * out_r) / 1_000_000.0, 6)


def _extractive_grounded_answer(query: str, sources: list[dict[str, Any]]) -> str:
    """Zero-hallucination deterministic synthesis strictly from retrieved policy chunks."""
    if not sources:
        return (
            "I could not find sufficient evidence in the indexed financial policy documents "
            "to answer this question reliably. Please upload the relevant policy or refine your query."
        )
    q_terms = {t for t in re.findall(r"[a-z0-9]{3,}", query.lower())}
    bullet_lines: list[str] = []
    for idx, src in enumerate(sources[:4], start=1):
        lines = [ln.strip() for ln in src["content"].splitlines() if ln.strip() and not ln.strip().startswith("#")]
        # Pick the 1–2 sentences/bullets with highest term overlap to the query
        scored = sorted(
            lines,
            key=lambda ln: sum(1 for t in q_terms if t in ln.lower()),
            reverse=True,
        )
        best_excerpt = " ".join(scored[:2]).strip()
        if not best_excerpt:
            best_excerpt = src["content"][:240].strip()
        bullet_lines.append(
            f"- {best_excerpt} **[{idx}]** *(Source: {src['title']} — {src['section_title']}, p.{src['page_number']})*"
        )
    return (
        "Based on the indexed FinGuard AI policy documents, here are the most relevant findings:\n\n"
        + "\n".join(bullet_lines)
        + "\n\n*Mode: `extractive_local` (set `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `GROQ_API_KEY` in `.env` for generative LLM synthesis).* "
    )


class LLMClient:
    """Unified interface for Gemini, OpenAI/Groq REST, and offline extractive fallback."""

    def __init__(self, provider: str | None = None, model: str | None = None) -> None:
        self.provider = (provider or os.getenv("LLM_PROVIDER", "auto")).lower()
        self.gemini_key = os.getenv("GEMINI_API_KEY", "")
        self.openai_key = os.getenv("OPENAI_API_KEY", "")
        self.groq_key = os.getenv("GROQ_API_KEY", "")
        self.model = model or os.getenv("LLM_MODEL", "")
        self._resolve_provider()

    def _resolve_provider(self) -> None:
        def _valid_key(k: str) -> bool:
            return bool(k) and not k.startswith("your_")

        if self.provider == "auto":
            if _valid_key(self.gemini_key):
                self.provider = "gemini"
                self.model = self.model or "gemini-2.5-flash"
            elif _valid_key(self.openai_key):
                self.provider = "openai"
                self.model = self.model or "gpt-4o-mini"
            elif _valid_key(self.groq_key):
                self.provider = "groq"
                self.model = self.model or "llama-3.1-8b-instant"
            else:
                self.provider = "extractive_local"
                self.model = "grounded-excerpt-v1"
        elif self.provider == "gemini" and not _valid_key(self.gemini_key):
            self.provider, self.model = "extractive_local", "grounded-excerpt-v1"
        elif self.provider == "openai" and not _valid_key(self.openai_key):
            self.provider, self.model = "extractive_local", "grounded-excerpt-v1"
        elif self.provider == "groq" and not _valid_key(self.groq_key):
            self.provider, self.model = "extractive_local", "grounded-excerpt-v1"

    def _call_gemini(self, prompt: str) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        payload = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.1}}
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(url, params={"key": self.gemini_key}, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return str(data["candidates"][0]["content"]["parts"][0]["text"])

    def _call_openai_compat(self, system_prompt: str, user_prompt: str, base_url: str, api_key: str) -> str:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": self.model,
                    "temperature": 0.1,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
            )
            resp.raise_for_status()
            data = resp.json()
        return str(data["choices"][0]["message"]["content"])

    def generate(
        self,
        *,
        query: str,
        system_prompt: str,
        user_prompt: str,
        sources: list[dict[str, Any]],
    ) -> LLMResult:
        t0 = time.perf_counter()
        active_provider = self.provider
        try:
            if active_provider == "gemini":
                text = self._call_gemini(f"{system_prompt}\n\n{user_prompt}")
            elif active_provider == "openai":
                text = self._call_openai_compat(system_prompt, user_prompt, "https://api.openai.com/v1", self.openai_key)
            elif active_provider == "groq":
                text = self._call_openai_compat(system_prompt, user_prompt, "https://api.groq.com/openai/v1", self.groq_key)
            else:
                text = _extractive_grounded_answer(query, sources)
        except Exception:
            active_provider = "extractive_local"
            text = _extractive_grounded_answer(query, sources)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        p_toks = _approx_tokens(system_prompt + " " + user_prompt)
        c_toks = _approx_tokens(text)
        return LLMResult(
            text=text,
            provider=active_provider,
            model=self.model if active_provider != "extractive_local" else "grounded-excerpt-v1",
            prompt_tokens=p_toks,
            completion_tokens=c_toks,
            latency_ms=latency_ms,
            estimated_cost_usd=_estimate_cost(active_provider, p_toks, c_toks),
        )

    def stream_tokens(self, text: str, chunk_words: int = 4) -> Iterator[str]:
        """Yield token chunks smoothly for SSE / WebSocket streaming UIs."""
        words = text.split(" ")
        for i in range(0, len(words), chunk_words):
            suffix = " " if i + chunk_words < len(words) else ""
            yield " ".join(words[i : i + chunk_words]) + suffix
