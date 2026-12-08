from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import replace

from .evaluation import FactorResult
from .factors import FactorSpec, build_candidate_catalog


class DeterministicProposalStrategy:
    """Explore the safe factor template space with feedback-guided ordering."""

    def __init__(
        self,
        windows: tuple[int, ...] = (3, 5, 10, 20, 40),
        include_neutralized: bool = False,
    ) -> None:
        self.catalog = build_candidate_catalog(windows, include_neutralized=include_neutralized)
        self.by_signature = {spec.signature: spec for spec in self.catalog}
        self.by_family: dict[str, list[FactorSpec]] = defaultdict(list)
        for spec in self.catalog:
            mode = "neu" if spec.neutralized else "raw"
            self.by_family[f"{spec.family}:{mode}"].append(spec)

    def propose(self, batch_size: int, history: list[FactorResult]) -> list[FactorSpec]:
        tried = {item.spec.signature for item in history}
        available = [spec for spec in self.catalog if spec.signature not in tried]
        if not available:
            return []

        family_best: dict[str, FactorResult] = {}
        for item in history:
            mode = "neu" if item.spec.neutralized else "raw"
            best = family_best.get(f"{item.spec.family}:{mode}")
            if best is None or item.score > best.score:
                family_best[f"{item.spec.family}:{mode}"] = item

        def family_priority(family: str) -> float:
            if family not in family_best:
                return -10.0
            return family_best[family].score

        ordered_families = sorted(
            self.by_family,
            key=lambda family: (family_priority(family), family),
            reverse=True,
        )

        selected: list[FactorSpec] = []
        selected_signatures: set[str] = set()
        used_family_count: dict[str, int] = defaultdict(int)
        for _ in range(batch_size):
            candidates: list[tuple[FactorSpec, float]] = []
            for family in ordered_families:
                family_available = [
                    spec
                    for spec in self.by_family[family]
                    if spec.signature not in tried and spec.signature not in selected_signatures
                ]
                if not family_available:
                    continue
                best_window = family_best[family].spec.window if family in family_best else 10
                family_available.sort(key=lambda spec: (abs(spec.window - best_window), spec.window))
                spec = family_available[0]
                candidates.append((spec, family_priority(family) - 0.15 * used_family_count[family]))
            if not candidates:
                break
            chosen = max(candidates, key=lambda pair: (pair[1], pair[0].name))[0]
            selected.append(chosen)
            selected_signatures.add(chosen.signature)
            chosen_group = chosen.family + (":neu" if chosen.neutralized else ":raw")
            used_family_count[chosen_group] += 1

        return selected




def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].lstrip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("LLM response does not contain a JSON object.")
    return json.loads(text[start : end + 1])


class LLMProposalStrategy(DeterministicProposalStrategy):
    """Optional LLM-backed proposal strategy with deterministic fallback."""

    def __init__(
        self,
        model: str,
        api_base: str,
        api_key: str,
        api_style: str = "chat_completions",
        windows: tuple[int, ...] = (3, 5, 10, 20, 40),
        include_neutralized: bool = False,
        timeout: int = 60,
    ) -> None:
        super().__init__(windows=windows, include_neutralized=include_neutralized)
        self.model = model
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.api_style = api_style
        self.timeout = timeout

    def _request_candidates(self, batch_size: int, history: list[FactorResult]) -> list[FactorSpec]:
        top = sorted(history, key=lambda item: item.score, reverse=True)[:12]
        summaries = [
            {
                "family": item.spec.family,
                "window": item.spec.window,
                "train_ic": round(item.train.ic_mean, 4) if item.train.ic_mean == item.train.ic_mean else None,
                "valid_ic": round(item.valid.ic_mean, 4) if item.valid.ic_mean == item.valid.ic_mean else None,
                "score": round(item.score, 4),
                "accepted": item.accepted,
            }
            for item in top
        ]
        families = sorted({spec.family for spec in self.catalog})
        variants = ["raw", "neutralized"]
        prompt = (
            "You are a quantitative factor research agent. Choose the next factor candidates. "
            "Return strict JSON only with key candidates, where each item has family, window, "
            "neutralized (boolean), and rationale. "
            f"Allowed families: {families}. Allowed windows: {sorted({s.window for s in self.catalog})}. "
            f"Allowed variants: {variants}. "
            f"Choose at most {batch_size} candidates. Avoid duplicate family/window/variant combinations. "
            f"Previous experiment summary: {json.dumps(summaries, ensure_ascii=False)}"
        )

        if self.api_style == "responses":
            payload = {"model": self.model, "input": prompt}
            url = f"{self.api_base}/responses"
        else:
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "Return only valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.7,
            }
            url = f"{self.api_base}/chat/completions"

        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))

        if self.api_style == "responses":
            content = body["output"][0]["content"][0]["text"]
        else:
            content = body["choices"][0]["message"]["content"]
        parsed = _extract_json(str(content))
        result: list[FactorSpec] = []
        for item in parsed.get("candidates", []):
            family = str(item.get("family", ""))
            try:
                window = int(item.get("window"))
            except (TypeError, ValueError):
                continue
            neutralized = bool(item.get("neutralized", False))
            mode = "neutralized" if neutralized else "raw"
            spec = self.by_signature.get(f"{family}:{window}:{mode}")
            if spec is None:
                continue
            rationale = str(item.get("rationale") or spec.rationale)
            result.append(replace(spec, rationale=rationale))
        return result

    def propose(self, batch_size: int, history: list[FactorResult]) -> list[FactorSpec]:
        tried = {item.spec.signature for item in history}
        selected: list[FactorSpec] = []
        try:
            for spec in self._request_candidates(batch_size, history):
                if spec.signature in tried or any(s.signature == spec.signature for s in selected):
                    continue
                selected.append(spec)
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
            print(f"[warning] LLM proposal failed, using deterministic fallback: {exc}")

        if len(selected) < batch_size:
            for spec in super().propose(batch_size * 2, history):
                if spec.signature in tried or any(s.signature == spec.signature for s in selected):
                    continue
                selected.append(spec)
                if len(selected) >= batch_size:
                    break
        return selected[:batch_size]


def create_llm_strategy(
    model: str | None = None,
    provider: str = "auto",
    api_base: str | None = None,
    api_key: str | None = None,
    include_neutralized: bool = False,
) -> LLMProposalStrategy | None:
    """Create an OpenAI-compatible proposer, including native DeepSeek support.

    Environment precedence:
    - generic overrides: RDAGENT_WIN_API_KEY, RDAGENT_WIN_API_BASE, RDAGENT_WIN_MODEL
    - DeepSeek: DEEPSEEK_API_KEY
    - OpenAI-compatible: OPENAI_API_KEY, OPENAI_API_BASE, CHAT_MODEL
    """
    provider = provider.lower().strip()
    if provider not in {"auto", "openai", "deepseek"}:
        raise ValueError(f"Unsupported LLM provider: {provider}")

    supplied_key = api_key.strip() if api_key else None
    deepseek_key = supplied_key or os.environ.get("DEEPSEEK_API_KEY")
    generic_key = supplied_key or os.environ.get("RDAGENT_WIN_API_KEY") or os.environ.get("OPENAI_API_KEY")

    if provider == "deepseek" or (provider == "auto" and deepseek_key and not generic_key):
        api_key = deepseek_key or generic_key
        if not api_key:
            return None
        api_base = api_base or os.environ.get("RDAGENT_WIN_API_BASE") or "https://api.deepseek.com/v1"
        model = model or os.environ.get("RDAGENT_WIN_MODEL") or "deepseek-chat"
        return LLMProposalStrategy(
            model=model,
            api_base=api_base,
            api_key=api_key,
            include_neutralized=include_neutralized,
        )

    api_key = generic_key
    if not api_key:
        return None
    api_base = api_base or os.environ.get("RDAGENT_WIN_API_BASE") or os.environ.get(
        "OPENAI_API_BASE", "https://api.openai.com/v1"
    )
    model = model or os.environ.get("RDAGENT_WIN_MODEL") or os.environ.get("CHAT_MODEL", "gpt-4o-mini")
    return LLMProposalStrategy(
        model=model,
        api_base=api_base,
        api_key=api_key,
        include_neutralized=include_neutralized,
    )
