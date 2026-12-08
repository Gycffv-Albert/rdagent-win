from __future__ import annotations

import ast
import json
import os
import random
import urllib.error
import urllib.request
from dataclasses import dataclass

import pandas as pd


from .dsl import (
    FUNCTION_ARITY,
    MUTABLE_CROSS_SECTION,
    MUTABLE_TIME_BINARY,
    MUTABLE_TIME_UNARY,
    MUTABLE_WINDOWS,
    VARIABLE_NAMES,
    canonicalize_expression,
    expression_hash,
    parse_expression,
)
from .evaluation import FactorResult
from .factors import FactorSpec


SEED_EXPRESSIONS = [
    "-1 * ts_rank(volume / ts_mean(volume, 40), 5)",
    "-1 * ts_std(ret, 10)",
    "-1 * ts_mean((high - low) / close, 3)",
    "-1 * ts_mean(close / ts_mean(close, 10) - 1, 5)",
    "-1 * ts_corr(ret, delta(volume, 1) / shift(volume, 1), 10)",
    "-1 * ts_mean(turnover, 10)",
    "-1 * ts_std(turnover, 10)",
    "cs_rank(-1 * amount / ts_mean(amount, 20))",
    "neutralize(-1 * ts_std(ret, 20))",
    "-1 * ts_rank(amount, 20)",
    "-1 * ts_mean((close - low) / (high - low), 5)",
    "-1 * ts_mean(open / shift(close, 1) - 1, 5)",
    "-1 * log(pb)",
    "cs_rank(-pb)",
    "-(pb / ts_mean(pb, 20) - 1)",
    "-1 * (pb / shift(pb, 20) - 1)",
]
VARIABLE_MUTATIONS = tuple(sorted(VARIABLE_NAMES))


class ExpressionMutator:
    def __init__(self, seed: int = 2026, include_neutralized: bool = False) -> None:
        self.rng = random.Random(seed)
        self.include_neutralized = include_neutralized

    def mutate(self, expression: str) -> str:
        tree = parse_expression(expression)
        transformer = self._transformer()
        mutated = transformer.visit(tree)
        ast.fix_missing_locations(mutated)
        return ast.unparse(mutated)

    def _transformer(self) -> ast.NodeTransformer:
        rng = self.rng
        include_neutralized = self.include_neutralized

        class Transformer(ast.NodeTransformer):
            def visit_Constant(self, node: ast.Constant) -> ast.AST:  # noqa: N802
                if isinstance(node.value, int) and rng.random() < 0.55:
                    return ast.copy_location(ast.Constant(value=rng.choice(MUTABLE_WINDOWS)), node)
                return node

            def visit_Name(self, node: ast.Name) -> ast.AST:  # noqa: N802
                if node.id in VARIABLE_NAMES and rng.random() < 0.35:
                    alternatives = [v for v in VARIABLE_MUTATIONS if v != node.id]
                    return ast.copy_location(ast.Name(id=rng.choice(alternatives), ctx=node.ctx), node)
                return node

            def visit_Call(self, node: ast.Call) -> ast.AST:  # noqa: N802
                self.generic_visit(node)
                if not isinstance(node.func, ast.Name):
                    return node
                name = node.func.id
                replacements: list[str] = []
                if name in MUTABLE_TIME_UNARY:
                    replacements = sorted(MUTABLE_TIME_UNARY - {name})
                elif name in MUTABLE_TIME_BINARY:
                    replacements = sorted(MUTABLE_TIME_BINARY - {name})
                elif name in MUTABLE_CROSS_SECTION:
                    replacements = sorted(MUTABLE_CROSS_SECTION - {name})
                if replacements and rng.random() < 0.45:
                    return ast.copy_location(ast.Call(func=ast.Name(id=rng.choice(replacements), ctx=ast.Load()), args=node.args, keywords=[]), node)
                return node

        return Transformer()

    def wrap(self, expression: str) -> str:
        wrappers = ["cs_rank", "cs_zscore", "ts_mean", "ts_std", "ts_rank"]
        if self.include_neutralized:
            wrappers.append("neutralize")
        wrapper = self.rng.choice(wrappers)
        if wrapper == "neutralize":
            return f"neutralize({expression})"
        if wrapper in {"cs_rank", "cs_zscore"}:
            return f"{wrapper}({expression})"
        return f"{wrapper}({expression}, {self.rng.choice(MUTABLE_WINDOWS)})"

    def combine(self, left: str, right: str) -> str:
        return f"({left}) {self.rng.choice(['+', '-', '*'])} ({right})"


def infer_window(expression: str) -> int:
    tree = parse_expression(expression)
    values = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, int)]
    values = [value for value in values if value in MUTABLE_WINDOWS]
    return max(values, default=0)

class MutationProposalStrategy:
    """Generate an open-ended stream of safe DSL factors through mutation and crossover."""

    def __init__(
        self,
        seed: int = 2026,
        include_neutralized: bool = False,
    ) -> None:
        self.mutator = ExpressionMutator(seed=seed, include_neutralized=include_neutralized)
        self.counter = 0
        self.seen_hashes: set[str] = set()

    def _make_spec(self, expression: str, rationale: str) -> FactorSpec:
        canonical = canonicalize_expression(expression)
        self.counter += 1
        neutralized = "neutralize(" in canonical
        return FactorSpec(
            family="dsl",
            window=infer_window(canonical),
            name=f"dsl_{self.counter:04d}",
            formula=canonical,
            rationale=rationale,
            complexity=max(1, len(canonical) // 35),
            neutralized=neutralized,
        )

    def _add_candidate(self, source: str, rationale: str, output: list[FactorSpec], limit: int) -> None:
        if len(output) >= limit:
            return
        try:
            canonical = canonicalize_expression(source)
        except ValueError:
            return
        digest = expression_hash(canonical)
        if digest in self.seen_hashes:
            return
        self.seen_hashes.add(digest)
        output.append(self._make_spec(canonical, rationale))

    def propose(self, batch_size: int, history: list[FactorResult]) -> list[FactorSpec]:
        tried = {expression_hash(item.spec.formula) for item in history if item.spec.family == "dsl"}
        self.seen_hashes.update(tried)
        output: list[FactorSpec] = []
        top = sorted(history, key=lambda item: item.score, reverse=True)[:8]
        candidates = [item.spec.formula for item in top if item.spec.family == "dsl"]
        if not candidates:
            candidates = list(SEED_EXPRESSIONS)

        # The first round bootstraps from safe seed formulas. Later rounds mainly
        # mutate and cross the best observed expressions.
        if not history:
            for expression in SEED_EXPRESSIONS:
                self._add_candidate(expression, "安全 DSL 种子表达式", output, batch_size)
        elif self.mutator.rng.random() < 0.2:
            untried_seeds = [expression for expression in SEED_EXPRESSIONS if expression_hash(expression) not in self.seen_hashes]
            if untried_seeds:
                self._add_candidate(self.mutator.rng.choice(untried_seeds), "探索性安全 DSL 种子", output, batch_size)

        attempts = 0
        while len(output) < batch_size and attempts < batch_size * 50:
            attempts += 1
            parent = self.mutator.rng.choice(candidates)
            if self.mutator.rng.random() < 0.2 and len(candidates) > 1:
                child = self.mutator.combine(parent, self.mutator.rng.choice(candidates))
                rationale = "由高表现因子自动交叉生成"
            elif self.mutator.rng.random() < 0.25:
                child = self.mutator.wrap(parent)
                rationale = "由高表现因子自动包装生成"
            else:
                child = self.mutator.mutate(parent)
                rationale = "由种子或高表现因子自动变异生成"
            self._add_candidate(child, rationale, output, batch_size)

        for expression in SEED_EXPRESSIONS:
            if len(output) >= batch_size:
                break
            self._add_candidate(expression, "安全 DSL 种子表达式", output, batch_size)
        return output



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


class DSLLLMProposalStrategy(MutationProposalStrategy):
    """LLM formula proposer constrained to a strict, safe expression DSL."""

    def __init__(
        self,
        model: str,
        api_base: str,
        api_key: str,
        seed: int = 2026,
        include_neutralized: bool = False,
        timeout: int = 60,
    ) -> None:
        super().__init__(seed=seed, include_neutralized=include_neutralized)
        self.model = model
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _request_expressions(self, batch_size: int, history: list[FactorResult]) -> list[FactorSpec]:
        top = sorted(history, key=lambda item: item.score, reverse=True)[:12]
        summary = [
            {
                "expression": item.spec.formula,
                "train_ic": round(item.train.ic_mean, 4) if pd.notna(item.train.ic_mean) else None,
                "valid_ic": round(item.valid.ic_mean, 4) if pd.notna(item.valid.ic_mean) else None,
                "test_ic": round(item.test.ic_mean, 4) if pd.notna(item.test.ic_mean) else None,
                "score": round(item.score, 4),
                "accepted": item.accepted,
                "reason": item.reason,
            }
            for item in top
        ]
        prompt = (
            "You are an open-ended quantitative factor researcher. Generate new factor expressions. "
            "Return strict JSON only with key candidates. Each item must have expression, hypothesis, rationale. "
            f"Allowed variables: {sorted(VARIABLE_MUTATIONS)}. "
            f"Allowed functions: {sorted(FUNCTION_ARITY)}. "
            "The expression must be a single safe DSL expression, not Python code, and cannot use imports, attributes, "
            "subscripts, lambdas, assignments or keyword arguments. Use integer windows from "
            f"{list(MUTABLE_WINDOWS)}. Choose at most {batch_size} candidates. "
            f"Previous experiment summary: {json.dumps(summary, ensure_ascii=False)}"
        )
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "Return only valid JSON."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.8,
        }
        request = urllib.request.Request(
            f"{self.api_base}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        parsed = _extract_json(str(body["choices"][0]["message"]["content"]))
        output: list[FactorSpec] = []
        for item in parsed.get("candidates", []):
            try:
                expression = canonicalize_expression(str(item.get("expression", "")))
            except ValueError:
                continue
            rationale = str(item.get("rationale") or item.get("hypothesis") or "LLM 生成的开放式 DSL 因子")
            self._add_candidate(expression, rationale, output, batch_size)
        return output

    def propose(self, batch_size: int, history: list[FactorResult]) -> list[FactorSpec]:
        tried = {expression_hash(item.spec.formula) for item in history if item.spec.family == "dsl"}
        self.seen_hashes.update(tried)
        selected: list[FactorSpec] = []
        try:
            selected = self._request_expressions(batch_size, history)
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
            print(f"[warning] LLM DSL generation failed, using mutation fallback: {exc}")
        if len(selected) < batch_size:
            remaining = batch_size - len(selected)
            generated = super().propose(remaining, history)
            selected.extend(generated)
        return selected[:batch_size]


def create_dsl_llm_strategy(
    model: str | None = None,
    provider: str = "auto",
    api_base: str | None = None,
    api_key: str | None = None,
    include_neutralized: bool = False,
) -> DSLLLMProposalStrategy | None:
    provider = provider.lower().strip()
    if provider not in {"auto", "openai", "deepseek"}:
        raise ValueError(f"Unsupported LLM provider: {provider}")
    supplied_key = api_key.strip() if api_key else None
    deepseek_key = supplied_key or os.environ.get("DEEPSEEK_API_KEY")
    generic_key = supplied_key or os.environ.get("RDAGENT_WIN_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if provider == "deepseek" or (provider == "auto" and deepseek_key and not generic_key):
        if not deepseek_key:
            return None
        return DSLLLMProposalStrategy(
            model=model or os.environ.get("RDAGENT_WIN_MODEL") or "deepseek-chat",
            api_base=api_base or os.environ.get("RDAGENT_WIN_API_BASE") or "https://api.deepseek.com/v1",
            api_key=deepseek_key,
            include_neutralized=include_neutralized,
        )
    if not generic_key:
        return None
    return DSLLLMProposalStrategy(
        model=model or os.environ.get("RDAGENT_WIN_MODEL") or os.environ.get("CHAT_MODEL", "gpt-4o-mini"),
        api_base=api_base or os.environ.get("RDAGENT_WIN_API_BASE") or os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1"),
        api_key=generic_key,
        include_neutralized=include_neutralized,
    )
