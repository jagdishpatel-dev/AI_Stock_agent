"""Walk-forward evaluation of trade-memory retrieval.

For every closed trade (in time order) we pretend it is a brand-new signal at its entry
time, let each predictor see ONLY trades that had closed before that moment, and score the
predicted win probability against what actually happened.

Predictors compared:
  prior  base win rate of earlier trades (the "know nothing" baseline)
  cards  re-creation of today's ``get_outcome_cards`` pooling (similar RSI/VWAP, then same
         symbol, then any recent; last 5) turned into a probability the same way
  rag    ``TradeMemory.predict``

Metrics: Brier score (lower is better), AUC (0.5 = coin flip), and a veto simulation
(what would have happened to P&L if every trade with p_win < threshold had been skipped).
With few trades the differences are noise — the bootstrap interval says how much.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from src.memory.trade_memory import MemoryConfig, SetupQuery, TradeCase, TradeMemory

PREDICTORS = ("prior", "cards", "rag")


def _cards_probability(
    memory: TradeMemory,
    case: TradeCase,
    prior: float,
    *,
    limit: int = 5,
    lookback_days: int = 30,
    rsi_tol: float = 5.0,
    vwap_tol: float = 0.25,
) -> float:
    cutoff = case.entry_ts - timedelta(days=lookback_days)
    recent = [c for c in reversed(memory._history(case.entry_ts)) if c.exit_ts >= cutoff]

    def similar(c: TradeCase) -> bool:
        if None in (case.rsi, case.vwap_dev, c.rsi, c.vwap_dev):
            return False
        return abs(c.rsi - case.rsi) < rsi_tol and abs(c.vwap_dev - case.vwap_dev) < vwap_tol

    picked: list[TradeCase] = []
    seen: set[str] = set()
    for pool in ([c for c in recent if similar(c)], [c for c in recent if c.symbol == case.symbol], recent):
        for c in pool:
            if c.case_id not in seen and len(picked) < limit:
                seen.add(c.case_id)
                picked.append(c)
    m = memory.config.prior_strength
    return (sum(c.won for c in picked) + m * prior) / (len(picked) + m)


def _auc(probs: list[float], won: list[bool]) -> float | None:
    pos = [p for p, w in zip(probs, won) if w]
    neg = [p for p, w in zip(probs, won) if not w]
    if not pos or not neg:
        return None
    score = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in pos for b in neg)
    return round(score / (len(pos) * len(neg)), 3)


@dataclass
class EvalReport:
    n_cases: int
    n_evaluated: int
    min_history: int
    veto_threshold: float
    metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    rag_vs_cards_brier_delta: float | None = None
    rag_vs_cards_ci95: tuple[float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_cases": self.n_cases,
            "n_evaluated": self.n_evaluated,
            "min_history": self.min_history,
            "veto_threshold": self.veto_threshold,
            "metrics": self.metrics,
            "rag_vs_cards_brier_delta": self.rag_vs_cards_brier_delta,
            "rag_vs_cards_ci95": self.rag_vs_cards_ci95,
        }

    def format(self) -> str:
        lines = [
            f"Closed trades: {self.n_cases}   evaluated (>= {self.min_history} earlier trades): {self.n_evaluated}",
            f"{'predictor':<9}{'brier':>8}{'skill':>8}{'auc':>7}{'vetoed':>8}{'veto_win%':>11}{'pnl_saved':>11}",
        ]
        for name in PREDICTORS:
            m = self.metrics.get(name)
            if not m:
                continue
            auc = "n/a" if m["auc"] is None else f"{m['auc']:.3f}"
            vw = "n/a" if m["vetoed_win_rate"] is None else f"{m['vetoed_win_rate'] * 100:.0f}%"
            lines.append(
                f"{name:<9}{m['brier']:>8.4f}{m['skill_vs_prior']:>8.3f}{auc:>7}"
                f"{m['vetoed']:>8}{vw:>11}{m['pnl_saved_by_veto']:>11.2f}"
            )
        if self.rag_vs_cards_ci95 is not None:
            lo, hi = self.rag_vs_cards_ci95
            verdict = "rag better" if hi < 0 else "cards better" if lo > 0 else "no clear difference"
            lines.append(
                f"Brier(rag) - Brier(cards) = {self.rag_vs_cards_brier_delta:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}] -> {verdict}"
            )
        lines.append("skill = 1 - brier/brier(prior); pnl_saved = -(sum of P&L of trades the veto would have skipped)")
        return "\n".join(lines)


def walk_forward(
    cases: list[TradeCase],
    config: MemoryConfig | None = None,
    *,
    min_history: int = 10,
    veto_threshold: float = 0.4,
    bootstrap: int = 1000,
    seed: int = 0,
) -> EvalReport:
    memory = TradeMemory(cases, config=config)
    rows: list[dict[str, Any]] = []
    for case in sorted(memory.cases, key=lambda c: c.entry_ts):
        if len(memory._history(case.entry_ts)) < min_history:
            continue
        query = SetupQuery(
            symbol=case.symbol,
            as_of=case.entry_ts,
            entry_reason=case.entry_reason,
            rsi=case.rsi,
            vwap_dev=case.vwap_dev,
            volume_ratio=case.volume_ratio,
        )
        pred = memory.predict(query)
        rows.append(
            {
                "won": case.won,
                "pnl": case.pnl,
                "prior": pred.prior,
                "cards": _cards_probability(memory, case, pred.prior),
                "rag": pred.p_win,
            }
        )

    report = EvalReport(len(memory), len(rows), min_history, veto_threshold)
    if not rows:
        return report

    def brier(name: str) -> float:
        return sum((r[name] - r["won"]) ** 2 for r in rows) / len(rows)

    base = brier("prior")
    for name in PREDICTORS:
        b = brier(name)
        vetoed = [r for r in rows if r[name] < veto_threshold]
        report.metrics[name] = {
            "brier": round(b, 4),
            "skill_vs_prior": round(1 - b / base, 3) if base else 0.0,
            # the prior is (almost) a constant, so ranking quality is undefined for it
            "auc": None if name == "prior" else _auc([r[name] for r in rows], [r["won"] for r in rows]),
            "vetoed": len(vetoed),
            "vetoed_win_rate": round(sum(r["won"] for r in vetoed) / len(vetoed), 3) if vetoed else None,
            "pnl_saved_by_veto": round(-sum(r["pnl"] for r in vetoed), 2) + 0.0,
        }

    diffs = [(r["rag"] - r["won"]) ** 2 - (r["cards"] - r["won"]) ** 2 for r in rows]
    report.rag_vs_cards_brier_delta = round(sum(diffs) / len(diffs), 4)
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(bootstrap))
    report.rag_vs_cards_ci95 = (round(means[int(0.025 * bootstrap)], 4), round(means[int(0.975 * bootstrap) - 1], 4))
    return report
