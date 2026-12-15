"""Retrieval over past closed trades ("trade memory").

Idea: each closed round trip becomes a *case*. The **setup** that existed at entry
(entry reason text + RSI / VWAP deviation / volume ratio) is what we embed and match
on. The **outcome** (P&L, exit reason) is stored next to it but never embedded, so a
new setup is compared with old setups only, then judged by how those old setups ended.

Retrieval blends text similarity (hashing embedder) with a smooth numeric kernel on
the indicators, applies recency decay, and refuses to look at anything that had not
closed before ``as_of`` (no look-ahead — this is what makes walk-forward replay valid).

This module is read-only: it never places orders, never writes to the journal, and is
not wired into live decisions. See ``docs/TRADE_MEMORY.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from src.memory.embedding import Embedder, HashingEmbedder, cosine

# Scale (roughly "one standard deviation of similar") per numeric feature.
FEATURE_SCALES: dict[str, float] = {"rsi": 8.0, "vwap_dev": 0.5, "volume_ratio": 1.0}


def parse_ts(value: str | datetime | None) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        try:
            dt = datetime.fromisoformat(str(value))
        except ValueError:
            return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _num(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


@dataclass(frozen=True)
class TradeCase:
    case_id: str
    symbol: str
    entry_ts: datetime
    exit_ts: datetime
    pnl: float
    pnl_pct: float | None
    exit_reason: str
    entry_reason: str
    rsi: float | None = None
    vwap_dev: float | None = None
    volume_ratio: float | None = None
    llm_action: str | None = None
    llm_reason: str | None = None

    @property
    def won(self) -> bool:
        return self.pnl > 0

    @property
    def features(self) -> dict[str, float | None]:
        return {"rsi": self.rsi, "vwap_dev": self.vwap_dev, "volume_ratio": self.volume_ratio}

    @classmethod
    def from_round_trip(cls, rt: dict[str, Any]) -> TradeCase | None:
        """Build a case from ``TradeJournal.get_round_trips`` rows; None if unusable."""
        pnl = _num(rt.get("pnl"))
        entry_ts, exit_ts = parse_ts(rt.get("buy_ts")), parse_ts(rt.get("sell_ts"))
        if pnl is None or entry_ts is None or exit_ts is None:
            return None
        cost = (_num(rt.get("buy_price")) or 0.0) * (_num(rt.get("buy_qty")) or 0.0)
        symbol = str(rt.get("symbol") or "")
        case_id = str(rt.get("sell_order_id") or f"{symbol}-{rt.get('sell_ts')}")
        return cls(
            case_id=case_id,
            symbol=symbol,
            entry_ts=entry_ts,
            exit_ts=exit_ts,
            pnl=pnl,
            pnl_pct=round(pnl / cost * 100, 3) if cost > 0 else None,
            exit_reason=str(rt.get("exit_reason") or "unknown"),
            entry_reason=str(rt.get("entry_reason") or ""),
            rsi=_num(rt.get("rsi")),
            vwap_dev=_num(rt.get("vwap_dev")),
            volume_ratio=_num(rt.get("volume_ratio")),
            llm_action=rt.get("llm_action"),
            llm_reason=rt.get("llm_reason"),
        )


@dataclass(frozen=True)
class SetupQuery:
    """The setup we are about to trade (or are replaying)."""

    symbol: str
    as_of: datetime
    entry_reason: str = ""
    rsi: float | None = None
    vwap_dev: float | None = None
    volume_ratio: float | None = None

    @property
    def features(self) -> dict[str, float | None]:
        return {"rsi": self.rsi, "vwap_dev": self.vwap_dev, "volume_ratio": self.volume_ratio}

    @classmethod
    def from_context(
        cls, symbol: str, ctx: dict[str, Any], entry_reason: str = "", as_of: datetime | None = None
    ) -> SetupQuery:
        """Build from the dict the strategies already pass to the LLM veto."""
        return cls(
            symbol=symbol,
            as_of=as_of or datetime.now(timezone.utc),
            entry_reason=entry_reason,
            rsi=_num(ctx.get("rsi")),
            vwap_dev=_num(ctx.get("vwap_deviation_pct")),
            volume_ratio=_num(ctx.get("volume_ratio")),
        )


@dataclass
class MemoryConfig:
    k: int = 5
    half_life_days: float = 30.0
    min_recency: float = 0.2          # old cases never fully vanish
    w_text: float = 0.35
    w_feature: float = 0.65
    same_symbol_bonus: float = 0.05
    min_score: float = 0.2            # below this a case is "not actually similar"
    prior_strength: float = 1.0       # pseudo-trades pulling p_win toward the base rate


@dataclass
class Retrieved:
    case: TradeCase
    score: float
    text_sim: float | None
    feature_sim: float | None
    recency: float


@dataclass
class Prediction:
    p_win: float
    prior: float
    n_neighbors: int
    avg_pnl_pct: float | None
    neighbors: list[Retrieved] = field(default_factory=list)


class TradeMemory:
    def __init__(
        self,
        cases: list[TradeCase],
        embedder: Embedder | None = None,
        config: MemoryConfig | None = None,
    ) -> None:
        self.embedder: Embedder = embedder or HashingEmbedder()
        self.config = config or MemoryConfig()
        self.cases = sorted(cases, key=lambda c: c.exit_ts)
        self._vectors = {c.case_id: self.embedder.embed(c.entry_reason) for c in self.cases}

    @classmethod
    def from_journal(
        cls,
        journal: Any,
        embedder: Embedder | None = None,
        config: MemoryConfig | None = None,
        limit: int = 500,
    ) -> TradeMemory:
        cases = [c for rt in journal.get_round_trips(limit=limit) if (c := TradeCase.from_round_trip(rt))]
        return cls(cases, embedder, config)

    def __len__(self) -> int:
        return len(self.cases)

    # -- retrieval -----------------------------------------------------------------

    def _history(self, as_of: datetime) -> list[TradeCase]:
        """Only trades that had already closed at ``as_of`` — no look-ahead."""
        return [c for c in self.cases if c.exit_ts < as_of]

    def prior_win_rate(self, as_of: datetime) -> float:
        hist = self._history(as_of)
        return (sum(c.won for c in hist) + 1) / (len(hist) + 2)  # Laplace smoothing

    def _feature_sim(self, q: SetupQuery, c: TradeCase) -> float | None:
        sims = []
        qf, cf = q.features, c.features
        for name, scale in FEATURE_SCALES.items():
            if qf[name] is not None and cf[name] is not None:
                sims.append(math.exp(-0.5 * ((qf[name] - cf[name]) / scale) ** 2))
        return sum(sims) / len(sims) if sims else None

    def retrieve(self, query: SetupQuery, k: int | None = None) -> list[Retrieved]:
        cfg = self.config
        qvec = self.embedder.embed(query.entry_reason) if query.entry_reason.strip() else None
        out: list[Retrieved] = []
        for c in self._history(query.as_of):
            text_sim = cosine(qvec, self._vectors[c.case_id]) if qvec and c.entry_reason.strip() else None
            feat_sim = self._feature_sim(query, c)
            parts = [(w, s) for w, s in ((cfg.w_text, text_sim), (cfg.w_feature, feat_sim)) if s is not None]
            if not parts:
                continue
            base = sum(w * s for w, s in parts) / sum(w for w, _ in parts)
            if c.symbol == query.symbol:
                base += cfg.same_symbol_bonus
            age_days = max(0.0, (query.as_of - c.exit_ts).total_seconds() / 86400)
            recency = max(cfg.min_recency, 0.5 ** (age_days / cfg.half_life_days))
            score = base * recency
            if score >= cfg.min_score:
                out.append(Retrieved(c, round(score, 4), text_sim, feat_sim, round(recency, 3)))
        out.sort(key=lambda r: r.score, reverse=True)
        return out[: (k or cfg.k)]

    def predict(self, query: SetupQuery, k: int | None = None) -> Prediction:
        """Similarity-weighted win rate of neighbours, shrunk toward the base rate."""
        prior = self.prior_win_rate(query.as_of)
        hits = self.retrieve(query, k)
        total_w = sum(h.score for h in hits)
        m = self.config.prior_strength
        p_win = (sum(h.score * h.case.won for h in hits) + m * prior) / (total_w + m)
        pcts = [(h.score, h.case.pnl_pct) for h in hits if h.case.pnl_pct is not None]
        w_pct = sum(w for w, _ in pcts)
        avg_pct = round(sum(w * p for w, p in pcts) / w_pct, 3) if w_pct else None
        return Prediction(round(p_win, 4), round(prior, 4), len(hits), avg_pct, hits)

    # -- LLM-facing view -------------------------------------------------------------

    def outcome_cards(self, query: SetupQuery, k: int | None = None) -> dict[str, Any]:
        """Same shape as ``TradeJournal.get_outcome_cards`` plus retrieval fields,
        so a future wiring change can be a one-line swap."""
        pred = self.predict(query, k)
        cards = [
            {
                "symbol": h.case.symbol,
                "pnl": round(h.case.pnl, 2),
                "result": "win" if h.case.won else "loss",
                "exit_reason": h.case.exit_reason,
                "entry_reason": h.case.entry_reason,
                "rsi": h.case.rsi,
                "vwap_dev": h.case.vwap_dev,
                "volume_ratio": h.case.volume_ratio,
                "similarity": h.score,
            }
            for h in pred.neighbors
        ]
        wins = sum(c["result"] == "win" for c in cards)
        if cards:
            avg = sum(c["pnl"] for c in cards) / len(cards)
            summary = (
                f"top {len(cards)} similar: {wins}W/{len(cards) - wins}L, avg_pnl=${avg:.2f}, "
                f"est_win_rate={pred.p_win:.2f} (base rate {pred.prior:.2f})"
            )
        else:
            summary = f"no similar closed trades (base rate {pred.prior:.2f})"
        return {
            "summary": summary,
            "similar_count": len(cards),
            "same_symbol_count": sum(c["symbol"] == query.symbol for c in cards),
            "est_win_rate": pred.p_win,
            "cards": cards,
        }
