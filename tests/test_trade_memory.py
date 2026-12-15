"""Tests for trade-memory retrieval and its walk-forward evaluation (offline, no network)."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.journal.logger import TradeJournal, TradeRecord
from src.memory import HashingEmbedder, MemoryConfig, SetupQuery, TradeCase, TradeMemory
from src.memory.evaluate import walk_forward

T0 = datetime(2026, 1, 5, 15, 0, tzinfo=timezone.utc)


def make_case(
    i: int,
    *,
    pnl: float,
    rsi: float | None = 55.0,
    vwap_dev: float | None = 1.0,
    volume_ratio: float | None = 2.0,
    symbol: str = "PLTR",
    reason: str = "momentum breakout above vwap",
    entry: datetime | None = None,
    hold_hours: float = 4.0,
) -> TradeCase:
    entry = entry or T0 + timedelta(days=i)
    return TradeCase(
        case_id=f"c{i}",
        symbol=symbol,
        entry_ts=entry,
        exit_ts=entry + timedelta(hours=hold_hours),
        pnl=pnl,
        pnl_pct=pnl / 10.0,
        exit_reason="dynamic_stop" if pnl < 0 else "trailing_stop",
        entry_reason=reason,
        rsi=rsi,
        vwap_dev=vwap_dev,
        volume_ratio=volume_ratio,
    )


def query(as_of: datetime, **kw) -> SetupQuery:
    base = dict(symbol="PLTR", entry_reason="momentum breakout above vwap", rsi=55.0, vwap_dev=1.0, volume_ratio=2.0)
    base.update(kw)
    return SetupQuery(as_of=as_of, **base)


# --- embedder -------------------------------------------------------------------------


def test_hashing_embedder_is_deterministic_normalised_and_semantic() -> None:
    emb = HashingEmbedder()
    a = emb.embed("momentum breakout above vwap")
    assert a == emb.embed("momentum breakout above vwap")
    assert abs(sum(x * x for x in a) - 1.0) < 1e-9
    assert not any(emb.embed(""))

    from src.memory.embedding import cosine

    assert cosine(a, emb.embed("momentum breakout over vwap")) > cosine(a, emb.embed("oversold bounce reversal"))


# --- cases ------------------------------------------------------------------------------


def test_from_round_trip_builds_case_and_rejects_unusable_rows() -> None:
    rt = {
        "symbol": "NVDA",
        "buy_ts": "2026-01-05T15:00:00+00:00",
        "sell_ts": "2026-01-06T15:00:00+00:00",
        "buy_price": 100.0,
        "buy_qty": 10,
        "pnl": -25.0,
        "sell_order_id": "s1",
        "exit_reason": "hard_stop",
        "entry_reason": "breakout",
        "rsi": 61.0,
        "vwap_dev": None,
    }
    case = TradeCase.from_round_trip(rt)
    assert case and case.case_id == "s1" and not case.won
    assert case.pnl_pct == -2.5
    assert case.vwap_dev is None

    assert TradeCase.from_round_trip({**rt, "pnl": None}) is None
    assert TradeCase.from_round_trip({**rt, "sell_ts": "not a date"}) is None


# --- retrieval ---------------------------------------------------------------------------


def test_retrieval_never_sees_trades_that_had_not_closed_yet() -> None:
    cases = [make_case(0, pnl=10.0), make_case(1, pnl=-10.0)]
    mem = TradeMemory(cases)
    # as_of between case 0's exit and case 1's entry: only case 0 is knowable.
    as_of = cases[0].exit_ts + timedelta(minutes=1)
    hits = mem.retrieve(query(as_of))
    assert [h.case.case_id for h in hits] == ["c0"]
    # exactly at exit time is not "closed before" — still hidden
    assert mem.retrieve(query(cases[0].exit_ts)) == []


def test_closer_setup_ranks_first_and_same_symbol_helps() -> None:
    cases = [
        make_case(0, pnl=5.0, rsi=70.0, vwap_dev=3.0, volume_ratio=5.0),
        make_case(1, pnl=5.0, rsi=55.0, vwap_dev=1.0, volume_ratio=2.0),
        make_case(2, pnl=5.0, rsi=56.0, vwap_dev=1.0, volume_ratio=2.0, symbol="AMD"),
    ]
    mem = TradeMemory(cases, config=MemoryConfig(min_score=0.0))
    hits = mem.retrieve(query(T0 + timedelta(days=10)))
    assert [h.case.case_id for h in hits][:2] == ["c1", "c2"]
    assert hits[0].score > hits[1].score > hits[2].score


def test_recent_trades_outweigh_old_ones() -> None:
    old = make_case(0, pnl=1.0, entry=T0)
    recent = make_case(1, pnl=1.0, entry=T0 + timedelta(days=90))
    mem = TradeMemory([old, recent])
    hits = mem.retrieve(query(T0 + timedelta(days=95)))
    assert hits[0].case.case_id == "c1"
    assert hits[0].recency > hits[1].recency >= 0.2


def test_missing_features_fall_back_to_text_only() -> None:
    mem = TradeMemory([make_case(0, pnl=3.0)])
    hits = mem.retrieve(query(T0 + timedelta(days=3), rsi=None, vwap_dev=None, volume_ratio=None))
    assert hits and hits[0].feature_sim is None and hits[0].text_sim is not None
    # nothing to compare on at all -> nothing retrieved
    assert mem.retrieve(query(T0 + timedelta(days=3), entry_reason="", rsi=None, vwap_dev=None, volume_ratio=None)) == []


# --- prediction / LLM view ----------------------------------------------------------------


def test_predict_falls_back_to_base_rate_without_neighbours() -> None:
    mem = TradeMemory([make_case(i, pnl=1.0, rsi=30.0, vwap_dev=-3.0, volume_ratio=9.0) for i in range(4)])
    pred = mem.predict(query(T0 + timedelta(days=5), rsi=90.0, vwap_dev=9.0, volume_ratio=0.1, entry_reason=""))
    assert pred.n_neighbors == 0
    assert pred.p_win == pred.prior == round(5 / 6, 4)


def test_predict_moves_toward_neighbour_outcomes() -> None:
    losers = [make_case(i, pnl=-10.0) for i in range(6)]
    pred = TradeMemory(losers).predict(query(T0 + timedelta(days=20)))
    assert pred.n_neighbors == 5
    assert pred.p_win < 0.2
    winners = [make_case(i, pnl=10.0) for i in range(6)]
    assert TradeMemory(winners).predict(query(T0 + timedelta(days=20))).p_win > 0.8


def test_outcome_cards_keeps_journal_card_shape() -> None:
    journal_keys = {"summary", "similar_count", "same_symbol_count", "cards"}
    card_keys = {"symbol", "pnl", "result", "exit_reason", "entry_reason", "rsi", "vwap_dev", "volume_ratio"}

    mem = TradeMemory([make_case(i, pnl=-5.0) for i in range(3)])
    out = mem.outcome_cards(query(T0 + timedelta(days=10)))
    assert journal_keys <= out.keys()
    assert out["cards"] and card_keys <= out["cards"][0].keys()
    assert "0W/3L" in out["summary"] and "avg_pnl=$-5.00" in out["summary"]

    empty = TradeMemory([]).outcome_cards(query(T0))
    assert empty["cards"] == [] and "no similar" in empty["summary"]


def test_from_journal_roundtrips_real_trades(tmp_path: Path) -> None:
    journal = TradeJournal(str(tmp_path / "trades.db"))
    journal.log_signal("PLTR", "entry", "momentum_breakout", "approve", 0.9, "ok", rsi=54.0, vwap_dev=1.2, volume_ratio=2.0)
    journal.log_trade(TradeRecord("PLTR", "buy", 10, 100.0, "b1", reason="swing_entry_fill"))
    journal.log_trade(TradeRecord("PLTR", "sell", 10, 98.0, "s1", pnl=-20.0, reason="dynamic_stop"))

    mem = TradeMemory.from_journal(journal)
    assert len(mem) == 1
    case = mem.cases[0]
    assert (case.symbol, case.pnl, case.pnl_pct, case.exit_reason) == ("PLTR", -20.0, -2.0, "dynamic_stop")
    assert case.rsi == 54.0 and case.entry_reason == "momentum_breakout"

    later = datetime.now(timezone.utc) + timedelta(days=1)
    out = mem.outcome_cards(SetupQuery("PLTR", later, "momentum_breakout", 54.5, 1.15, 2.0))
    assert out["cards"][0]["result"] == "loss"


# --- walk-forward evaluation ---------------------------------------------------------------


def synthetic_cases(n: int, *, signal: bool, seed: int = 1) -> list[TradeCase]:
    """High-RSI entries mostly lose, low-RSI entries mostly win — if ``signal`` is set."""
    rng = random.Random(seed)
    cases = []
    for i in range(n):
        rsi = rng.uniform(35, 72)
        p_win = (0.9 if rsi < 54 else 0.1) if signal else 0.5
        won = rng.random() < p_win
        cases.append(make_case(i, pnl=10.0 if won else -10.0, rsi=rsi, vwap_dev=rng.uniform(0, 2), volume_ratio=rng.uniform(1, 3)))
    return cases


def test_walk_forward_finds_real_signal_and_beats_prior() -> None:
    rep = walk_forward(synthetic_cases(120, signal=True), min_history=10)
    assert rep.n_evaluated == 110
    rag, prior = rep.metrics["rag"], rep.metrics["prior"]
    assert rag["brier"] < prior["brier"]
    assert rag["skill_vs_prior"] > 0.1
    assert rag["auc"] > 0.7
    # vetoing predicted losers should have saved money, and the vetoed set should be mostly losers
    assert rag["pnl_saved_by_veto"] > 0
    assert rag["vetoed_win_rate"] < 0.4
    assert "rag" in rep.format()


def test_walk_forward_does_not_invent_skill_on_noise() -> None:
    rep = walk_forward(synthetic_cases(120, signal=False, seed=7), min_history=10)
    assert rep.metrics["rag"]["skill_vs_prior"] < 0.05
    assert rep.metrics["rag"]["auc"] < 0.65


def test_predictions_ignore_trades_that_close_after_as_of() -> None:
    """Flip the outcome of every trade that closes after the query time: nothing may change."""
    cases = synthetic_cases(60, signal=True)
    as_of = cases[40].entry_ts
    flipped = [
        c if c.exit_ts < as_of else TradeCase(**{**c.__dict__, "pnl": -c.pnl, "pnl_pct": -(c.pnl_pct or 0.0)})
        for c in cases
    ]
    q = query(as_of, rsi=cases[40].rsi, vwap_dev=cases[40].vwap_dev, volume_ratio=cases[40].volume_ratio)
    a, b = TradeMemory(cases).predict(q), TradeMemory(flipped).predict(q)
    assert a.n_neighbors > 0
    assert (a.p_win, a.prior) == (b.p_win, b.prior)
    assert [h.case.case_id for h in a.neighbors] == [h.case.case_id for h in b.neighbors]


def test_walk_forward_with_too_little_history_is_empty_not_a_crash() -> None:
    rep = walk_forward(synthetic_cases(5, signal=True), min_history=10)
    assert rep.n_evaluated == 0 and rep.metrics == {}
    assert "Closed trades: 5" in rep.format()


def test_eval_script_runs_against_a_journal(tmp_path: Path) -> None:
    db = tmp_path / "trades.db"
    journal = TradeJournal(str(db))
    for i in range(12):
        sym = f"S{i}"
        journal.log_signal(sym, "entry", "momentum_breakout", "approve", 0.9, "ok", rsi=50.0 + i, vwap_dev=1.0, volume_ratio=2.0)
        journal.log_trade(TradeRecord(sym, "buy", 1, 100.0, f"b{i}", reason="swing_entry_fill"))
        journal.log_trade(TradeRecord(sym, "sell", 1, 101.0 if i % 2 else 99.0, f"s{i}", pnl=1.0 if i % 2 else -1.0, reason="x"))

    script = Path(__file__).resolve().parent.parent / "scripts" / "eval_trade_memory.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--db", str(db), "--min-history", "3", "--json"],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["n_cases"] == 12 and set(data["metrics"]) == {"prior", "cards", "rag"}
