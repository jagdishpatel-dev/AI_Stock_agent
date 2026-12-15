# Trade memory (RAG over past trades)

**Status: built and offline-evaluable, not wired into live decisions.** Wiring it in changes
what the LLM veto sees, which `CLAUDE.md` puts off-limits for agent changes — that step needs
an explicit go-ahead after the offline numbers look good (see "Wiring it in" below).

## Problem

Today's "learning from history" is `TradeJournal.get_outcome_cards`: a hard filter
(`|ΔRSI| < 5` and `|ΔVWAP| < 0.25`), then same-symbol, then "any recent", capped at 5. It has no
notion of *how* similar a trade was, ignores the entry reason text, treats a 29-day-old trade like
yesterday's, and gives the LLM raw cards with no estimate of how much to trust them.

## Design

```
closed round trips (journal) ──► TradeCase ──► index (embedding of entry reason)
                                                  │
new setup (symbol, reason, RSI, VWAP dev, vol) ───┤ retrieve: hybrid score × recency, only trades closed before `as_of`
                                                  ▼
                                    top-k neighbours ──► p_win (shrunk to base rate) + cards for the prompt
```

- **Embed the situation, store the outcome.** Only the entry-side text is embedded; P&L and exit
  reason ride along as payload. So a new setup is matched to old *setups*, then judged by how
  those ended.
- **Hybrid score** = `0.35·text_cosine + 0.65·numeric_kernel` (+0.05 same symbol), × recency.
  The numeric kernel is `exp(-½((a-b)/scale)²)` per indicator (scales: RSI 8, VWAP dev 0.5, volume
  ratio 1.0), averaged over indicators present on both sides. Missing features are skipped, not zeroed.
- **Recency** halves every 30 days, floored at 0.2 so old cases fade rather than vanish.
- **No look-ahead.** A case is visible only if `exit_ts < as_of`. This is what makes replay valid.
- **Shrinkage.** `p_win = (Σ scoreᵢ·winᵢ + m·base_rate) / (Σ scoreᵢ + m)`, `m = 1`. With no good
  neighbours it returns the base rate instead of an overconfident guess from 1–2 trades.
- **Embedder is pluggable** (`Embedder` protocol). Default is a hashing embedder: no model, no API
  key, deterministic, runs in CI. At a few hundred trades brute-force cosine is instant; a vector
  DB would only matter far beyond that.

## Measuring it

```bash
python scripts/eval_trade_memory.py --db data/trades.db        # table
python scripts/eval_trade_memory.py --db data/trades.db --json
```

Every closed trade is replayed as a fresh signal at its entry time, seeing only earlier-closed
trades. Three predictors are scored against what happened: `prior` (base rate), `cards` (a
re-creation of today's `get_outcome_cards` pooling) and `rag`. Output: Brier score, skill vs prior,
AUC, a veto simulation (P&L of the trades a `p_win < 0.4` veto would have skipped), and a
bootstrap 95% interval on `Brier(rag) − Brier(cards)`.

Read it honestly: with a few dozen trades the interval will usually include zero. Treat
"no clear difference" as the answer until there is enough history, not as a near miss.
The synthetic tests prove the harness finds a planted signal and reports ~0 skill on pure noise;
they say nothing about whether the live strategy has a learnable signal — only the real journal can.

## Wiring it in (not done)

The swap points are where `get_outcome_cards` is called today: `src/strategy/swing_scalper.py`
(entry veto and morning review) and `src/strategy/scalper.py`. `TradeMemory.outcome_cards(query)`
returns the same keys plus `est_win_rate` and per-card `similarity`, and
`SetupQuery.from_context(symbol, ctx, reason)` builds the query from the dict the strategies
already pass to the LLM. A reasonable rollout: run it in **shadow mode** first (compute and log
`est_win_rate` next to each live veto decision without showing it to the LLM), then compare
logged predictions with realised outcomes before any prompt changes.

## Known limits

- `get_round_trips` pairs one buy with one sell per symbol and only reads the latest 500 trades.
- Features are only what `signals` logs (RSI, VWAP dev, volume ratio). Market regime, time of day
  or news are not in the index yet; adding them is the obvious next improvement.
- Hashing embeddings capture word overlap, not meaning. Entry reasons are short, templated
  strings today, so this is fine; free-text LLM rationales would justify a real embedding model.
