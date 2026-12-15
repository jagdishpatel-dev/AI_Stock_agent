#!/usr/bin/env python3
"""Walk-forward check: does retrieving similar past trades predict outcomes better than baselines?

Opens the journal DB (never writes trades, signals or events), replays every closed round trip
as if it were a new signal (seeing only trades that closed earlier), and prints Brier / AUC /
veto-simulation metrics.

    python scripts/eval_trade_memory.py --db data/trades.db
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.journal.logger import TradeJournal
from src.memory.evaluate import walk_forward
from src.memory.trade_memory import MemoryConfig, TradeMemory


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/trades.db", help="journal SQLite path (default: data/trades.db)")
    ap.add_argument("--k", type=int, default=5, help="neighbours to retrieve")
    ap.add_argument("--half-life-days", type=float, default=30.0, help="recency half-life")
    ap.add_argument("--min-history", type=int, default=10, help="skip trades with fewer earlier closed trades")
    ap.add_argument("--veto-threshold", type=float, default=0.4, help="skip trades predicted below this win prob")
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = ap.parse_args()

    db = Path(args.db)
    if not db.exists():
        sys.exit(f"Journal not found: {db}")

    memory = TradeMemory.from_journal(TradeJournal(str(db)))
    config = MemoryConfig(k=args.k, half_life_days=args.half_life_days)
    report = walk_forward(
        memory.cases, config, min_history=args.min_history, veto_threshold=args.veto_threshold
    )
    print(json.dumps(report.to_dict(), indent=2) if args.json else report.format())


if __name__ == "__main__":
    main()
