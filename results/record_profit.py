"""Record paper-trading profit from the Alpaca paper account. Read-only: never places orders.

Usage (from the project root):  python3 results/record_profit.py
Writes: results/daily_equity.csv, results/positions.csv, results/orders.csv, results/summary.json
"""
import csv, json, os, sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from config import settings
import alpaca_trade_api as tradeapi

URL = "https://paper-api.alpaca.markets"  # paper only, on purpose
api = tradeapi.REST(settings.ALPACA_API_KEY, settings.ALPACA_SECRET_KEY, URL)


def write(name, header, rows):
    with open(os.path.join(HERE, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


acct = api.get_account()
hist = api.get_portfolio_history(period="1A", timeframe="1D")
days = [(datetime.fromtimestamp(t, ZoneInfo("America/New_York")).date().isoformat(), float(e))
        for t, e in zip(hist.timestamp, hist.equity) if e]
start = days[0][1]
rows, prev, peak, max_dd = [], start, start, 0.0
for d, e in days:
    peak = max(peak, e); max_dd = min(max_dd, e / peak - 1)
    rows.append([d, f"{e:.2f}", f"{e-prev:.2f}", f"{e-start:.2f}", f"{(e/start-1)*100:.3f}"])
    prev = e
write("daily_equity.csv", ["date", "equity", "day_pnl", "total_pnl", "total_pnl_pct"], rows)

pos = api.list_positions()
write("positions.csv", ["symbol", "qty", "avg_entry", "price", "value", "unrealized_pnl", "unrealized_pnl_pct"],
      [[p.symbol, p.qty, p.avg_entry_price, p.current_price, p.market_value,
        f"{float(p.unrealized_pl):.2f}", f"{float(p.unrealized_plpc)*100:.2f}"] for p in pos])

orders = api.list_orders(status="all", limit=500)
write("orders.csv", ["submitted_at", "symbol", "side", "qty", "status", "filled_qty", "fill_price"],
      [[str(o.submitted_at)[:19], o.symbol, o.side, o.qty, o.status, o.filled_qty, o.filled_avg_price] for o in orders])

equity = float(acct.equity)
unreal = sum(float(p.unrealized_pl) for p in pos)
summary = {
    "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "account": "Alpaca PAPER (simulated money)",
    "start_equity": start, "equity": equity, "cash": float(acct.cash),
    "total_pnl": round(equity - start, 2), "total_pnl_pct": round((equity / start - 1) * 100, 3),
    "unrealized_pnl": round(unreal, 2), "realized_pnl_and_fees": round(equity - start - unreal, 2),
    "max_drawdown_pct": round(max_dd * 100, 2), "open_positions": len(pos),
    "orders_by_status": {s: sum(o.status == s for o in orders) for s in {o.status for o in orders}},
}
with open(os.path.join(HERE, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
