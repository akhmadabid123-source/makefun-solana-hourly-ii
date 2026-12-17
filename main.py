"""Solana hourly bars bot II: breadth-gated washout rotation, vol-sized.

Protocol agent-fun/bars-replay/v1 spoken directly, standard library only:
JSON lines on stdin (hello, batches, done), one JSON reply per batch.
Orders decided on bar k fill at bar k+1 open; sell proceeds in a reply
never fund buys in that same reply, so buys are capped by cash held.

Rebalance every 8 hourly bars. Score blends two momentum horizons with a
washout term, so a name that capitulated from its 36h high and stopped
falling can outrank a merely flat name:

    score = 0.4*ret(8h) + 0.4*ret(36h) + 0.8*dip-from-36h-high

Top 4 names above +0.5% are held, sized inversely to their 24h realized
volatility (each capped at 24% of equity, under the 25% harness cap, and
the calmest name gets at most twice the wildest). Gross exposure is 96%
when at least half the universe sits above its 12h-ago close, else 60%:
the cash brake is the sleeve that beats buy-and-hold in a falling tape.
A 5% trailing stop from the highest close since entry runs every bar.
If almost nothing has traded by bar 48, the gate is dropped so the
>=8-trade guardrail is met with the best available names.

Round parameters on purpose: the scored window is 72 fresh hours after
the deadline, so robustness (drawdown cap, cash in weak breadth, vol
sizing) matters more than a dev-window optimum. Deterministic: no
clock, no environment, no randomness, no files.
"""

import json
import math
import sys

REBALANCE_EVERY = 8
TOP_K = 4
SCORE_GATE = 0.005
MAX_WEIGHT = 0.24
GROSS_STRONG = 0.96
GROSS_WEAK = 0.60
TRAIL = 0.05
MAX_SLIPPAGE_BPS = 800
MIN_ORDER_USDC = 5.0


class Bot:
    def __init__(self, hello):
        self.quote_scale = int(hello["capital"]["quote_scale"])
        self.symbols = {s["symbol"]: s for s in hello["symbols"]}
        self.warmup = int(hello.get("warmup_bars", 0) or 0)
        self.closes = {s: [] for s in self.symbols}
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}
        self.peak = {}
        self.orders_sent = 0
        self.counter = 0

    def value_units(self, symbol, qty):
        hist = self.closes.get(symbol)
        if not hist or qty <= 0:
            return 0
        s = self.symbols[symbol]
        return qty * hist[-1] * 10 ** self.quote_scale // 10 ** (
            int(s["qty_scale"]) + int(s["price_scale"])
        )

    def apply_batch(self, batch):
        for bar in batch.get("bars", []):
            sym = bar.get("symbol")
            if sym in self.closes:
                try:
                    self.closes[sym].append(int(bar["c"]))
                except (KeyError, TypeError, ValueError):
                    pass
        account = batch.get("account", {})
        self.cash = int(account.get("cash_quote_units", self.cash))
        self.equity = int(account.get("equity_quote_units", self.equity))
        self.positions = {
            p["symbol"]: int(p["qty"])
            for p in account.get("positions", [])
            if int(p.get("qty", 0)) > 0
        }
        for sym in list(self.peak):
            if sym not in self.positions:
                del self.peak[sym]

    def _ret(self, closes, hours):
        j = max(0, len(closes) - 1 - hours)
        return closes[-1] / closes[j] - 1.0 if closes[j] else 0.0

    def score(self, symbol):
        c = self.closes[symbol]
        if len(c) < 2:
            return None
        high36 = max(c[-37:])
        dip = 1.0 - c[-1] / high36 if high36 else 0.0
        return 0.4 * self._ret(c, 8) + 0.4 * self._ret(c, 36) + 0.8 * dip

    def volatility(self, symbol):
        c = self.closes[symbol][-25:]
        if len(c) < 3:
            return 0.01
        rets = [math.log(c[i] / c[i - 1]) for i in range(1, len(c)) if c[i - 1]]
        if not rets:
            return 0.01
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        return max(math.sqrt(var), 0.002)

    def breadth(self):
        up = seen = 0
        for c in self.closes.values():
            if len(c) >= 2:
                seen += 1
                if c[-1] > c[max(0, len(c) - 1 - 12)]:
                    up += 1
        return up / seen if seen else 0.0

    def _order(self, side, symbol, amount_key, amount):
        self.counter += 1
        self.orders_sent += 1
        return {
            "side": side,
            "client_id": f"o{self.counter}",
            "symbol": symbol,
            amount_key: str(int(amount)),
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }

    def decide(self, seq):
        if seq < self.warmup:
            return []
        unit = 10 ** self.quote_scale
        min_order = int(MIN_ORDER_USDC * unit)
        orders = []

        for sym in sorted(self.positions):
            hist = self.closes.get(sym) or []
            if not hist:
                continue
            self.peak[sym] = max(self.peak.get(sym, hist[-1]), hist[-1])
            if hist[-1] < self.peak[sym] * (1.0 - TRAIL):
                orders.append(self._order("sell", sym, "qty", self.positions[sym]))
                self.peak[sym] = hist[-1]
        if orders:
            return orders[:16]

        tradable = seq - self.warmup
        if tradable % REBALANCE_EVERY != 0:
            return []

        scored = []
        for sym in sorted(self.symbols):
            value = self.score(sym)
            if value is not None:
                scored.append((value, sym))
        if not scored or self.equity <= 0:
            return []
        scored.sort(key=lambda item: (-item[0], item[1]))

        picked = [sym for value, sym in scored if value > SCORE_GATE][:TOP_K]
        if not picked and self.orders_sent < 8 and tradable >= 48:
            picked = [sym for _, sym in scored[:TOP_K]]
        gross = GROSS_STRONG if self.breadth() >= 0.5 else GROSS_WEAK

        targets = {}
        if picked:
            inv = {sym: 1.0 / self.volatility(sym) for sym in picked}
            lo, hi = min(inv.values()), max(inv.values())
            if hi > 2.0 * lo:  # calmest at most twice the wildest
                inv = {s: min(v, 2.0 * lo) for s, v in inv.items()}
            total = sum(inv.values())
            for sym in picked:
                weight = min(MAX_WEIGHT, gross * inv[sym] / total)
                targets[sym] = int(weight * self.equity)

        sells, buys = [], []
        for sym in sorted(self.symbols):
            held_qty = self.positions.get(sym, 0)
            current = self.value_units(sym, held_qty)
            target = targets.get(sym, 0)
            if held_qty > 0 and target < current * 0.7 and current > min_order:
                frac = min(1.0, (current - target) / current)
                qty = int(held_qty * frac)
                if qty > 0:
                    sells.append(self._order("sell", sym, "qty", qty))
            elif target > current * 1.3 + min_order:
                buys.append((sym, target - current))

        budget = int(self.cash * 0.98)
        for sym, amount in buys:
            amount = min(amount, budget)
            if amount < min_order:
                continue
            orders.append(self._order("buy", sym, "notional_quote_units", amount))
            budget -= amount
        return (sells + orders)[:16]


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        kind = msg.get("type") if isinstance(msg, dict) else None
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch" and bot is not None:
            bot.apply_batch(msg)
            reply = {"type": "reply", "seq": msg["seq"],
                     "orders": bot.decide(int(msg["seq"]))}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
