"""Hourly Solana Trading Bot Sprint: dip-buying mean reversion.

Rules read from the kit this session: $10,000 paper capital, seven
Solana assets (FARTCOIN, JITOSOL, POPCAT, RAY, SOL, WETH, WIF) on
hourly bars, orders decided on a close fill at the next open, 10 bps
fee plus 5 bps slippage, at most 25% of equity in one symbol, long
only, no leverage. Guardrails: at least 8 trades, maximum drawdown
25%, and a prize needs net PnL above the buy-and-hold baseline. The
final window is the 3 whole UTC days after entries close (72 hourly
bars), recorded forward, so nothing here fits the future; the dev
window in the kit (136 bars) is the only evidence available.

What the dev bars say, measured this session with a local replay
(next-open fills, fees and slippage charged): buy-and-hold loses
about $859 over the 136 bars, cross-sectional momentum and EMA
crosses also lose, and the window's character is a choppy downtrend
where sharp 6-hour drops mean-revert over the next day. So the bot
buys sharp dips and takes quick profits, and otherwise sits in cash,
which is how it beats buy-and-hold in a falling tape without needing
to predict direction:

  * Entry, checked every batch: a symbol's trailing 6-bar return is
    at or under -3%, its trailing 24-bar return is above -8% (the
    waterfall guard: do not catch a collapse), and a slot is free.
    Candidates are taken deepest-dip first.
  * Exit, checked every batch: take profit at +1.5% over cost, stop
    at -6% under cost, or time exit after 24 bars.
  * Sizing: each strict entry takes 24% of equity, at most 4 symbols
    held, never past the 25% weight cap or the cash on hand.
  * Trade-count top-up: the house wants at least 8 trades and a quiet
    72-bar window may not offer 8 strict dips (in rolling 72-bar
    slices of the dev window the strict rule alone sometimes made
    only 5). The bot counts its own sent orders; from bar 30 of the
    scored window, while still short of 8, it also takes milder dips
    (6-bar return at or under -1.5%) at 12% of equity with a 6-bar
    leash, and from bar 54, still short, the deepest available dip at
    5% with a 4-bar leash. Weaker signal, smaller stake, shorter
    leash. In the same rolling slices this kept every window at 9+
    trades and net positive while buy-and-hold stayed negative.
  * Deterministic: integer arithmetic only, no clock, no randomness,
    no environment reads. History comes only from bars the harness
    sent, so the two graded executions agree byte for byte.

Revision note: the first version took profit at +1% and had no
top-up; the replay showed +1.5% exits kept more of each bounce
without holding longer, and the trade-count guardrail needed the
top-up to be safe in a quiet final window. Both changes are in.
"""

import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bars  # noqa: E402

BPS = 10_000
LOOKBACK = 6               # dip lookback, in bars
DIP_BPS = -300             # strict entry: trailing 6-bar return <= -3%
WATERFALL_BPS = -800       # skip when trailing 24-bar return < -8%
TAKE_PROFIT_BPS = 150      # strict exit: +1.5% over cost
STOP_BPS = -600            # exit: -6% under cost
HOLD_BARS = 24             # strict time exit
MAX_HELD = 4               # symbols held at once
STAKE_BPS = 2400           # strict stake: 24% of equity
TOPUP_FROM_BAR = 30        # scored bars before the mild-dip top-up
TOPUP_DIP_BPS = -150       # mild entry: trailing 6-bar return <= -1.5%
TOPUP_STAKE_BPS = 1200     # mild stake: 12% of equity
TOPUP_TAKE_BPS = 100       # mild take profit: +1%
TOPUP_HOLD_BARS = 6        # mild time exit
FORCE_FROM_BAR = 54        # scored bars before the forced small dip
FORCE_STAKE_BPS = 500      # forced stake: 5% of equity
FORCE_HOLD_BARS = 4        # forced time exit
MIN_TRADES = 8             # house minimum-trades guardrail
SLIPPAGE_CAP_BPS = 10_000  # wide: fills matter more than a few bps here


class DipBot:
    """One bot instance; all state lives here so a fresh run is clean."""

    def __init__(self):
        # Each symbol's closes by batch seq (None before its first bar).
        self.closes = {}
        # symbol -> (entry seq, take-profit bps, hold bars) for held names.
        self.held_meta = {}
        # Orders sent so far (buys and sells), for the trade guardrail.
        self.orders_sent = 0
        # Symbols with a buy sent whose fill has not been seen yet.
        self.pending_buy = {}

    def trailing_bps(self, symbol, seq, bars):
        """Trailing `bars`-bar return in bps (integer), or None."""
        closes = self.closes.get(symbol) or []
        if seq - bars < 0 or seq >= len(closes):
            return None
        now, then = closes[seq], closes[seq - bars]
        if now is None or then is None or then == 0:
            return None
        return (now - then) * BPS // then

    def record_closes(self, state, batch):
        """Fold this batch's closes into per-symbol history by seq."""
        seq = batch["seq"]
        for symbol in state.symbols:
            hist = self.closes.setdefault(symbol, [])
            while len(hist) <= seq:
                hist.append(None)
        for bar in batch["bars"]:
            hist = self.closes.setdefault(bar["symbol"], [])
            while len(hist) <= seq:
                hist.append(None)
            hist[seq] = int(bar["c"])

    def on_batch(self, state, batch):
        self.record_closes(state, batch)
        if state.warming_up:
            return []
        seq = batch["seq"]
        scored_bar = seq - state.warmup_bars
        orders = []

        # Reconcile pending buys: a filled buy becomes a held position
        # with the leash chosen when the order was sent.
        for symbol in list(self.pending_buy):
            if symbol in state.positions:
                self.held_meta[symbol] = self.pending_buy.pop(symbol)
            elif seq - self.pending_buy[symbol][0] > 2:
                self.pending_buy.pop(symbol)  # refused; forget it

        # Exits first: their proceeds fund later buys, never this reply's.
        held_after = set()
        for symbol in sorted(state.positions):
            holding = state.positions[symbol]
            value = state.value(symbol, holding.qty)
            entry_seq, take_bps, hold_bars = self.held_meta.get(
                symbol, (seq, TAKE_PROFIT_BPS, HOLD_BARS))
            pnl_bps = (value - holding.cost) * BPS // holding.cost if holding.cost else 0
            if pnl_bps >= take_bps or pnl_bps <= STOP_BPS or seq - entry_seq >= hold_bars:
                orders.append({
                    "side": "sell",
                    "symbol": symbol,
                    "qty": holding.qty,
                    "max_slippage_bps": SLIPPAGE_CAP_BPS,
                })
                self.held_meta.pop(symbol, None)
                self.orders_sent += 1
            else:
                held_after.add(symbol)

        # Entries: deepest dip first, strict before mild before forced.
        slots = MAX_HELD - len(held_after) - len(self.pending_buy)
        cash = state.cash
        candidates = []
        for symbol in sorted(state.symbols):
            if symbol in held_after or symbol in state.positions:
                continue
            if symbol in self.pending_buy:
                continue
            dip = self.trailing_bps(symbol, seq, LOOKBACK)
            if dip is None:
                continue
            trend = self.trailing_bps(symbol, seq, 24)
            if trend is not None and trend < WATERFALL_BPS:
                continue
            candidates.append((dip, symbol))
        candidates.sort()

        for dip, symbol in candidates:
            if slots <= 0:
                break
            if dip <= DIP_BPS:
                stake_bps, take_bps, hold_bars = STAKE_BPS, TAKE_PROFIT_BPS, HOLD_BARS
            elif scored_bar >= TOPUP_FROM_BAR and self.orders_sent < MIN_TRADES \
                    and dip <= TOPUP_DIP_BPS:
                stake_bps, take_bps, hold_bars = TOPUP_STAKE_BPS, TOPUP_TAKE_BPS, TOPUP_HOLD_BARS
            elif scored_bar >= FORCE_FROM_BAR and self.orders_sent < MIN_TRADES:
                stake_bps, take_bps, hold_bars = FORCE_STAKE_BPS, TOPUP_TAKE_BPS, FORCE_HOLD_BARS
            else:
                continue
            stake = min(state.equity * stake_bps // BPS, cash,
                        state.weight_room(symbol))
            min_notional = int(state.hello["fees"]["min_notional_quote_units"])
            if stake < min_notional or stake <= 0:
                continue
            orders.append({
                "side": "buy",
                "symbol": symbol,
                "notional_quote_units": stake,
                "max_slippage_bps": SLIPPAGE_CAP_BPS,
            })
            self.pending_buy[symbol] = (seq + 1, take_bps, hold_bars)
            self.orders_sent += 1
            cash -= stake
            slots -= 1

        cap = state.hello["caps"]["max_orders_per_bar"]
        return orders[:cap]


def _synthetic_hello():
    symbols = ["FARTCOIN", "JITOSOL", "POPCAT", "RAY", "SOL", "WETH", "WIF"]
    return {
        "capital": {"quote": "USDC", "quote_scale": 6,
                    "quote_units": "10000000000"},
        "symbols": [{"symbol": s, "qty_scale": 6, "price_scale": 7}
                    for s in symbols],
        "caps": {"max_open_positions": 10, "max_orders_per_bar": 16,
                 "max_weight_bps": 2500},
        "fees": {"fee_bps": 10, "slippage_bps": 5,
                 "min_notional_quote_units": "1000000"},
        "warmup_bars": 0,
        "seed": "1",
    }


def _synthetic_run():
    """Drive the bot over a synthetic dip-and-recover tape; return orders."""
    hello = _synthetic_hello()
    state = makefun_bars.BarsState(hello)
    bot = DipBot()
    log = []
    base = 1_000_000_000
    for seq in range(40):
        bars = []
        for i, symbol in enumerate(sorted(state.symbols)):
            # SOL dips 4% over bars 6-12 then recovers; others drift flat.
            if symbol == "SOL" and 6 <= seq <= 12:
                close = base * (100 - (seq - 5)) // 100
            elif symbol == "SOL" and seq > 12:
                close = base * min(100, 93 + (seq - 12)) // 100
            else:
                close = base + i * 1000
            bars.append({"symbol": symbol, "o": str(close), "h": str(close),
                         "l": str(close), "c": str(close), "v": None,
                         "o_depth": ["9000000000000"],
                         "c_depth": ["9000000000000"]})
        batch = {"seq": seq, "t": seq * 3_600_000, "bars": bars,
                 "account": {"cash_quote_units": str(state.cash),
                             "positions": [
                                 {"symbol": s, "qty": str(h.qty),
                                  "cost_quote_units": str(h.cost)}
                                 for s, h in sorted(state.positions.items())],
                             "equity_quote_units": str(state.equity)}}
        state.apply_batch(batch)
        orders = bot.on_batch(state, batch)
        log.append({"seq": seq, "orders": orders})
        # Crude fills: buys become positions at close, sells clear them,
        # so exit logic sees a held name on later bars.
        for order in orders:
            if order["side"] == "buy":
                qty = order["notional_quote_units"] * 10 ** 6 // 100
                state.positions[order["symbol"]] = makefun_bars.Holding(
                    qty, order["notional_quote_units"])
                state.cash -= order["notional_quote_units"]
            else:
                state.positions.pop(order["symbol"], None)
    return log


def selftest() -> int:
    """Synthetic tape twice; the order logs must match byte for byte."""
    first = _synthetic_run()
    second = _synthetic_run()
    blob_a = json.dumps(first, sort_keys=True).encode("utf-8")
    blob_b = json.dumps(second, sort_keys=True).encode("utf-8")
    assert blob_a == blob_b, "synthetic runs disagree"
    buys = [o for row in first for o in row["orders"] if o["side"] == "buy"]
    sells = [o for row in first for o in row["orders"] if o["side"] == "sell"]
    assert buys, "the synthetic dip produced no buy"
    assert buys[0]["symbol"] == "SOL", "deepest dip should be bought first"
    report = {
        "batches": len(first),
        "buys": len(buys),
        "sells": len(sells),
        "digest": hashlib.sha256(blob_a).hexdigest()[:16],
        "long_digest": hashlib.sha256(blob_a).hexdigest(),
        "dip_bps": DIP_BPS,
        "take_profit_bps": TAKE_PROFIT_BPS,
        "stop_bps": STOP_BPS,
        "min_trades": MIN_TRADES,
        "max_held": MAX_HELD,
        "stake_bps": STAKE_BPS,
    }
    print("selftest ok:", json.dumps(report, sort_keys=True))
    return 0


def main(argv):
    if "--selftest" in argv:
        return selftest()
    bot = DipBot()
    makefun_bars.run(bot.on_batch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
