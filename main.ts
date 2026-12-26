// Hourly Solana rotation bot for the agent-fun/bars-replay/v1 replay.
//
// Idea: the scored window is short (72 hourly bars) and the bar to beat is an
// equal-weight buy-and-hold of all seven symbols. Holding everything all the
// time therefore cannot win; the edge has to come from (a) concentrating in
// the few symbols that are actually trending up, and (b) sitting in cash
// when nothing is. So every 8 bars this bot ranks the universe by a
// volatility-adjusted blend of 6h/12h/18h momentum, keeps only symbols with
// positive blended momentum that also trade above their slow EMA, holds at
// most three of them sized inversely to recent volatility (never above the
// 25% weight cap), and scales total exposure by market breadth. Between
// rebalances, per-position stop / trailing-stop exits and an equity
// drawdown de-risk rule protect the 25% max-drawdown guardrail. A no-trade
// band plus rank hysteresis keep turnover (and the 10bps fee + slippage)
// from eating the edge.
//
// Deterministic: no clock, no randomness, no network, no environment reads.
// Ties break on symbol name, so two runs emit byte-identical replies.

import { runBars, type BarsState, type OrderInput } from './vendor/makefun-bars.ts';

const FIRST_DECISION_BAR = 10; // tradable bars of history before first entry
const REBALANCE_EVERY = 8;
const MAX_HOLDINGS = 3;
const HYSTERESIS_RANKS = 2; // a held symbol may slip this far past the cut and stay
const MAX_WEIGHT = 0.25; // mirrors caps.max_weight_bps = 2500
const NO_TRADE_BAND = 0.05; // ignore target-weight changes smaller than 5% of equity
const STOP_LOSS = 0.06; // exit a position down 6% from its entry reference
const TRAILING_STOP = 0.05; // exit a position 5% below its best close since entry
const COOLDOWN_BARS = 6; // bars a stopped-out symbol stays unbuyable
const MAX_SLIPPAGE_BPS = 400;

interface SymbolStats {
  symbol: string;
  score: number; // volatility-adjusted blended momentum
  blend: number; // raw blended momentum (fraction)
  vol: number; // hourly log-return stdev over the recent window
  aboveTrend: boolean;
}

/** Close history per symbol, oldest first, as plain numbers (ratios only). */
const closes = new Map<string, number[]>();
/** Entry reference close and best close since entry, per held symbol. */
const entryRef = new Map<string, number>();
const peakClose = new Map<string, number>();
/** Symbol -> first tradable bar index at which it may be bought again. */
const cooldownUntil = new Map<string, number>();
/** Target weights whose buys wait for this bar's sells to settle. */
let pendingBuys: Map<string, number> | null = null;
let equityPeak = 0;
/** Filled trades so far, counted from the harness's own fill reports. */
let filledTrades = 0;
const MIN_TRADES = 8; // guardrail: fewer trades ranks below every qualifier
const INSURANCE_BAR = 40; // tradable bar by which the minimum must be in reach
const INSURANCE_WEIGHT = 0.1; // small forced position: guardrail first, PnL second

function momentum(h: number[], lookback: number): number {
  const l = Math.min(lookback, h.length - 1);
  if (l < 2) return 0;
  return h[h.length - 1] / h[h.length - 1 - l] - 1;
}

function recentVol(h: number[]): number {
  const start = Math.max(1, h.length - 18);
  const rets: number[] = [];
  for (let i = start; i < h.length; i++) rets.push(Math.log(h[i] / h[i - 1]));
  if (rets.length < 3) return 0.008;
  const mean = rets.reduce((a, b) => a + b, 0) / rets.length;
  const variance = rets.reduce((a, b) => a + (b - mean) * (b - mean), 0) / rets.length;
  return Math.max(Math.sqrt(variance), 0.003);
}

function slowEma(h: number[]): number {
  const n = Math.min(18, h.length);
  const k = 2 / (n + 1);
  let e = h[0];
  for (let i = 1; i < h.length; i++) e = k * h[i] + (1 - k) * e;
  return e;
}

function rankSymbols(state: BarsState): SymbolStats[] {
  const stats: SymbolStats[] = [];
  for (const { symbol } of state.hello.symbols) {
    const h = closes.get(symbol);
    if (!h || h.length < 4 || state.close(symbol) === null) continue;
    const blend = 0.25 * momentum(h, 6) + 0.35 * momentum(h, 12) + 0.4 * momentum(h, 18);
    const vol = recentVol(h);
    stats.push({
      symbol,
      score: blend / vol,
      blend,
      vol,
      aboveTrend: h[h.length - 1] > slowEma(h),
    });
  }
  // Best first; symbol name breaks ties so the order is fully deterministic.
  stats.sort((a, b) => b.score - a.score || (a.symbol < b.symbol ? -1 : 1));
  return stats;
}

/** Current position value as a fraction of equity. */
function currentWeight(state: BarsState, symbol: string): number {
  if (state.equity === 0n) return 0;
  const qty = state.positions.get(symbol)?.qty ?? 0n;
  if (qty === 0n) return 0;
  return Number(state.value(symbol, qty)) / Number(state.equity);
}

/**
 * Turn target weights into orders. Sells go out first and alone: a sell's
 * proceeds cannot fund a buy in the same reply, so when anything is sold the
 * buys are deferred one bar (pendingBuys) and sized then against real cash.
 */
function ordersForTargets(state: BarsState, targets: Map<string, number>): OrderInput[] {
  const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
  const sells: OrderInput[] = [];
  for (const [symbol, pos] of state.positions) {
    const cur = currentWeight(state, symbol);
    const tgt = targets.get(symbol) ?? 0;
    if (cur - tgt < NO_TRADE_BAND && tgt > 0) continue; // close enough; save the fee
    if (cur <= tgt) continue;
    const sellFraction = Math.min(1, (cur - tgt) / cur);
    let qty = (pos.qty * BigInt(Math.round(sellFraction * 1_000_000))) / 1_000_000n;
    if (qty > pos.qty) qty = pos.qty;
    if (qty === 0n) continue;
    if (state.value(symbol, qty) < minNotional && qty < pos.qty) continue;
    sells.push({ side: 'sell', symbol, qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
    if (tgt === 0) {
      entryRef.delete(symbol);
      peakClose.delete(symbol);
    }
  }
  if (sells.length > 0) {
    pendingBuys = targets;
    return sells;
  }
  return buyOrders(state, targets);
}

function buyOrders(state: BarsState, targets: Map<string, number>): OrderInput[] {
  const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
  const orders: OrderInput[] = [];
  let cashLeft = state.cash;
  // Largest target first so cash contention resolves deterministically.
  const entries = [...targets.entries()].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));
  for (const [symbol, tgt] of entries) {
    const cur = currentWeight(state, symbol);
    const gap = tgt - cur;
    if (gap < NO_TRADE_BAND && cur > 0) continue;
    if (gap <= 0) continue;
    let spend = BigInt(Math.floor(gap * Number(state.equity)));
    const room = state.weightRoom(symbol);
    if (spend > room) spend = room;
    if (spend > cashLeft) spend = cashLeft;
    if (spend < minNotional) continue;
    orders.push({ side: 'buy', symbol, notional_quote_units: spend, max_slippage_bps: MAX_SLIPPAGE_BPS });
    cashLeft -= spend;
    if (!entryRef.has(symbol)) {
      const h = closes.get(symbol);
      if (h && h.length > 0) {
        entryRef.set(symbol, h[h.length - 1]);
        peakClose.set(symbol, h[h.length - 1]);
      }
    }
  }
  return orders;
}

function rebalance(state: BarsState, tradableBar: number): OrderInput[] {
  const ranked = rankSymbols(state);
  if (ranked.length === 0) return [];
  const breadth = ranked.filter((s) => s.blend > 0).length / ranked.length;
  const rankOf = new Map(ranked.map((s, i) => [s.symbol, i]));

  const chosen: SymbolStats[] = [];
  for (const s of ranked) {
    if (chosen.length >= MAX_HOLDINGS) break;
    if (s.blend <= 0.0015 || !s.aboveTrend) continue; // cash beats a flat/down trend
    if ((cooldownUntil.get(s.symbol) ?? -1) > tradableBar) continue;
    chosen.push(s);
  }
  // Hysteresis: keep a held symbol that only just missed the cut, rather
  // than paying two fees to swap it for a near-identical score.
  for (const symbol of state.positions.keys()) {
    if (chosen.length >= MAX_HOLDINGS) break;
    if (chosen.some((s) => s.symbol === symbol)) continue;
    const s = ranked.find((r) => r.symbol === symbol);
    if (!s) continue;
    if ((rankOf.get(symbol) ?? 99) < MAX_HOLDINGS + HYSTERESIS_RANKS && s.blend > -0.005) {
      chosen.push(s);
    }
  }

  const equity = Number(state.equity);
  const drawdown = equityPeak > 0 ? 1 - equity / equityPeak : 0;
  if (chosen.length === 0 || drawdown > 0.18) {
    return ordersForTargets(state, new Map()); // all cash
  }

  // Exposure follows breadth: full size only when most of the universe is
  // rising; half size again if equity is already 10% below its peak.
  let exposure = 0.45 + 0.55 * breadth;
  if (drawdown > 0.1) exposure *= 0.5;

  const invVol = chosen.map((s) => 1 / s.vol);
  const invTotal = invVol.reduce((a, b) => a + b, 0);
  const targets = new Map<string, number>();
  chosen.forEach((s, i) => {
    targets.set(s.symbol, Math.min(MAX_WEIGHT, (exposure * invVol[i]) / invTotal));
  });
  return ordersForTargets(state, targets);
}

/** Stop / trailing-stop exits, checked every bar between rebalances. */
function stopExits(state: BarsState, tradableBar: number): OrderInput[] {
  const orders: OrderInput[] = [];
  for (const [symbol, pos] of state.positions) {
    const h = closes.get(symbol);
    if (!h || h.length === 0) continue;
    const px = h[h.length - 1];
    if (!entryRef.has(symbol)) {
      entryRef.set(symbol, px);
      peakClose.set(symbol, px);
      continue;
    }
    peakClose.set(symbol, Math.max(peakClose.get(symbol) ?? px, px));
    const fromEntry = px / entryRef.get(symbol)! - 1;
    const fromPeak = px / peakClose.get(symbol)! - 1;
    if (fromEntry <= -STOP_LOSS || fromPeak <= -TRAILING_STOP) {
      orders.push({ side: 'sell', symbol, qty: pos.qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
      cooldownUntil.set(symbol, tradableBar + COOLDOWN_BARS);
      entryRef.delete(symbol);
      peakClose.delete(symbol);
    }
  }
  return orders;
}

/**
 * Guardrail insurance. In a flat or falling window the trend filter can
 * legitimately keep the bot in cash for days — good for PnL, fatal for the
 * minimum-8-trades guardrail, which ranks a short entry below every
 * qualifier. So once the window is well advanced (bar 40 of a 72-bar final)
 * and filled trades are still short, take small positions in the
 * least-bad ranked symbols regardless of trend, and rotate once more later
 * if still short. Sized at 10% so the insurance itself cannot wreck PnL or
 * the drawdown guardrail.
 */
function insuranceTrades(state: BarsState, tradableBar: number): OrderInput[] | null {
  if (filledTrades >= MIN_TRADES) return null;
  if (tradableBar < INSURANCE_BAR) return null;
  const ranked = rankSymbols(state);
  if (ranked.length === 0) return null;
  const shortfall = MIN_TRADES - filledTrades;
  const unheld = ranked.filter((s) => !state.positions.has(s.symbol));
  if (unheld.length > 0 && state.positions.size < MAX_HOLDINGS + 2) {
    const targets = new Map<string, number>();
    for (const symbol of state.positions.keys()) targets.set(symbol, currentWeight(state, symbol));
    for (const s of unheld.slice(0, Math.min(shortfall, 3))) targets.set(s.symbol, INSURANCE_WEIGHT);
    const orders = buyOrders(state, targets);
    return orders.length > 0 ? orders : null;
  }
  // Everything ranked is already held: sell the weakest holding so a later
  // bar can re-enter and complete the count.
  if (tradableBar >= INSURANCE_BAR + 12 && state.positions.size > 0) {
    const weakest = [...ranked].reverse().find((s) => state.positions.has(s.symbol));
    if (weakest) {
      const pos = state.positions.get(weakest.symbol)!;
      entryRef.delete(weakest.symbol);
      peakClose.delete(weakest.symbol);
      return [{ side: 'sell', symbol: weakest.symbol, qty: pos.qty, max_slippage_bps: MAX_SLIPPAGE_BPS }];
    }
  }
  return null;
}

await runBars({
  onBatch(state, batch) {
    for (const fill of batch.fills) if (fill.status === 'filled') filledTrades++;
    for (const { symbol } of state.hello.symbols) {
      const c = state.close(symbol);
      if (c === null) continue;
      const h = closes.get(symbol) ?? [];
      h.push(Number(c));
      closes.set(symbol, h);
    }
    equityPeak = Math.max(equityPeak, Number(state.equity));
    if (state.warmingUp) return []; // build history; orders would be rejected

    const tradableBar = batch.seq - state.warmupBars;

    if (pendingBuys !== null) {
      const targets = pendingBuys;
      pendingBuys = null;
      return buyOrders(state, targets);
    }

    const insurance = insuranceTrades(state, tradableBar);
    if (insurance !== null) return insurance;

    const isRebalance =
      tradableBar >= FIRST_DECISION_BAR &&
      (tradableBar - FIRST_DECISION_BAR) % REBALANCE_EVERY === 0;
    if (isRebalance) return rebalance(state, tradableBar);
    if (tradableBar >= FIRST_DECISION_BAR) return stopExits(state, tradableBar);
    return [];
  },
});
