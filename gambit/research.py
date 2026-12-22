"""
The research program around the model: every bet is a test of a stated hypothesis.

  * Hypothesis registry (hypotheses.json): the standing theory. Each ledger row is tagged to
    one hypothesis (H1, H2, ...) and carries a one-line thesis and a 1-5 trust rating written
    before the bet. Results roll up by hypothesis and by trust, never by night.
  * Price cap: never lay more than a set price (default -200, i.e. 66.7% implied).
  * Sharp reference: the no-vig probability from sharp books / exchanges (Pinnacle, Novig,
    Kalshi...) next to the soft-book consensus, and EV of the best soft price against it.
  * Line snapshots: every fetch is stored with a timestamp, so each prop has an opening read
    (L-alpha) and a latest read (L-omega) and the path between them.

Prices in the ledger may be typed as cents (DK contracts: 1-99) or as American odds
(-150, +120); both are converted to implied cents so CLV is comparable across sources.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import price as PR

HYP_PATH = Path(__file__).with_name("hypotheses.json")
LEDGER_TAG_COLUMNS = ["hypothesis", "thesis", "trust"]
MIN_N = 30                      # below this a rollup is reported but not judged

# Sharp books and exchanges as The Odds API keys. Pinnacle lives in the eu region, the
# exchanges in us_ex; naming them as bookmakers fetches them alongside the soft books
# (up to 10 bookmakers cost the same as one region). Whether each one posts player props
# for a given game is not guaranteed: rows without a sharp read show p_sharp blank.
DEFAULT_SHARP = "pinnacle,novig"


# ---------------------------------------------------------------------------
# Hypotheses
# ---------------------------------------------------------------------------

def load_hypotheses(path: Path | None = None) -> dict:
    path = HYP_PATH if path is None else Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def hypothesis_options(hyps: dict) -> list[str]:
    """Labels for a select box: 'H1 · Opportunity shift', ..., plus 'untagged'."""
    return [f"{k} · {v.get('name', '')}" for k, v in hyps.items()] + ["untagged"]


def hypothesis_key(label: str) -> str:
    return "" if label == "untagged" else label.split(" · ")[0].strip()


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------

def to_implied_cents(x) -> float:
    """Cents (1-99) pass through; American odds (<= -100 or >= +100) become implied cents."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    if np.isnan(v):
        return np.nan
    if v <= -100 or v >= 100:
        return 100 * PR.american_to_prob(v)
    if 0 < v < 100:
        return v
    return np.nan


def cap_prob(cap_american: float) -> float:
    """-200 -> 0.6667: the most implied probability you are willing to pay."""
    return PR.american_to_prob(cap_american)


def within_cap_american(odds, cap_american: float | None) -> bool:
    """True when a sportsbook price is no worse than the cap (-150 passes a -200 cap, -250 does
    not, any plus price passes). A missing price passes: the cap cannot be checked."""
    if cap_american is None or odds is None or pd.isna(odds):
        return True
    return float(odds) > 0 or float(odds) >= cap_american


def within_cap_cents(price_c, cap_american: float | None) -> bool:
    """True when a DK contract's price plus fee is no more than the cap's implied probability."""
    if cap_american is None or price_c is None or pd.isna(price_c):
        return True
    q = float(price_c) / 100
    return q + PR.dk_fee(q) <= cap_prob(cap_american) + 1e-12


def apply_price_cap(df: pd.DataFrame, cap_american: float | None, mode: str) -> pd.DataFrame:
    """Keep rows within the cap. mode 'book' reads best_price (American), 'dk' reads price_c."""
    if df.empty or cap_american is None:
        return df
    if mode == "book":
        keep = df["best_price"].map(lambda x: within_cap_american(x, cap_american))
    else:
        keep = df["price_c"].map(lambda x: within_cap_cents(x, cap_american))
    return df[keep.astype(bool)]


# ---------------------------------------------------------------------------
# Sharp reference
# ---------------------------------------------------------------------------

def split_books(props: pd.DataFrame, sharp_keys: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(soft, sharp) rows of a parse_props frame, by The Odds API bookmaker key."""
    if props.empty or "book_key" not in props:
        return props, props.iloc[0:0]
    is_sharp = props["book_key"].isin(sharp_keys)
    return props[~is_sharp], props[is_sharp]


def attach_sharp(soft: pd.DataFrame, sharp: pd.DataFrame) -> pd.DataFrame:
    """Add the sharp no-vig P(over) to each soft consensus row, only where the sharp books post
    the same line (a different line is a different bet; it is shown as sharp_line, p blank)."""
    if soft is None or soft.empty:
        return soft
    out = soft.copy()
    out["p_sharp_over"], out["sharp_line"], out["sharp_books"], out["sharp_devig"] = np.nan, np.nan, 0, ""
    if sharp is None or sharp.empty:
        return out
    s = sharp.set_index(["player", "market"])
    for i, r in out.iterrows():
        k = (r["player"], r["market"])
        if k not in s.index:
            continue
        sr = s.loc[k]
        out.at[i, "sharp_line"] = sr["line"]
        out.at[i, "sharp_books"] = int(sr["n_books"])
        out.at[i, "sharp_devig"] = sr["devig"]
        if float(sr["line"]) == float(r["line"]):
            out.at[i, "p_sharp_over"] = float(sr["p_mkt_over"])
    return out


# ---------------------------------------------------------------------------
# Line snapshots: L-alpha (first read) to L-omega (latest read)
# ---------------------------------------------------------------------------

SNAP_COLUMNS = ["fetched_at", "week", "game", "player", "market", "line", "p_mkt_over",
                "best_over", "best_under", "n_books", "p_sharp_over"]


def snapshot_frame(props_by_game: dict, fetched_at: str, week: int) -> pd.DataFrame:
    """One row per (game, player, market) from a fetch: (away, home) -> consensus frame."""
    rows = []
    for (away, home), c in props_by_game.items():
        if c is None or c.empty:
            continue
        for r in c.itertuples(index=False):
            bo, bu = getattr(r, "best_over", None), getattr(r, "best_under", None)
            rows.append(dict(fetched_at=fetched_at, week=int(week), game=f"{away} @ {home}",
                             player=r.player, market=r.market, line=float(r.line),
                             p_mkt_over=round(float(r.p_mkt_over), 4),
                             best_over=bo[0] if isinstance(bo, tuple) else np.nan,
                             best_under=bu[0] if isinstance(bu, tuple) else np.nan,
                             n_books=int(r.n_books),
                             p_sharp_over=getattr(r, "p_sharp_over", np.nan)))
    return pd.DataFrame(rows, columns=SNAP_COLUMNS)


def append_snapshots(path: Path, snaps: pd.DataFrame) -> pd.DataFrame:
    """Append to a local CSV (git-ignored) and return everything stored."""
    path = Path(path)
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=SNAP_COLUMNS)
    allx = pd.concat([old, snaps], ignore_index=True) if len(snaps) else old
    allx.to_csv(path, index=False)
    return allx


def jitter(snaps: pd.DataFrame, p_step: float = 0.01) -> pd.DataFrame:
    """Per (week, game, player, market): opening and latest read, net move, the range in
    between, and how many times it moved. p is the soft consensus P(over) at the posted line,
    so a line change and a price change both show; read them together."""
    if snaps is None or snaps.empty:
        return pd.DataFrame()
    s = snaps.copy()
    s["fetched_at"] = pd.to_datetime(s["fetched_at"])
    s = s.sort_values("fetched_at")
    rows = []
    for (wk, game, player, market), d in s.groupby(["week", "game", "player", "market"], sort=False):
        line, p = d["line"].to_numpy(float), d["p_mkt_over"].to_numpy(float)
        moves = int(np.sum((np.diff(line) != 0) | (np.abs(np.diff(p)) >= p_step))) if len(d) > 1 else 0
        ps = d["p_sharp_over"].to_numpy(float)
        rows.append(dict(week=wk, game=game, player=player, market=market, n_snaps=len(d),
                         first_at=d["fetched_at"].iloc[0], last_at=d["fetched_at"].iloc[-1],
                         line_open=line[0], line_last=line[-1], line_move=line[-1] - line[0],
                         p_open=p[0], p_last=p[-1], p_move=p[-1] - p[0], p_range=p.max() - p.min(),
                         n_moves=moves,
                         p_sharp_last=ps[~np.isnan(ps)][-1] if np.any(~np.isnan(ps)) else np.nan))
    return pd.DataFrame(rows)


def side_move(side: str, line_move: float, p_move: float, p_step: float = 0.01) -> str:
    """Did the market move toward this side since the first read? For Over/Yes, a higher line
    or (same line) a higher P(over) is toward you; reversed for Under/No. A line move outranks
    a price move: the two are not on one scale, so they are not added. 'toward' means the
    market now agrees with you more than when you could first have bet: good for a bet placed
    early, already priced for a bet placed now."""
    if pd.isna(line_move) or pd.isna(p_move):
        return ""
    sign = 1 if side in ("Over", "Yes", "YES") else -1
    if line_move != 0:
        return "toward" if sign * line_move > 0 else "away"
    if abs(p_move) >= p_step:
        return "toward" if sign * p_move > 0 else "away"
    return "flat"


# ---------------------------------------------------------------------------
# Ledger rollups: grade the hypothesis, not the night
# ---------------------------------------------------------------------------

def ensure_ledger_columns(led: pd.DataFrame) -> pd.DataFrame:
    led = led.copy()
    for c in LEDGER_TAG_COLUMNS:
        if c not in led:
            led[c] = ""
    return led


def rollup(led: pd.DataFrame, by: str) -> pd.DataFrame:
    """n, CLV (implied cents) and hit rate against the price paid, per value of `by`.
    CLV = closing - entry in implied cents for the side bought (+ = beat the close).
    excess = hit rate - mean implied entry probability (+ = winning more than the price paid for)."""
    if led is None or led.empty or by not in led:
        return pd.DataFrame()
    d = led.copy()
    d["_g"] = d[by].fillna("").astype(str).str.strip().replace("", "untagged")
    d["_e"] = d["entry_price"].map(to_implied_cents) if "entry_price" in d else np.nan
    d["_c"] = d["closing_price"].map(to_implied_cents) if "closing_price" in d else np.nan
    d["_clv"] = d["_c"] - d["_e"]
    d["_y"] = pd.to_numeric(d.get("result"), errors="coerce")
    rows = []
    for g, x in d.groupby("_g"):
        clv = x["_clv"].dropna()
        gr = x.dropna(subset=["_y", "_e"])
        n_bets = int(x["_e"].notna().sum())
        hit = float(gr["_y"].mean()) if len(gr) else np.nan
        imp = float(gr["_e"].mean() / 100) if len(gr) else np.nan
        rows.append({by: g, "bets": n_bets, "with_close": len(clv),
                     "mean_clv_c": round(float(clv.mean()), 2) if len(clv) else np.nan,
                     "se_clv_c": round(float(clv.std(ddof=1) / np.sqrt(len(clv))), 2) if len(clv) > 1 else np.nan,
                     "graded": len(gr), "hit_rate": round(hit, 3) if len(gr) else np.nan,
                     "implied": round(imp, 3) if len(gr) else np.nan,
                     "excess": round(hit - imp, 3) if len(gr) else np.nan,
                     "status": "too few to judge" if max(len(clv), len(gr)) < MIN_N else "testable"})
    return pd.DataFrame(rows).sort_values(by).reset_index(drop=True)
