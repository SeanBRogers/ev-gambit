"""
Slate scanner: simulate every open game of a week, price each player's posted lines, rank the gaps.

The Slate tab simulates one game with hand-set inputs. The scanner runs the same model on every
game with the same defaults the Slate tab starts from:
  * outs  = this week's Out/Doubtful report + weekly roster status (IR, PUP, suspended...)
  * QB    = the active QB with the most recency-weighted dropbacks; other QBs sit
  * every other skill player plays in each simulation with his fitted P(plays)
  * spread/total from the sportsbook consensus when fetched, else nflverse's schedule line
  * wind from the kickoff forecast for open-air games (0 under a roof or on failure, flagged)

Prices come from either
  * sportsbook player-prop lines (The Odds API, needs a key): each book's two sides are de-vigged
    proportionally and averaged across books -> market probability; or
  * a CSV of DraftKings Predictions contract prices you paste in: EV per contract after DK's fee.

Ranking is by the model's edge over the market. A very large edge is far more often a model
error (a role change the shares have not caught up with, a stale injury input) than a market
error, so anything above the review threshold goes to a separate queue, not the top list.
"""

from __future__ import annotations

import math
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import requests

from . import availability as A
from . import calibrate as C
from . import data as D
from . import model as M
from . import price as PR
from . import weather as W

ODDS_BASE = "https://api.the-odds-api.com/v4"
SPORT = "americanfootball_nfl"

# The Odds API market key -> model market key (also the calibration key)
ODDS_MARKETS = {
    "player_rush_yds": "rush_yds",
    "player_receptions": "receptions",
    "player_reception_yds": "rec_yds",
    "player_pass_yds": "pass_yds",
    "player_anytime_td": "anytime_td",
}
SIM_KEY = {"rush_yds": "rush_yds", "receptions": "receptions", "rec_yds": "rec_yds",
           "pass_yds": "pass_yds", "anytime_td": "tds"}
MARKET_LABEL = {"rush_yds": "Rushing yards", "receptions": "Receptions", "rec_yds": "Receiving yards",
                "pass_yds": "Passing yards", "anytime_td": "Anytime TD"}
LABEL_MARKET = {v.lower(): k for k, v in MARKET_LABEL.items()} | {k: k for k in MARKET_LABEL}

# Optional per-market lean to subtract from P(over), as {market: float} or
# {market: {group: float}}. The scanner no longer ships a fixed table: the v3.2 holdout leans
# were measured on the old share model, and the Top 20 tab now uses a calibration fit on
# contested rows (calibration_contested.json) instead.

# Default books for the sportsbook board (The Odds API keys; Caesars is williamhill_us).
# Up to 10 bookmakers cost the same as one region per market.
DEFAULT_BOOKS = "draftkings,fanduel,betmgm,williamhill_us,fanatics"


def bias_for(bias: dict | None, market: str, group: str) -> float:
    """Lean to subtract from P(over) for this market and position group (0 when not covered).
    Accepts {market: float} as well as {market: {group: float}}."""
    b = (bias or {}).get(market, 0.0)
    return float(b.get(group, 0.0)) if isinstance(b, dict) else float(b)


def credits_per_fetch(n_games: int, n_markets: int, regions: str, bookmakers: str | None) -> int:
    """Props cost markets x regions per event; with bookmakers, each group of 10 counts as a region."""
    n_reg = math.ceil(len([b for b in bookmakers.split(",") if b.strip()]) / 10) if bookmakers \
        else len(regions.split(","))
    return n_games * n_markets * n_reg

# The Odds API team names -> nflverse abbreviations
TEAM_ABBR = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL",
    "Buffalo Bills": "BUF", "Carolina Panthers": "CAR", "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL",
    "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX",
    "Kansas City Chiefs": "KC", "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC",
    "Los Angeles Rams": "LA", "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN",
    "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT",
    "San Francisco 49ers": "SF", "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN", "Washington Commanders": "WAS",
}

_SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b")


def norm_name(name: str) -> str:
    """Lowercase ASCII, no punctuation or generational suffix: 'D.K. Metcalf' == 'DK Metcalf',
    'Kenneth Walker III' == 'Kenneth Walker'."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s.replace("-", " "))
    s = _SUFFIX.sub("", s)
    return " ".join(s.split())


def redact(text: str, key: str | None) -> str:
    """Hide an API key in a URL or message."""
    text = re.sub(r"(apiKey=)[^&\s]+", r"\1***", str(text))
    return text.replace(key, "***") if key else text


def looks_like_odds_key(key: str) -> bool:
    """The Odds API keys are 32 hex characters."""
    return bool(re.fullmatch(r"[0-9a-fA-F]{32}", key.strip()))


def american_profit(odds: float) -> float:
    """Profit per $1 staked at American odds."""
    return odds / 100.0 if odds > 0 else 100.0 / -odds


# ---------------------------------------------------------------------------
# Game inputs with the Slate tab's defaults
# ---------------------------------------------------------------------------

def out_reasons(inj: pd.DataFrame, rstat: pd.DataFrame, week: int) -> dict:
    """player_id -> why he is out by default (same rule as the Slate tab)."""
    wk = inj[(inj["week"] == week) & inj["report_status"].isin(["Out", "Doubtful"])]
    reasons = {pid: f"report: {s}" for pid, s in zip(wk["gsis_id"], wk["report_status"])}
    for pid, s in D.unavailable_ids(rstat, int(week)).items():
        reasons.setdefault(pid, f"roster: {s}")
    return reasons


def game_wind(g: pd.Series, home_stadium: dict, weather_fn=None) -> tuple[float, str]:
    """Wind at kickoff with the Slate tab's roof rules. weather_fn=None skips the forecast."""
    roof = g["roof"] if isinstance(g["roof"], str) else "unknown"
    if roof in W.INDOOR:
        return 0.0, f"roof {roof}"
    if roof == "unknown" and g["stadium_id"] in W.RETRACTABLE:
        return 0.0, "retractable roof, assumed closed"
    if weather_fn is None:
        return 0.0, "forecast skipped: wind 0"
    for _ in range(2):          # Open-Meteo read timeouts are usually transient
        wx = weather_fn(g["home_team"], g["stadium_id"], g["gameday"], g["gametime"],
                        home_stadium.get(g["home_team"]))
        if "error" not in wx:
            break
    if "error" in wx:
        return 0.0, "forecast failed: wind 0"
    return float(wx["wind_mph"]), f"{wx['wind_mph']:.0f} mph forecast"


def default_inputs(stv: M.State, g: pd.Series, spread_line: float, total_line: float, wind: float,
                   reasons: dict, inj_week: pd.DataFrame, snaps: pd.DataFrame,
                   av_model: A.Availability | None, season: int, week: int,
                   active: set | None = None, recently_out: set | None = None) -> tuple[dict, dict]:
    """team -> GameInputs with the Slate tab's defaults (spread_line: + = home favored), plus
    team -> notes.

    One difference from the Slate tab, where returning players are added by hand: a skill player
    not in the team's recent games but not ruled out (e.g. back from IR) is added here, and plays
    with his estimated probability, which is low for a player who missed the last game. A
    returning QB with more weighted dropbacks than the default starter is not guessed at: the
    team is flagged qb_uncertain and its rows go to Wait. A player counts as returning only if
    he is on the team's active roster this week (`active`: (team, player_id) with status ACT)
    AND was inactive or on a reserve list in at least one of the previous three weeks
    (`recently_out`). Active-all-along players absent from offensive snaps (special-teams-only
    backs, for one) are not added.
    """
    P = stv.players
    out, notes = {}, {}
    for team, home in [(g["away_team"], False), (g["home_team"], True)]:
        roster = stv.roster.get(team, [])
        returning = P[(P["team"] == team) & P["group"].isin(["QB", "RB", "WR", "TE"])
                      & ~P.index.isin(roster) & (P["last_t"] >= (season - 1) * 20)
                      & ~P.index.isin(list(reasons))]
        returning = returning[[(team, p) in (active or set()) and (team, p) in (recently_out or set())
                               for p in returning.index]]
        adds = [p for p in returning.index if P.loc[p, "group"] != "QB"]
        ret_qbs = [p for p in returning.index if P.loc[p, "group"] == "QB"]
        outs = [p for p in roster if p in reasons]
        qbs = sorted([p for p in roster if P.loc[p, "group"] == "QB" and p not in outs],
                     key=lambda p: -P.loc[p, "n_db"])
        qb = qbs[0] if qbs else None
        outs += qbs[1:]
        note = {"qb": P.loc[qb, "name"] if qb else None, "qb_uncertain": None,
                "adds": [P.loc[p, "name"] for p in adds],
                "outs": [f"{P.loc[p, 'name']} ({reasons[p]})" for p in roster if p in reasons]}
        top_ret = max(ret_qbs, key=lambda p: P.loc[p, "n_db"], default=None)
        if qb is None or (top_ret is not None and P.loc[top_ret, "n_db"] > P.loc[qb, "n_db"]):
            note["qb_uncertain"] = (f"{P.loc[top_ret, 'name']} is off the injury lists but has not played "
                                    f"recently; the default starter is {note['qb']}") if top_ret else "no active QB"
        avail = {}
        cand = [p for p in roster + adds if p not in outs and P.loc[p, "group"] != "QB"]
        if cand and av_model is not None:
            f = A.week_frame(snaps, inj_week, team, season, int(week), players=cand)
            avail = dict(zip(f.index, av_model.prob(f)))
        imp = D.implied_points(spread_line, total_line, home)
        opp = g["away_team"] if home else g["home_team"]
        out[team] = M.GameInputs(team, opp, imp, spread_line if home else -spread_line, wind,
                                 tuple(outs), qb, tuple(adds), avail)
        notes[team] = note
    return out, notes


@dataclass
class GameSim:
    key: tuple                  # (away, home)
    label: str
    spread_line: float          # + = home favored (nflverse convention)
    total_line: float
    line_source: str
    wind: float
    wind_note: str
    sims: dict = field(default_factory=dict)   # team -> simulate_team output
    notes: dict = field(default_factory=dict)  # team -> default QB, outs, adds, qb_uncertain


def simulate_slate(stv: M.State, games: pd.DataFrame, inj: pd.DataFrame, rstat: pd.DataFrame,
                   snaps: pd.DataFrame, av_model, season: int, week: int, n: int = 5000,
                   line_overrides: dict | None = None, weather_fn=None, home_stadium: dict | None = None,
                   progress=None) -> list[GameSim]:
    """Simulate every game in `games`. line_overrides: (away, home) -> (spread_line, total_line)."""
    reasons = out_reasons(inj, rstat, week)
    inj_week = inj[inj["week"] == week]
    rw = rstat[(rstat["week"] == week) & (rstat["status"] == "ACT")]
    active = set(zip(rw["team"], rw["gsis_id"]))
    prev = rstat[(rstat["week"] >= week - 3) & (rstat["week"] < week) & (rstat["status"] != "ACT")]
    recently_out = set(zip(prev["team"], prev["gsis_id"]))
    home_stadium = home_stadium or {}
    out = []
    rows = list(games.iterrows())
    with ThreadPoolExecutor(max_workers=8) as ex:       # forecasts in parallel: one slow call, not 16
        winds = list(ex.map(lambda r: game_wind(r[1], home_stadium, weather_fn), rows))
    for i, (_, g) in enumerate(rows):
        key = (g["away_team"], g["home_team"])
        if line_overrides and key in line_overrides:
            spread, total = line_overrides[key]
            src = "sportsbook consensus"
        else:
            spread, total = g["spread_line"], g["total_line"]
            src = "nflverse schedule"
        label = f"{key[0]} @ {key[1]}"
        if pd.isna(spread) or pd.isna(total):
            out.append(GameSim(key, label, np.nan, np.nan, "no line yet", 0.0, "", {}))
            continue
        wind, wnote = winds[i]
        gis, notes = default_inputs(stv, g, float(spread), float(total), wind, reasons, inj_week, snaps,
                                    av_model, season, week, active, recently_out)
        seed = int(week) * 1000 + i * 10
        sims = {t: M.simulate_team(stv, gi, n=n, seed=seed + j) for j, (t, gi) in enumerate(gis.items())}
        out.append(GameSim(key, label, float(spread), float(total), src, wind, wnote, sims, notes))
        if progress:
            progress((i + 1) / len(rows), label)
    return out


def model_index(stv: M.State, slate: list[GameSim]) -> dict:
    """(away, home) -> {normalized name: (team, player_id)} over simulated players."""
    idx = {}
    for gs in slate:
        d = {}
        for team, sims in gs.sims.items():
            for pid in sims:
                if pid != "meta":
                    d[norm_name(stv.players.loc[pid, "name"])] = (team, pid)
        idx[gs.key] = d
    return idx


def games_table(slate: list[GameSim]) -> pd.DataFrame:
    rows = []
    for gs in slate:
        a, h = gs.key
        na, nh = gs.notes.get(a, {}), gs.notes.get(h, {})
        flag = "; ".join(f"{t}: {n['qb_uncertain']}" for t, n in gs.notes.items() if n.get("qb_uncertain"))
        rows.append(dict(game=gs.label, spread=(f"{h} {-gs.spread_line:+.1f}" if gs.sims else "—"),
                         total=gs.total_line, lines=gs.line_source, wind=gs.wind_note,
                         qbs=f"{na.get('qb')} / {nh.get('qb')}" if gs.sims else "",
                         added=", ".join(na.get("adds", []) + nh.get("adds", [])), flag=flag))
    return pd.DataFrame(rows)


ROLE_STAT = {   # market -> (model sample keys summed, box-score columns summed)
    "rush_yds": (("rush_att",), ("carries",)),
    "receptions": (("targets",), ("targets",)),
    "rec_yds": (("targets",), ("targets",)),
    "pass_yds": (("pass_att",), ("attempts",)),
    "anytime_td": (("rush_att", "targets"), ("carries", "targets")),
}


def recent_volume(stats: pd.DataFrame, season: int, week: int, last_n: int = 4) -> pd.DataFrame:
    """Per player: mean carries / targets / attempts over his last `last_n` games played
    before (season, week)."""
    s = stats.copy()
    t = s["season"] * 20 + s["week"]
    s = s[t < season * 20 + week].assign(_t=t)
    cols = ["carries", "targets", "attempts"]
    for c in cols:
        s[c] = pd.to_numeric(s.get(c), errors="coerce").fillna(0)
    s = s.sort_values("_t").groupby("player_id").tail(last_n)
    return s.groupby("player_id")[cols].mean()


def role_check(sp: dict, market: str, pid: str, recent: pd.DataFrame | None,
               low: float = 0.75, high: float = 1.33, min_recent: float = 3.0) -> tuple:
    """(model volume, recent volume, flag text or None). Flags a line whose simulated volume
    is far from what the player has actually been getting: the share model lags role changes."""
    if recent is None or pid not in recent.index:
        return np.nan, np.nan, None
    mk, rk = ROLE_STAT[market]
    vals = [M.own_samples(sp, k) for k in mk]
    if any(v is None for v in vals):
        return np.nan, np.nan, None
    mv = float(sum(v.mean() for v in vals))
    rv = float(sum(recent.loc[pid, c] for c in rk))
    if rv < min_recent:
        return mv, rv, None
    ratio = mv / rv
    label = {"rush_yds": "carries", "pass_yds": "attempts", "anytime_td": "touches"}.get(market, "targets")
    if ratio < low or ratio > high:
        return mv, rv, f"role: model {mv:.1f} {label} vs {rv:.1f} last 4"
    return mv, rv, None


def model_prob(sims_player: dict, market: str, line: float, cal: dict | None, use_cal: bool) -> float | None:
    """P(stat >= line) from the sims in which the player plays (props void when he sits)."""
    x = M.own_samples(sims_player, SIM_KEY[market])
    if x is None or len(x) == 0:
        return None
    thr = 1 if market == "anytime_td" else line
    p = PR.prob_at_least(x, thr)
    return float(C.apply(p, market, cal)) if use_cal else p


# ---------------------------------------------------------------------------
# The Odds API
# ---------------------------------------------------------------------------

@dataclass
class OddsClient:
    api_key: str
    regions: str = "us"
    bookmakers: str | None = None
    timeout: float = 15.0
    used: int | None = None
    remaining: int | None = None
    last_cost: int = 0
    calls: int = 0

    def _get(self, path: str, **params):
        params = {"apiKey": self.api_key, **{k: v for k, v in params.items() if v is not None}}
        r = requests.get(f"{ODDS_BASE}{path}", params=params, timeout=self.timeout)
        self.calls += 1
        if r.status_code >= 400:
            # never echo the key: requests' own message includes the full URL
            raise requests.HTTPError(f"{r.status_code} {r.reason} for {redact(r.url, self.api_key)}")
        h = r.headers
        if h.get("x-requests-remaining") is not None:
            self.remaining = int(float(h["x-requests-remaining"]))
            self.used = int(float(h.get("x-requests-used", 0)))
            self.last_cost += int(float(h.get("x-requests-last", 0)))
        r.raise_for_status()
        return r.json()

    def _where(self):
        # bookmakers, when given, takes the place of regions
        return dict(bookmakers=self.bookmakers) if self.bookmakers else dict(regions=self.regions)

    def events(self) -> list:
        return self._get(f"/sports/{SPORT}/events")

    def game_lines(self) -> list:
        return self._get(f"/sports/{SPORT}/odds", markets="spreads,totals", oddsFormat="american",
                         **self._where())

    def event_props(self, event_id: str, markets: list[str]) -> dict:
        return self._get(f"/sports/{SPORT}/events/{event_id}/odds", markets=",".join(markets),
                         oddsFormat="american", **self._where())


def match_events(events: list, slate: list[GameSim], gamedays: dict) -> dict:
    """(away, home) -> event id. A team pair can recur (next meeting), so take the event closest
    to that game's date."""
    out, best = {}, {}
    for ev in events:
        key = (TEAM_ABBR.get(ev.get("away_team")), TEAM_ABBR.get(ev.get("home_team")))
        if key not in gamedays:
            continue
        gap = abs((pd.Timestamp(ev["commence_time"]).tz_convert("America/New_York").normalize().tz_localize(None)
                   - pd.Timestamp(gamedays[key])).days)
        if gap <= 3 and gap < best.get(key, 99):
            out[key], best[key] = ev["id"], gap
    return out


def consensus_game_lines(odds: list) -> dict:
    """(away, home) -> (spread_line, total_line) from book medians. spread_line: + = home favored."""
    out = {}
    for ev in odds:
        key = (TEAM_ABBR.get(ev.get("away_team")), TEAM_ABBR.get(ev.get("home_team")))
        home_pts, totals = [], []
        for bk in ev.get("bookmakers", []):
            for mk in bk.get("markets", []):
                if mk["key"] == "spreads":
                    for o in mk["outcomes"]:
                        if o.get("name") == ev["home_team"] and o.get("point") is not None:
                            home_pts.append(float(o["point"]))
                elif mk["key"] == "totals":
                    for o in mk["outcomes"]:
                        if o.get("name") == "Over" and o.get("point") is not None:
                            totals.append(float(o["point"]))
        if None not in key and home_pts and totals:
            out[key] = (-float(np.median(home_pts)), float(np.median(totals)))
    return out


def parse_props(event: dict) -> pd.DataFrame:
    """Long table: book (title), book_key (The Odds API key), market, player, side
    (Over/Under/Yes/No), point, price (American)."""
    rows = []
    for bk in event.get("bookmakers", []):
        for mk in bk.get("markets", []):
            market = ODDS_MARKETS.get(mk["key"])
            if market is None:
                continue
            for o in mk.get("outcomes", []):
                player = o.get("description")
                if not player or o.get("price") is None:
                    continue
                rows.append(dict(book=bk.get("title", bk.get("key")), book_key=bk.get("key", ""), market=market,
                                 player=player, side=o.get("name"), point=o.get("point"), price=float(o["price"])))
    return pd.DataFrame(rows, columns=["book", "book_key", "market", "player", "side", "point", "price"])


def consensus_props(props: pd.DataFrame) -> pd.DataFrame:
    """One row per (player, market) at the line most books post.

    Two-sided lines: each book's pair is de-vigged proportionally, then averaged across books.
    Anytime TD posted Yes-only: the market probability is the average implied Yes price with the
    vig left in, so the edge on Yes is understated (conservative) and No is not offered.
    """
    if props.empty:
        return pd.DataFrame()
    p = props.copy()
    p["imp"] = p["price"].map(PR.american_to_prob)
    p["side"] = p["side"].replace({"Yes": "Over", "No": "Under"})
    p["point"] = np.where(p["market"] == "anytime_td", 0.5, p["point"])
    p = p.dropna(subset=["point"])
    rows = []
    for (player, market), d in p.groupby(["player", "market"]):
        books_any = d["book"].nunique()
        books_at = d.groupby("point")["book"].nunique()
        if books_at.empty:
            continue
        top = books_at[books_at == books_at.max()].index
        point = float(np.median(top)) if len(top) % 2 else float(sorted(top)[len(top) // 2])
        d = d[d["point"] == point]
        pairs = d.pivot_table(index="book", columns="side", values=["imp", "price"], aggfunc="first")
        has_over = ("imp", "Over") in pairs.columns
        has_under = ("imp", "Under") in pairs.columns
        two = pairs.dropna() if (has_over and has_under) else pd.DataFrame()
        if len(two):
            ov, un = two[("imp", "Over")], two[("imp", "Under")]
            p_over = float((ov / (ov + un)).mean())
            devig = "two-sided"
            n_books = len(two)
        elif has_over:
            p_over = float(pairs[("imp", "Over")].dropna().mean())
            devig = "one-sided (vig in)"
            n_books = int(pairs[("imp", "Over")].notna().sum())
        else:
            continue
        best = {}
        for side in ("Over", "Under"):
            if ("price", side) in pairs.columns:
                s = pairs[("price", side)].dropna()
                if len(s):
                    b = s.map(american_profit).idxmax()
                    best[side] = (float(s[b]), b)
        rows.append(dict(player=player, market=market, line=point, p_mkt_over=p_over, devig=devig,
                         n_books=n_books, books_any=books_any, best_over=best.get("Over"), best_under=best.get("Under")))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Scoring and ranking
# ---------------------------------------------------------------------------

def score_lines(stv: M.State, slate: list[GameSim], lines_by_game: dict, cal: dict, use_cal: bool,
                margin: float = 0.0, bias: dict | None = None,
                recent: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """lines_by_game: (away, home) -> consensus_props frame. Returns (scored rows, unmatched names).
    bias: market -> mean lean of the model's P(over), subtracted before scoring (None = raw)."""
    idx = model_index(stv, slate)
    by_key = {gs.key: gs for gs in slate}
    rows, missed = [], []
    for key, lines in lines_by_game.items():
        gs = by_key.get(key)
        if gs is None or not gs.sims or lines is None or lines.empty:
            continue
        names = idx.get(key, {})
        for r in lines.itertuples(index=False):
            hit = names.get(norm_name(r.player))
            if hit is None:
                missed.append(dict(game=gs.label, player=r.player, market=MARKET_LABEL[r.market]))
                continue
            team, pid = hit
            sp = gs.sims[team][pid]
            if r.market == "pass_yds" and "pass_yds" not in sp:
                continue          # not the default starter: the sim has no passing line for him
            p_raw = model_prob(sp, r.market, r.line, cal, use_cal)
            if p_raw is None:
                continue
            p_over = float(np.clip(p_raw - bias_for(bias, r.market, stv.players.loc[pid, "group"]),
                                   0.001, 0.999))
            qb_flag = gs.notes.get(team, {}).get("qb_uncertain")
            vol_m, vol_r, role_flag = role_check(sp, r.market, pid, recent)
            ps_over = getattr(r, "p_sharp_over", np.nan)       # sharp no-vig, same line only
            sides = [("Over", p_over, r.p_mkt_over, r.best_over, ps_over)]
            if r.devig == "two-sided":
                sides.append(("Under", 1 - p_over, 1 - r.p_mkt_over, r.best_under, 1 - ps_over))
            for side, pm, pk, best, psh in sides:
                raw = p_raw if side == "Over" else 1 - p_raw
                price, book = best if best else (np.nan, "")
                ev = pm * american_profit(price) - (1 - pm) if best else np.nan
                ev_sh = psh * american_profit(price) - (1 - psh) if (best and pd.notna(psh)) else np.nan
                dk_max = PR.max_buy_price(pm, margin)
                side_label = ("Yes" if side == "Over" else "No") if r.market == "anytime_td" else side
                rows.append(dict(
                    game=gs.label, team=team, player=stv.players.loc[pid, "name"],
                    pos=stv.players.loc[pid, "position"], market=MARKET_LABEL[r.market], line=r.line,
                    side=side_label, p_model=pm, p_market=pk, edge=pm - pk, edge_raw=raw - pk,
                    best_price=price, best_book=book, ev_best=ev,
                    p_sharp=psh, edge_vs_sharp=pm - psh if pd.notna(psh) else np.nan, ev_vs_sharp=ev_sh,
                    dk_max_c=round(dk_max * 100) if dk_max else None,
                    p_plays=float(sp.get("p_play", 1.0)), books=r.n_books,
                    books_any=getattr(r, "books_any", r.n_books), devig=r.devig,
                    median=float(np.median(M.own_samples(sp, SIM_KEY[r.market]))), qb_flag=qb_flag,
                    vol_model=vol_m, vol_recent=vol_r, role_flag=role_flag,
                    _key=key, _pid=pid, _market=r.market))
    return pd.DataFrame(rows), pd.DataFrame(missed)


def triage(df: pd.DataFrame, review_edge: float = 0.08, wait_below: float = 0.90) -> pd.DataFrame:
    """Tag each row: Review (edge so large it is more likely a model error, or the simulated
    volume is far from the player's recent usage), Wait (the player may sit, or the QB is
    unsettled: re-run after the final report or inactives), Play otherwise."""
    if df.empty:
        return df
    d = df.copy()
    qb = d["qb_flag"].notna() if "qb_flag" in d else pd.Series(False, index=d.index)
    role = d["role_flag"].notna() if "role_flag" in d else pd.Series(False, index=d.index)
    big = d["edge"] > review_edge
    d["tag"] = np.where(big | role, "Review",
                        np.where((d["p_plays"] < wait_below) | qb, "Wait", "Play"))
    reasons = []
    for i in d.index:
        r = []
        if big[i]:
            r.append("edge too large")
        if role[i]:
            r.append(d.at[i, "role_flag"])
        if qb[i]:
            r.append("QB uncertain")
        if d.at[i, "p_plays"] < wait_below:
            r.append("may sit: re-run after inactives")
        reasons.append("; ".join(r))
    d["why"] = reasons
    return d


def top_plays(df: pd.DataFrame, n: int = 20, min_edge: float = 0.02,
              one_per_player_market: bool = True) -> pd.DataFrame:
    """Best n by edge among rows not sent to Review, with a positive edge of at least min_edge."""
    if df.empty:
        return df
    d = df[(df["tag"] != "Review") & (df["edge"] >= min_edge)].sort_values("edge", ascending=False)
    if one_per_player_market:
        d = d.drop_duplicates(["_pid", "_market"])
    d = d.head(n).reset_index(drop=True)
    d.index = d.index + 1
    return d


def review_queue(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df[df["tag"] == "Review"].sort_values("edge", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# DraftKings Predictions contract prices pasted in (no sportsbook feed needed)
# ---------------------------------------------------------------------------

CONTRACT_COLUMNS = ["player", "market", "threshold", "yes_c", "no_c"]


def contract_template() -> pd.DataFrame:
    return pd.DataFrame([
        dict(player="Blake Corum", market="Rushing yards", threshold=71, yes_c=52, no_c=50),
        dict(player="Jakobi Meyers", market="Receptions", threshold=5, yes_c=55, no_c=47),
        dict(player="Bucky Irving", market="Anytime TD", threshold=1, yes_c=64, no_c=38),
    ], columns=CONTRACT_COLUMNS)


def score_contracts(stv: M.State, slate: list[GameSim], contracts: pd.DataFrame, cal: dict,
                    use_cal: bool, bias: dict | None = None,
                    recent: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each contract 'X+' (threshold) priced YES and NO in cents: model P, EV per contract after
    DK's fee, and the side with the better EV. Names match across the whole slate."""
    all_names = {}
    for key, d in model_index(stv, slate).items():
        for nm, (team, pid) in d.items():
            all_names.setdefault(nm, []).append((key, team, pid))
    by_key = {gs.key: gs for gs in slate}
    rows, missed = [], []
    for r in contracts.itertuples(index=False):
        market = LABEL_MARKET.get(str(r.market).strip().lower())
        hits = all_names.get(norm_name(r.player), [])
        if market is None or len(hits) != 1:
            missed.append(dict(player=r.player, market=r.market,
                               why="unknown market" if market is None else
                               ("not on a simulated roster" if not hits else "name matches several players")))
            continue
        key, team, pid = hits[0]
        sp = by_key[key].sims[team][pid]
        if market == "pass_yds" and "pass_yds" not in sp:
            missed.append(dict(player=r.player, market=r.market, why="not the default starting QB"))
            continue
        thr = 1 if market == "anytime_td" else float(r.threshold)
        p = float(np.clip(model_prob(sp, market, thr, cal, use_cal)
                          - bias_for(bias, market, stv.players.loc[pid, "group"]), 0.001, 0.999))
        qb_flag = by_key[key].notes.get(team, {}).get("qb_uncertain")
        vol_m, vol_r, role_flag = role_check(sp, market, pid, recent)
        for side, pm, px in [("YES", p, r.yes_c), ("NO", 1 - p, r.no_c)]:
            if pd.isna(px) or not 1 <= float(px) <= 99:
                continue
            ev = PR.ev_per_contract(pm, float(px) / 100)
            rows.append(dict(game=by_key[key].label, team=team, player=stv.players.loc[pid, "name"],
                             market=MARKET_LABEL[market], threshold=int(thr) if market != "anytime_td" else 1,
                             side=side, price_c=float(px), p_model=pm, ev_c=100 * ev,
                             dk_max_c=(lambda m: round(m * 100) if m else None)(PR.max_buy_price(pm)),
                             p_plays=float(sp.get("p_play", 1.0)), qb_flag=qb_flag,
                             vol_model=vol_m, vol_recent=vol_r, role_flag=role_flag, _pid=pid, _market=market))
    return pd.DataFrame(rows), pd.DataFrame(missed)


def rank_contracts(rows: pd.DataFrame, n: int = 20, min_ev_c: float = 1.0, review_edge: float = 0.08,
                   wait_below: float = 0.90) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Better side of each contract, tagged like the sportsbook board (edge = P - price), ranked by
    EV per contract after the fee. Returns (top n Play/Wait rows, Review rows)."""
    if rows.empty:
        return rows, rows
    d = rows.sort_values("ev_c", ascending=False).drop_duplicates(["_pid", "_market", "threshold"]).copy()
    d["edge"] = d["p_model"] - d["price_c"] / 100
    d = triage(d, review_edge, wait_below)
    top = d[(d["tag"] != "Review") & (d["ev_c"] >= min_ev_c)].head(n).reset_index(drop=True)
    top.index = top.index + 1
    return top, d[d["tag"] == "Review"].reset_index(drop=True)
