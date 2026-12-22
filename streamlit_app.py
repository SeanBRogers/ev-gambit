"""
EV+ GAMBIT v3 — NFL player-prop pricer for DraftKings Predictions.

Lean by design: no paid odds feed is required. Market lines, play-by-play, snaps and injuries
come from nflverse; weather from Open-Meteo. You type the DK contract price; the app returns
the model probability and the most you should pay after DK's per-contract fee.

The Top 20 tab scans the whole week instead of one game: it simulates every open game with
default inputs and ranks either sportsbook prop lines (optional The Odds API key) or DK
Predictions prices you paste in.
"""

from __future__ import annotations

import datetime as dt
import io
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from gambit import availability as A
from gambit import calibrate as C
from gambit import data as D
from gambit import model as M
from gambit import price as PR
from gambit import research as R
from gambit import slate as S
from gambit import weather as W

st.set_page_config(page_title="EV+ Gambit", page_icon="🏈", layout="wide")

SNAP_PATH = Path("gambit_snapshots.csv")       # local line history (git-ignored); see the Lines expander
HYPS = R.load_hypotheses()

MARKETS = {
    "Rushing yards": ("rush_yds", "rush_yds"),
    "Anytime TD": ("tds", "anytime_td"),
    "Passing yards": ("pass_yds", "pass_yds"),
    "Receptions": ("receptions", "receptions"),
    "Receiving yards": ("rec_yds", "rec_yds"),
}


def current_season(today: dt.date) -> int:
    return today.year if today.month >= 8 else today.year - 1


SEASON = current_season(dt.date.today())
SEASONS = [SEASON - 2, SEASON - 1, SEASON]


# ---------------------------------------------------------------------------
# Cached data and fitted state
# ---------------------------------------------------------------------------

@st.cache_data(ttl=6 * 3600, show_spinner="Loading nflverse data…")
def load_all(season: int):
    seasons = [season - 2, season - 1, season]
    pbp = D.load_pbp(seasons)
    pos = D.load_positions(seasons)
    snaps = D.load_snaps(seasons)
    sch = D.load_schedule([season])
    inj = D.load_injuries(season)
    rstat = D.load_roster_status(season)
    inj_hist = D.load_injuries_hist(seasons)
    return pbp, pos, snaps, sch, inj, rstat, inj_hist


@st.cache_resource(ttl=6 * 3600, show_spinner="Fitting model (≈10s)…")
def get_state(season: int, week: int):
    pbp, pos, snaps, _, _, _, _ = load_all(season)
    return M.fit_state(pbp, pos, (season, week), snaps=snaps)


@st.cache_resource(ttl=6 * 3600, show_spinner="Fitting availability model (≈20s)…")
def get_availability(season: int, week: int):
    """P(plays) for players not ruled out: fit on every team-week before this one."""
    _, pos, snaps, _, _, _, inj_hist = load_all(season)
    seasons = [season - 2, season - 1, season]
    unav = A.pregame_unavailable({s: D.load_roster_status(s) for s in seasons}, D.unavailable_ids)
    train = A.training_rows(inj_hist, snaps, pos.set_index("player_id")["position"], unav)
    return A.fit_before(train, (season, week))


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_recent_volume(season: int, week: int):
    """Each player's mean carries / targets / attempts over his last 4 games (role check)."""
    stats = D.load_player_stats([season - 1, season])
    return S.recent_volume(stats, season, week)


@st.cache_data(ttl=1800, show_spinner=False)
def get_weather(home, stadium_id, gameday, gametime, home_stadium_id):
    return W.kickoff_weather(home, stadium_id, gameday, gametime, home_stadium_id)


def summarize(stv: M.State, sims: dict, cal: dict, use_cal: bool) -> pd.DataFrame:
    rows = []
    for pid, d in sims.items():
        if pid == "meta":
            continue
        # a Questionable player's own line is conditional on him playing; P(plays) is shown beside it
        d = {k: M.own_samples(d, k) for k in d if k not in ("played", "p_play")} | {"p_play": d.get("p_play", 1.0)}
        p_td = float(np.mean(d["tds"] >= 1))
        if use_cal:
            p_td = float(C.apply(p_td, "anytime_td", cal))

        def q(x, lo=10, hi=90):
            return f"{np.median(x):.0f} ({np.percentile(x, lo):.0f}–{np.percentile(x, hi):.0f})"

        rows.append({
            "Player": stv.players.loc[pid, "name"], "Pos": stv.players.loc[pid, "position"],
            "P(plays)": f"{d['p_play']:.0%}" if d["p_play"] < 1 else "",
            "Carries": round(float(d["rush_att"].mean()), 1),
            "Rush yds med (p10–p90)": q(d["rush_yds"]),
            "Targets": round(float(d["targets"].mean()), 1),
            "Rec med (p10–p90)": q(d["receptions"]),
            "Rec yds med (p10–p90)": q(d["rec_yds"]),
            "Pass yds med (p10–p90)": q(d["pass_yds"]) if "pass_yds" in d else "",
            "ATD %": round(100 * p_td, 1),
            "_pid": pid, "_touches": d["p_play"] * float(d["rush_att"].mean() + d["targets"].mean()),
        })
    df = pd.DataFrame(rows).sort_values("_touches", ascending=False)
    return df


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

pbp, pos, snaps, sch, inj, rstat, inj_hist = load_all(SEASON)
# each team's usual home venue = its most frequent stadium_id this season (neutral sites are rare)
home_stadium = sch.groupby("home_team")["stadium_id"].agg(lambda x: x.value_counts().index[0]).to_dict()
open_weeks = sorted(sch.loc[sch["result"].isna() & (sch["game_type"] == "REG"), "week"].unique())
with st.sidebar:
    st.title("EV+ Gambit v3")
    st.caption("NFL props · DraftKings Predictions")
    week = st.selectbox("Slate week", open_weeks or [18], index=0)
    margin_c = st.slider("Safety margin (¢ of edge required after fee)", 0, 6, 2,
                         help="Buffer for model error. Not estimated yet — set from your CLV log once it has a few hundred entries.")
    cap_label = st.select_slider("Price cap (never lay more than)", ["-110", "-130", "-150", "-175", "-200",
                                                                     "-250", "-300", "off"], value="-200",
                                 help="Rows priced worse than this are dropped from the Top 20 (sportsbook: best "
                                      "price; DK: contract price plus fee vs the cap's implied probability).")
    price_cap = None if cap_label == "off" else float(cap_label)
    n_sims = st.select_slider("Simulations", [5000, 10000, 20000], value=10000)
    use_cal = st.checkbox("Apply calibration (fit on 2025, validated on 2026)", value=True)
    if st.button("Refresh data"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()
    st.caption(f"Season {SEASON} · data through the latest nflverse update")

stv = get_state(SEASON, int(week))
cal = C.load()

tab_top, tab_slate, tab_price, tab_ledger, tab_notes = st.tabs(
    ["Top 20", "Slate", "Price a contract", "Ledger", "Model notes"])


# ---------------------------------------------------------------------------
# Top 20: every open game, default inputs, ranked against market prices
# ---------------------------------------------------------------------------

def odds_api_key() -> str:
    try:
        k = st.secrets.get("ODDS_API_KEY", "")
    except Exception:                       # no secrets.toml
        k = ""
    return k or os.environ.get("ODDS_API_KEY", "")


def ledger_rows_from_top(top: pd.DataFrame, source: str, tags: dict | None = None) -> list[dict]:
    """Top-list rows in the ledger's format: threshold is the X+ contract (line 62.5 -> 63),
    p_model is P(YES) = P(stat >= threshold), side is YES/NO. tags: hypothesis / thesis / trust
    written before the bet, applied to every row logged in this batch (edit per row in the Ledger)."""
    out = []
    now = dt.datetime.now().isoformat(timespec="seconds")
    for r in top.itertuples():
        yes_side = r.side in ("Over", "Yes", "YES")
        if source == "book":
            thr = 1 if r.market == "Anytime TD" else math.ceil(r.line)
            p_yes = r.p_model if yes_side else 1 - r.p_model
            extra = dict(book_line=r.line, p_market=round(r.p_market, 4), edge=round(r.edge, 4),
                         best_price=r.best_price, best_book=r.best_book,
                         p_sharp=round(r.p_sharp, 4) if pd.notna(getattr(r, "p_sharp", np.nan)) else "")
            yes_px = no_px = ev_y = ev_n = ""
        else:
            thr = r.threshold
            p_yes = r.p_model if yes_side else 1 - r.p_model
            extra = dict(edge=round(r.edge, 4))
            yes_px = r.price_c if yes_side else ""
            no_px = r.price_c if not yes_side else ""
            ev_y = round(r.ev_c, 2) if yes_side else ""
            ev_n = round(r.ev_c, 2) if not yes_side else ""
        out.append(dict(logged_at=now, game=r.game, player=r.player, market=r.market, threshold=thr,
                        p_model=round(p_yes, 4), p_plays=round(r.p_plays, 3), yes_price=yes_px, no_price=no_px,
                        ev_yes_c=ev_y, ev_no_c=ev_n, side="YES" if yes_side else "NO", entry_price="",
                        closing_price="", result="", source=f"scanner ({source})", tag=r.tag)
                   | dict(hypothesis="", thesis="", trust="") | (tags or {}) | extra)
    return out


def with_moves(top: pd.DataFrame, j: pd.DataFrame) -> pd.DataFrame:
    """Join each row to its line history: line and P(over) change since the first fetch, and
    whether that move was toward the row's side."""
    top = top.copy()
    top["line_move"], top["p_move"], top["n_snaps"], top["mkt_move"] = np.nan, np.nan, 0, ""
    if j is None or j.empty or top.empty:
        return top
    jj = j.assign(_n=j["player"].map(S.norm_name)).set_index(["game", "_n", "market"])
    for i, r in top.iterrows():
        k = (r["game"], S.norm_name(r["player"]), r["_market"])
        if k in jj.index:
            m = jj.loc[k]
            m = m.iloc[-1] if isinstance(m, pd.DataFrame) else m
            top.at[i, "line_move"], top.at[i, "p_move"], top.at[i, "n_snaps"] = m["line_move"], m["p_move"], m["n_snaps"]
            top.at[i, "mkt_move"] = R.side_move(r["side"], m["line_move"], m["p_move"]) if m["n_snaps"] > 1 else ""
    return top


def thesis_inputs(key: str) -> dict:
    """Hypothesis tag, one-line thesis and 1-5 trust, written BEFORE the bet is logged."""
    t1, t2, t3 = st.columns([2, 4, 1])
    h = R.hypothesis_key(t1.selectbox("Hypothesis", R.hypothesis_options(HYPS), key=f"hyp_{key}",
                                      help="Which standing hypothesis does this bet test? Edit gambit/hypotheses.json "
                                           "to change the registry; a new hypothesis needs a mechanism, not a result."))
    thesis = t2.text_input("Thesis (why this should be mispriced, one line)", key=f"thesis_{key}")
    trust = t3.selectbox("Trust 1-5", [1, 2, 3, 4, 5], index=2, key=f"trust_{key}",
                         help="Your gut, before the bet. The Ledger checks whether it predicts CLV.")
    return dict(hypothesis=h, thesis=thesis, trust=trust)


with tab_top:
    st.caption("Simulates every open game this week with the Slate tab's default inputs (report outs, roster "
               "status, most-used QB, fitted P(plays)), then ranks the gap between the model and the market. "
               "Defaults are not your judgment: open a game on the Slate tab before you bet a row from it.")
    games_all = sch[(sch["week"] == week) & sch["result"].isna()].copy()
    source = st.radio("Prices", ["Sportsbook prop lines (The Odds API)", "DK Predictions prices (paste or upload)"],
                      horizontal=True)
    book_mode = source.startswith("Sportsbook")
    c1, c2, c3, c4 = st.columns(4)
    scan_n = c1.select_slider("Sims per team", [2000, 5000, 10000], value=5000)
    review_pts = c2.slider("Send to review above (pts of edge)", 4, 20, 8,
                           help="An edge this large is more often a stale input (role change, injury) or model "
                                "error than a mispriced line. Those rows are listed separately, not ranked.")
    cal_lines = C.load(C.CONTESTED_PATH)
    use_line_cal = c3.checkbox("Calibrate for posted lines", value=bool(cal_lines), disabled=not cal_lines,
                               help="Uses a calibration fit only on thresholds near each player's recent median "
                                    "(what books post), which also removes the model's average lean per market. "
                                    "Off = the app's main calibration (fit on every threshold, ladders included).")
    weather_on = c4.checkbox("Kickoff wind forecasts", value=True)
    scan_cal = cal_lines if (use_line_cal and cal_lines) else cal

    if book_mode:
        key = odds_api_key()
        if not key:
            key = st.text_input("The Odds API key", type="password",
                                help="Kept in this browser session only. To keep it, add ODDS_API_KEY to "
                                     ".streamlit/secrets.toml (git-ignored) or the Streamlit Cloud secrets.").strip()
            if key and not S.looks_like_odds_key(key):
                st.warning("That doesn't look like an Odds API key (32 letters and digits). Check what was pasted.")
        b1, b2, b3 = st.columns([2, 1, 2])
        mk_labels = b1.multiselect("Markets", list(S.ODDS_MARKETS),
                                   default=list(S.ODDS_MARKETS), format_func=lambda k: S.MARKET_LABEL[S.ODDS_MARKETS[k]])
        regions = b2.selectbox("Regions", ["us", "us2", "us,us2"], index=0)
        books = b3.text_input("Bookmakers (replaces regions; clear to use regions)", value=S.DEFAULT_BOOKS,
                              help="Comma-separated Odds API keys (Caesars = williamhill_us). More books = steadier "
                                   "consensus; up to 10 books cost the same as one region.")
        sharp_in = st.text_input("Sharp reference books (no-vig benchmark, kept out of the consensus)",
                                 value=R.DEFAULT_SHARP,
                                 help="The Odds API keys, e.g. pinnacle, novig, kalshi, polymarket. Fetched with the "
                                      "books above (10 books cost one region). Not every sharp book posts NFL props: "
                                      "rows without a same-line sharp read show P sharp blank. Needs the bookmakers "
                                      "list above (not regions).")
        sharp_keys = {b.strip() for b in sharp_in.split(",") if b.strip()}
        soft_list = [b.strip() for b in books.split(",") if b.strip()]
        fetch_books = ",".join(dict.fromkeys(soft_list + sorted(sharp_keys))) if soft_list else None
        use_book_lines = st.checkbox("Use the books' current spread/total for the sims", value=True,
                                     help="Otherwise nflverse's schedule line, which can lag.")
        n_ev = int(games_all["spread_line"].notna().sum())
        est = S.credits_per_fetch(n_ev, len(mk_labels), regions, fetch_books) \
            + (S.credits_per_fetch(1, 2, regions, fetch_books) if use_book_lines else 0)
        st.caption(f"Estimated cost per fetch ≈ {est} credits ({n_ev} games × {len(mk_labels)} markets, "
                   "each region or group of 10 books counted once; event list is free). Usage is read back "
                   "from the API after the fetch. Re-ranking reuses the fetched lines at no cost.")
        cached = st.session_state.get("scan_odds")
        if cached and cached.get("week") == int(week):
            st.caption(f"Lines in memory: fetched {cached['fetched_at']} · {cached['credits']} credits used · "
                       f"{cached['remaining']} remaining")
        r1, r2 = st.columns(2)
        do_fetch = r1.button("Fetch lines and scan", type="primary", disabled=not key or not mk_labels)
        do_rerun = r2.button("Re-scan with lines in memory",
                             disabled=not (cached and cached.get("week") == int(week)))
        fetch_ok = True
        if do_fetch:
            cl = S.OddsClient(key, regions=regions, bookmakers=fetch_books)
            try:
                with st.spinner("Fetching game lines and props…"):
                    gamedays = {(g.away_team, g.home_team): g.gameday for g in games_all.itertuples()}
                    ev_map = S.match_events(cl.events(), [], gamedays)
                    gl = S.consensus_game_lines(cl.game_lines()) if use_book_lines else {}
                    props = {}
                    for gkey, eid in ev_map.items():
                        soft, sharp = R.split_books(S.parse_props(cl.event_props(eid, mk_labels)), sharp_keys)
                        props[gkey] = R.attach_sharp(S.consensus_props(soft), S.consensus_props(sharp))
                now = dt.datetime.now()
                st.session_state["scan_odds"] = dict(
                    week=int(week), fetched_at=now.strftime("%a %H:%M"), game_lines=gl,
                    props=props, credits=cl.last_cost, remaining=cl.remaining,
                    unmatched_games=[f"{a} @ {h}" for a, h in gamedays if (a, h) not in ev_map])
                # every fetch is a snapshot: the first one for a prop is its opening read (L-alpha)
                snap = R.snapshot_frame(props, now.isoformat(timespec="seconds"), int(week))
                try:
                    st.session_state["snapshots"] = R.append_snapshots(SNAP_PATH, snap)
                except OSError:
                    prev = st.session_state.get("snapshots", pd.DataFrame(columns=R.SNAP_COLUMNS))
                    st.session_state["snapshots"] = pd.concat([prev, snap], ignore_index=True)
            except Exception as e:
                st.error(f"The Odds API request failed: {S.redact(str(e), key)[:200]}")
                fetch_ok = False
        if (do_fetch and fetch_ok) or do_rerun:
            st.session_state["scan_run"] = True
    else:
        st.write("One row per contract: **threshold** is the X+ number on DK (a 62.5 line is 63+), prices in cents. "
                 "Markets: Rushing yards, Receptions, Receiving yards, Passing yards, Anytime TD.")
        up_c = st.file_uploader("Upload contracts CSV (player, market, threshold, yes_c, no_c)", type="csv",
                                key="contracts_csv")
        if up_c is not None and st.session_state.get("contracts_file") != up_c.file_id:
            df_up = pd.read_csv(up_c)
            missing = [c for c in S.CONTRACT_COLUMNS if c not in df_up.columns]
            if missing:
                st.error(f"CSV is missing columns: {', '.join(missing)}")
            else:
                st.session_state["contracts_base"] = df_up[S.CONTRACT_COLUMNS]
                st.session_state["contracts_file"] = up_c.file_id
                st.session_state.pop("contracts_editor", None)    # drop edits made to the old table
        base = st.session_state.setdefault("contracts_base", S.contract_template())
        # the editor's input stays fixed; its edits live under its key (feeding the output back would re-apply them)
        contracts = st.data_editor(base, num_rows="dynamic", width="stretch", key="contracts_editor")
        st.session_state["contracts"] = contracts
        if st.button("Scan", type="primary"):
            st.session_state["scan_run"] = True

    # ---- simulate (cached per week / sims / lines / weather) and rank ----
    if st.session_state.get("scan_run"):
        odds = st.session_state.get("scan_odds") if book_mode else None
        overrides = (odds or {}).get("game_lines") or {}
        sig = (int(week), scan_n, tuple(sorted(overrides.items())), weather_on)
        if st.session_state.get("scan_sig") != sig:
            bar = st.progress(0.0, text="Simulating the slate…")
            st.session_state["scan_slate"] = S.simulate_slate(
                stv, games_all, inj, rstat, snaps, get_availability(SEASON, int(week)), SEASON, int(week),
                n=scan_n, line_overrides=overrides, weather_fn=W.kickoff_weather if weather_on else None,
                home_stadium=home_stadium, progress=lambda f, lbl: bar.progress(f, text=f"Simulated {lbl}"))
            st.session_state["scan_sig"] = sig
            bar.empty()
        slate = st.session_state["scan_slate"]

        with st.expander("Games and default inputs", expanded=False):
            st.dataframe(S.games_table(slate), hide_index=True, width="stretch")
        flags = [f"{gs.label} — {n['qb_uncertain']}" for gs in slate for n in gs.notes.values() if n.get("qb_uncertain")]
        for f in flags:
            st.warning(f"QB uncertain: {f}. That team's rows are tagged Wait; set the starter on the Slate tab.")

        if book_mode and (not odds or odds.get("week") != int(week)):
            st.info("Fetch lines first.")
        elif book_mode:
            if odds.get("unmatched_games"):
                st.caption("No sportsbook event found for: " + ", ".join(odds["unmatched_games"]))
            scored, missed = S.score_lines(stv, slate, odds["props"], scan_cal, use_cal, margin_c / 100,
                                           recent=get_recent_volume(SEASON, int(week)))
            scored = S.triage(scored, review_pts / 100)
            m1, m2 = st.columns(2)
            min_edge = m1.slider("Minimum edge (pts)", 0, 10, 2) / 100
            markets_f = m2.multiselect("Show markets", sorted(scored["market"].unique()) if len(scored) else [],
                                       default=sorted(scored["market"].unique()) if len(scored) else [])
            pool = scored[scored["market"].isin(markets_f)] if len(scored) else scored
            capped = R.apply_price_cap(pool, price_cap, "book")
            top = S.top_plays(capped, 20, min_edge)
            line_hist = st.session_state.get("snapshots")
            if line_hist is None and SNAP_PATH.exists():
                line_hist = st.session_state.setdefault("snapshots", pd.read_csv(SNAP_PATH))
            jit = R.jitter(line_hist[line_hist["week"] == int(week)]) if line_hist is not None and len(line_hist) \
                else pd.DataFrame()
            top = with_moves(top, jit)
            st.subheader(f"Top {len(top)} — {len(scored)} lines priced")
            n_sharp = int(scored["p_sharp"].notna().sum()) if "p_sharp" in scored else 0
            st.caption(f"Price cap {cap_label}: {len(pool) - len(capped)} rows dropped · sharp reference at the same line "
                       f"on {n_sharp} of {len(scored)} rows")
            if top.empty:
                st.info("No line clears the minimum edge.")
            else:
                show = top.assign(**{
                    "Line": top["line"], "P model": (100 * top["p_model"]).round(1),
                    "P market": (100 * top["p_market"]).round(1), "Edge pts": (100 * top["edge"]).round(1),
                    "Volume model / last 4": [f"{m:.1f} / {r:.1f}" if pd.notna(r) else "" for m, r in
                                              zip(top["vol_model"], top["vol_recent"])],
                    "Best price": top["best_price"].map(lambda x: "" if pd.isna(x) else f"{x:+.0f}"),
                    "EV at best (per $1)": top["ev_best"].round(3), "DK max ¢": top["dk_max_c"],
                    "P(plays)": (100 * top["p_plays"]).round(0), "Model median": top["median"].round(1),
                    "P sharp": (100 * top["p_sharp"]).round(1), "EV vs sharp (per $1)": top["ev_vs_sharp"].round(3),
                    "Line Δ": top["line_move"], "P(over) Δ pts": (100 * top["p_move"]).round(1),
                    "Market moved": top["mkt_move"]})
                st.dataframe(show[["game", "player", "pos", "market", "Line", "side", "P model", "P market",
                                   "P sharp", "Edge pts", "Volume model / last 4", "Best price", "best_book",
                                   "EV at best (per $1)", "EV vs sharp (per $1)", "Line Δ", "P(over) Δ pts",
                                   "Market moved", "DK max ¢", "Model median", "P(plays)", "books", "books_any",
                                   "devig", "tag", "why"]],
                             width="stretch")
                st.caption("books = books with both sides at this line; books_any = books posting the player at any "
                           "line. P market = de-vigged average across books (one-sided ATD keeps its vig, so its edge is "
                           "understated). P sharp = the sharp books' no-vig probability at the same line; EV vs sharp = "
                           "the best soft price judged against it (the market's verdict, independent of the model). "
                           "Line Δ / P(over) Δ = change since the first fetch of this prop; Market moved = toward or "
                           "away from this side. DK max ¢ = most to pay for that side on DK Predictions after the fee "
                           "and your margin. Wait = he may sit or the QB is unsettled: re-run after the final report.")
                tags = thesis_inputs("book")
                if st.button("Add these to the ledger"):
                    st.session_state.setdefault("ledger", []).extend(ledger_rows_from_top(top, "book", tags))
                    st.toast(f"Logged {len(top)} rows")
            rq = S.review_queue(scored)
            with st.expander(f"Review queue — {len(rq)} rows (edge above {review_pts} pts, or simulated "
                             "volume far from recent usage)"):
                if len(rq):
                    st.dataframe(rq.assign(edge=(100 * rq["edge"]).round(1))[
                        ["game", "player", "market", "line", "side", "p_model", "p_market", "edge", "vol_model",
                         "vol_recent", "p_plays", "why"]], hide_index=True, width="stretch")
            if len(missed):
                with st.expander(f"{len(missed)} posted lines with no modeled player (name mismatch or off the roster)"):
                    st.dataframe(missed, hide_index=True, width="stretch")
            with st.expander(f"Lines: opening read to latest — {len(jit)} props, "
                             f"{int(jit['n_snaps'].max()) if len(jit) else 0} fetches max"):
                st.caption("Each fetch is stored with its time. Opening = this prop's first fetch (L-alpha), latest = "
                           "the most recent (L-omega). A move toward your side is value only if you bet before it; "
                           "after it, the price already knows. Fetch early and again before kickoff to see the path.")
                if len(jit):
                    st.dataframe(jit.assign(market=jit["market"].map(S.MARKET_LABEL),
                                            p_open=(100 * jit["p_open"]).round(1), p_last=(100 * jit["p_last"]).round(1),
                                            p_move=(100 * jit["p_move"]).round(1), p_range=(100 * jit["p_range"]).round(1),
                                            p_sharp_last=(100 * jit["p_sharp_last"]).round(1))
                                 .sort_values("p_range", ascending=False), hide_index=True, width="stretch")
                if line_hist is not None and len(line_hist):
                    sb = io.StringIO()
                    line_hist.to_csv(sb, index=False)
                    st.download_button("Download line history CSV", sb.getvalue(), "gambit_snapshots.csv", "text/csv")
                up_s = st.file_uploader("Load line history CSV (Streamlit Cloud forgets it on restart)", type="csv",
                                        key="snap_csv")
                if up_s is not None and st.session_state.get("snap_file") != up_s.file_id:
                    st.session_state["snapshots"] = pd.read_csv(up_s)
                    st.session_state["snap_file"] = up_s.file_id
                    st.rerun()
        else:
            rows, missed = S.score_contracts(stv, slate, st.session_state.get("contracts", pd.DataFrame()),
                                             scan_cal, use_cal, recent=get_recent_volume(SEASON, int(week)))
            capped = R.apply_price_cap(rows, price_cap, "dk")
            top, review = S.rank_contracts(capped, 20, min_ev_c=margin_c, review_edge=review_pts / 100)
            st.subheader(f"Top {len(top)} contracts (EV ≥ {margin_c}¢ after fee)")
            st.caption(f"Price cap {cap_label}: {len(rows) - len(capped)} contract sides dropped (price + fee above "
                       f"{100 * R.cap_prob(price_cap):.1f}¢)" if price_cap else "Price cap off")
            if top.empty:
                st.info("No contract clears the fee plus your margin.")
            else:
                st.dataframe(top.assign(p_model=(100 * top["p_model"]).round(1), ev_c=top["ev_c"].round(1),
                                        p_plays=(100 * top["p_plays"]).round(0))[
                    ["game", "player", "market", "threshold", "side", "price_c", "p_model", "ev_c", "dk_max_c",
                     "p_plays", "tag", "why"]], width="stretch")
                tags = thesis_inputs("dk")
                if st.button("Add these to the ledger"):
                    st.session_state.setdefault("ledger", []).extend(ledger_rows_from_top(top, "dk", tags))
                    st.toast(f"Logged {len(top)} rows")
            if len(review):
                with st.expander(f"Review queue — {len(review)} contracts (edge above {review_pts} pts or role mismatch)"):
                    st.dataframe(review[["game", "player", "market", "threshold", "side", "price_c", "p_model",
                                         "ev_c", "vol_model", "vol_recent", "why"]], hide_index=True, width="stretch")
            if len(missed):
                with st.expander(f"{len(missed)} rows not priced"):
                    st.dataframe(missed, hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# Slate
# ---------------------------------------------------------------------------

with tab_slate:
    games = sch[(sch["week"] == week) & sch["result"].isna()].copy()
    if games.empty:
        st.info("No open games this week.")
        st.stop()
    games["label"] = games.apply(
        lambda g: f"{g['away_team']} @ {g['home_team']} — {g['gameday']} {g['gametime']} ET"
                  + (f" | {g['home_team']} {-g['spread_line']:+.1f}, total {g['total_line']:.1f}" if pd.notna(g["spread_line"]) else " | no line yet"),
        axis=1)
    label = st.selectbox("Game", games["label"].tolist())
    g = games[games["label"] == label].iloc[0]

    c1, c2, c3 = st.columns(3)
    home_book = c1.number_input(f"{g['home_team']} spread (book notation: −3 = {g['home_team']} favored by 3)",
                                value=-float(g["spread_line"]) if pd.notna(g["spread_line"]) else 0.0, step=0.5)
    spread = -home_book  # internal convention (nflverse): + = home favored
    total = c2.number_input("Total", value=float(g["total_line"]) if pd.notna(g["total_line"]) else 44.0, step=0.5)
    roof = g["roof"] if isinstance(g["roof"], str) else "unknown"
    home_sid = home_stadium.get(g["home_team"])
    wx = {}
    if roof in W.INDOOR:
        default_wind = 0.0
        c3.caption(f"Roof: {roof} → wind not applied")
    elif roof == "unknown" and g["stadium_id"] in W.RETRACTABLE:
        default_wind = 0.0
        c3.caption("Retractable roof, status not yet published → wind defaults to 0. Override if it will be open.")
    else:
        wx = get_weather(g["home_team"], g["stadium_id"], g["gameday"], g["gametime"], home_sid)
        default_wind = float(wx.get("wind_mph", 0.0)) if "error" not in wx else 0.0
        if "error" in wx:
            c3.caption(f"Roof: {roof}. Forecast unavailable ({wx['error'][:60]}) — enter wind manually.")
        else:
            c3.caption(f"Roof: {roof} · kickoff forecast: {wx['wind_mph']:.0f} mph (gusts {wx['gust_mph']:.0f}), "
                       f"{wx['temp_f']:.0f}°F, precip {wx['precip_in']:.2f} in")
    wind = c3.number_input("Wind at kickoff (mph)", value=round(default_wind, 1), step=1.0,
                           help="Only wind enters the model: its effect on pass rate and yards/attempt is estimated from data.")

    wk_inj = inj[(inj["week"] == week) & inj["report_status"].isin(["Out", "Doubtful"])]
    # Why each default OUT is out. The injury report never lists IR/PUP/NFI/suspended players,
    # so roster status is required to drop them (v3 left them in with their old share).
    out_reason = {pid: f"report: {s}" for pid, s in zip(wk_inj["gsis_id"], wk_inj["report_status"])}
    STATUS_NAME = {"RES": "reserve/IR", "EXE": "exempt", "INA": "game-day inactive", "CUT": "released",
                   "RET": "retired", "TRD": "traded", "TRT": "traded"}
    for pid, s in D.unavailable_ids(rstat, int(week)).items():
        out_reason.setdefault(pid, f"roster: {STATUS_NAME.get(s, s)}")
    # Everyone not ruled out still might not play: Questionable players took a snap ~65% of the time and
    # unlisted players who missed the team's previous game ~40% (2024-26, pre-kickoff information only).
    av_model = get_availability(SEASON, int(week))
    inj_w = inj[inj["week"] == week]
    inactives_posted = st.checkbox("Inactives are posted: everyone not marked Out plays", value=False,
                                   help="Before inactives (~90 min pre-kickoff) each player plays with his estimated "
                                        "probability. Tick this once you have moved the inactives to Out.")
    team_inputs = {}
    cols = st.columns(2)
    for col, team, home in [(cols[0], g["away_team"], False), (cols[1], g["home_team"], True)]:
        with col:
            st.subheader(team)
            roster = stv.roster.get(team, [])
            label_of = {p: f"{stv.players.loc[p, 'name']} ({stv.players.loc[p, 'position']})" for p in roster}
            pid_of = {v: k for k, v in label_of.items()}
            default_out = [label_of[p] for p in roster if p in out_reason]
            out_labels = st.multiselect("Out / inactive", list(label_of.values()), default=default_out,
                                        key=f"out_{team}", help="Defaults to this week's Out/Doubtful report plus anyone on "
                                        "IR/PUP/NFI, suspended, exempt or inactive per the weekly roster. Volume redistributes "
                                        "within the position group.")
            if default_out:
                st.caption("Default outs: " + "; ".join(
                    f"{stv.players.loc[p, 'name']} ({out_reason[p]})" for p in roster if p in out_reason))
            outs = [pid_of[x] for x in out_labels]
            P = stv.players
            returning = P[(P["team"] == team) & P["group"].isin(["QB", "RB", "WR", "TE"])
                          & ~P.index.isin(roster) & (P["last_t"] >= (SEASON - 1) * 20)]
            ret_label = {p: f"{P.loc[p, 'name']} ({P.loc[p, 'position']})" for p in returning.index}
            ret_pid = {v: k for k, v in ret_label.items()}
            add_labels = st.multiselect("Returning from injury (not in recent games)", list(ret_label.values()),
                                        key=f"add_{team}", help="Priced from his pre-injury share; volume is taken from his position group.")
            adds = [ret_pid[x] for x in add_labels]
            for p in adds:
                label_of[p] = ret_label[p]
                pid_of[ret_label[p]] = p
            qb_ids = sorted([p for p in roster + adds if stv.players.loc[p, "group"] == "QB" and p not in outs],
                            key=lambda p: -stv.players.loc[p, "n_db"])   # default = most recent-weighted dropbacks
            qb_labels = [label_of[p] for p in qb_ids]
            if qb_labels:
                qb = pid_of[st.selectbox("Starting QB", qb_labels, key=f"qb_{team}")]
                # the other QBs don't play: their designed-run share moves to the starter
                outs = outs + [p for p in qb_ids if p != qb]
            else:
                qb = None
                st.warning("No active QB on the recent roster — passing yards will not be priced.")
            avail = {}
            cand = [p for p in roster if p not in outs and stv.players.loc[p, "group"] != "QB"]
            if cand and not inactives_posted:
                f = A.week_frame(snaps, inj_w, team, SEASON, int(week), players=cand)
                avail = dict(zip(f.index, av_model.prob(f)))
                doubt = [p for p in cand if avail[p] < 0.9]
                with st.expander(f"Availability: {len(doubt)} player(s) below 90% to play", expanded=bool(doubt)):
                    st.caption("Each sim, a player plays or sits with this probability (from the injury report, "
                               "practice status, whether he played the last game, and recent snap share); when he "
                               "sits his volume goes to his position group. His own props are priced on the sims "
                               "in which he plays.")
                    for p in doubt:
                        why = f.loc[p, "report_status"] if isinstance(f.loc[p, "report_status"], str) else "not listed"
                        prac = A.PRACTICE.get(f.loc[p, "practice_status"], "n/a")
                        prev = "played last game" if f.loc[p, "played_prev"] else "missed last game"
                        avail[p] = st.slider(f"{label_of[p]} · {why} · practice {prac} · {prev} · "
                                             f"snap share {f.loc[p, 'role']:.0%}", 0, 100,
                                             int(round(100 * avail[p])), 5, key=f"q_{team}_{p}") / 100
                    rest = [p for p in cand if p not in doubt]
                    if rest:
                        st.caption("≥90%: " + ", ".join(f"{stv.players.loc[p, 'name']} {avail[p]:.0%}" for p in rest))
            imp = D.implied_points(spread, total, home)
            st.caption(f"Implied points: {imp:.1f}")
            team_inputs[team] = M.GameInputs(team, "", imp, spread if home else -spread,
                                             0.0 if roof in W.INDOOR else wind, tuple(outs), qb, tuple(adds),
                                             avail)

    if st.button("Simulate game", type="primary"):
        st.session_state["sim"] = {t: M.simulate_team(stv, gi, n=n_sims, seed=11 + i)
                                   for i, (t, gi) in enumerate(team_inputs.items())}
        st.session_state["sim_label"] = label

    if "sim" in st.session_state and st.session_state.get("sim_label") == label:
        for team, sims in st.session_state["sim"].items():
            meta = sims.get("meta", {})
            if "error" in meta:
                st.error(meta["error"])
                continue
            st.markdown(f"**{team}** · plays ≈ {meta['plays_mu']:.0f} · pass share {meta['pass_share_mean']:.0%} · "
                        f"expected TDs {meta['td_lambda']:.2f} · implied {meta.get('implied_vs_norm', 0):+.1f} pts vs "
                        f"team norm → yards/play ×{meta.get('eff_mult_rec', 1):.2f} rec, ×{meta.get('eff_mult_rush', 1):.2f} rush")
            df = summarize(stv, sims, cal, use_cal)
            st.dataframe(df.drop(columns=["_pid", "_touches"]), hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# Price a contract
# ---------------------------------------------------------------------------

with tab_price:
    if "sim" not in st.session_state:
        st.info("Simulate a game on the Slate tab first.")
    else:
        sims_all = st.session_state["sim"]
        options = {f"{stv.players.loc[pid, 'name']} ({t})": (t, pid)
                   for t, s in sims_all.items() for pid in s if pid != "meta"}
        pick = options[st.selectbox("Player", list(options))]
        market = st.selectbox("Market", list(MARKETS))
        key, cal_key = MARKETS[market]
        d_pick = sims_all[pick[0]][pick[1]]
        p_play = float(d_pick.get("p_play", 1.0))
        samples = M.own_samples(d_pick, key)
        settle_no = False
        if p_play < 1:
            st.warning(f"Modeled P(plays) = {p_play:.0%} (Slate tab → Availability). Prices below are conditional "
                       "on him playing.")
            settle_no = st.radio("If he does not play, this contract…",
                                 ["voids / is refunded (price conditional on playing)",
                                  "resolves NO (YES needs him to play AND clear)"], index=0,
                                 help="Check DK's contract rules. Not verified here. The safest course is to wait "
                                      "for inactives.").startswith("resolves")
        if samples is None:
            st.warning("No samples for that market (passing yards exist only for the starting QB).")
        else:
            if key == "tds":
                thr = 1
                st.caption("Contract: 1+ touchdown (rushing or receiving)")
            else:
                thr = st.number_input("Contract threshold (X+). For a line of 62.5 enter 63.",
                                      min_value=1, value=max(1, int(np.median(samples))), step=1)
            p_raw = PR.prob_at_least(samples, thr)
            p = float(C.apply(p_raw, cal_key, cal)) if use_cal else p_raw
            se = PR.mc_se(p_raw, len(samples))
            if settle_no:
                p *= p_play
            margin = margin_c / 100
            yes_max, no_max = PR.max_buy_price(p, margin), PR.max_buy_price(1 - p, margin)

            m1, m2, m3 = st.columns(3)
            m1.metric("Model P(YES)", f"{p:.1%}", help=f"Raw simulation {p_raw:.1%} ± {se:.1%} (MC s.e.)"
                      + (" before calibration" if use_cal else ""))
            m2.metric("Max buy YES", f"{yes_max * 100:.0f}¢" if yes_max else "none")
            m3.metric("Max buy NO", f"{no_max * 100:.0f}¢" if no_max else "none")

            c1, c2 = st.columns(2)
            yes_px = c1.number_input("DK YES price (¢)", 1, 99, 50)
            no_px = c2.number_input("DK NO price (¢)", 1, 99, 50)
            ev_yes = PR.ev_per_contract(p, yes_px / 100)
            ev_no = PR.ev_per_contract(1 - p, no_px / 100)
            st.write(f"EV per contract after fee — YES: **{ev_yes * 100:+.1f}¢**, NO: **{ev_no * 100:+.1f}¢**")
            if max(ev_yes, ev_no) >= margin:
                side = "YES" if ev_yes >= ev_no else "NO"
                st.success(f"{side} clears fee + {margin_c}¢ margin.")
            else:
                st.info("Neither side clears fee + margin. Pass.")

            if key in ("tds", "receptions"):
                vc = pd.Series(samples).value_counts(normalize=True).sort_index()
                st.bar_chart(vc.rename("share of sims"))
            else:
                cnt, edges = np.histogram(samples, bins=30, range=(np.percentile(samples, 0.5), np.percentile(samples, 99.5)))
                st.bar_chart(pd.Series(cnt / cnt.sum(), index=np.round((edges[:-1] + edges[1:]) / 2).astype(int),
                                       name="share of sims"))

            tags = thesis_inputs("price")
            if st.button("Log decision"):
                st.session_state.setdefault("ledger", []).append(dict(
                    logged_at=dt.datetime.now().isoformat(timespec="seconds"), game=st.session_state.get("sim_label"),
                    player=stv.players.loc[pick[1], "name"], market=market, threshold=thr,
                    p_model=round(p, 4), p_plays=round(p_play, 3), yes_price=yes_px, no_price=no_px, ev_yes_c=round(ev_yes * 100, 2),
                    ev_no_c=round(ev_no * 100, 2), side="", entry_price="", closing_price="", result="") | tags)
                st.toast("Logged")

# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------

with tab_ledger:
    st.write("Every bet tests a hypothesis. Fill in **side**, **entry_price** and **closing_price** (¢ for DK "
             "contracts, or American odds like -150 for a sportsbook: both are read as implied cents), **result** "
             "(1/0), and keep **hypothesis**, **thesis** and **trust** as written before the bet. Closing-line value "
             "= closing − entry for the side you bought: the fastest honest signal of edge, far quicker than win rate.")
    with st.expander("Hypothesis registry (gambit/hypotheses.json)"):
        st.dataframe(pd.DataFrame([dict(id=k, **v) for k, v in HYPS.items()]), hide_index=True, width="stretch")
        st.caption(f"Each hypothesis is judged on its own tagged bets: mean CLV > 0 and hit rate above the price paid, "
                   f"over {R.MIN_N}+ bets. Below that, results are shown but not judged. One night is one data point, "
                   "and same-game bets on the same mechanism are correlated: they are not independent tests.")
    st.caption("Streamlit Cloud storage resets on restart — download the CSV after each session and re-upload it next time.")
    up = st.file_uploader("Load ledger CSV", type="csv")
    if up is not None and not st.session_state.get("ledger_loaded"):
        st.session_state["ledger"] = pd.read_csv(up).to_dict("records")
        st.session_state["ledger_loaded"] = True
    led = pd.DataFrame(st.session_state.get("ledger", []))
    if led.empty:
        st.info("No entries yet.")
    else:
        led = st.data_editor(R.ensure_ledger_columns(led), num_rows="dynamic", width="stretch")
        st.session_state["ledger"] = led.to_dict("records")
        st.markdown("**By hypothesis** — the test")
        st.dataframe(R.rollup(led, "hypothesis"), hide_index=True, width="stretch")
        st.markdown("**By trust (1-5)** — does your gut predict CLV?")
        st.dataframe(R.rollup(led, "trust"), hide_index=True, width="stretch")
        st.caption("mean_clv_c: closing − entry, implied cents (+ = beat the close). excess = hit rate − average "
                   "implied price paid (+ = winning more often than the price assumed).")
        e = led["entry_price"].map(R.to_implied_cents) if "entry_price" in led else pd.Series(dtype=float)
        c = led["closing_price"].map(R.to_implied_cents) if "closing_price" in led else pd.Series(dtype=float)
        clv = (c - e).dropna()
        if len(clv):
            st.metric("Mean CLV (¢ per contract)", f"{clv.mean():+.2f}", help=f"n = {len(clv)}; s.e. ≈ {clv.std(ddof=1) / np.sqrt(len(clv)):.2f}¢" if len(clv) > 1 else "n = 1")
        buf = io.StringIO()
        led.to_csv(buf, index=False)
        st.download_button("Download ledger CSV", buf.getvalue(), "gambit_ledger.csv", "text/csv")

# ---------------------------------------------------------------------------
# Model notes
# ---------------------------------------------------------------------------

with tab_notes:
    st.markdown("""
**How a price is made**
1. Market spread/total → each team's implied points.
2. Implied points + spread + team tendency (+ wind) → plays, pass share, expected TDs (all fitted). Implied points
   relative to the team's usual level also scale yards per carry and per catch (slope estimated within team-season).
3. Each player's carry/target share: empirical-Bayes posterior with a role prior (RB1, WR2…), recency-weighted,
   plus estimated game-to-game volatility. Carries (v3.3) are split by a choice-set fit on the current team's
   games: a back's share in a game is his strength over the strengths of the backs who were actually on the field,
   so a backup's games as the starter's replacement no longer dilute the starter. OUT players' volume moves to his position group. Before inactives,
   every other player plays in each sim with a fitted probability (injury report, practice status, whether he
   played the last game, recent snap share); in sims where he sits, his volume moves to his group. His own props
   are priced on the sims in which he plays.
4. Yards per play: bootstrap from the player's own plays mixed with the league pool; the mixing weight is estimated
   (per-carry RB efficiency is mostly noise, so RBs lean heavily on the league pool). The league pool is
   recency-weighted, so the current season's environment counts more than two seasons ago.
5. TDs: simulated volume × the player's expected-TD rate per carry/target (goal-line role lives here), scaled so the
   team total matches the market.
6. Per-market logistic calibration (fit on 2025, checked on 2026).
""")
    try:
        bt = pd.read_csv("results/backtest_summary.csv")
        st.markdown("**Walk-forward backtest (contested thresholds; Brier score, lower is better).** "
                    "`diff_vs_hit` < 0 means the model beats the “how often has he hit it” baseline; brackets are "
                    "95% cluster-bootstrap CIs over player-games. This measures probability quality, not profit.")
        st.dataframe(bt, hide_index=True, width="stretch")
    except FileNotFoundError:
        pass
    st.markdown("**Fitted at this cutoff**")
    st.json(stv.diagnostics, expanded=False)
