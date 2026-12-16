"""Scanner arithmetic: name matching, de-vig, line conversion, event matching, ranking."""

import numpy as np
import pandas as pd
import pytest

from gambit import slate as S


def test_norm_name_handles_punctuation_suffixes_and_accents():
    assert S.norm_name("D.K. Metcalf") == S.norm_name("DK Metcalf") == "dk metcalf"
    assert S.norm_name("Kenneth Walker III") == "kenneth walker"
    assert S.norm_name("Marvin Harrison Jr.") == "marvin harrison"
    assert S.norm_name("Amon-Ra St. Brown") == "amon ra st brown"
    assert S.norm_name("José Ramírez") == "jose ramirez"


def test_american_profit():
    assert S.american_profit(-110) == pytest.approx(100 / 110)
    assert S.american_profit(150) == pytest.approx(1.5)


def _event():
    return {
        "id": "ev1", "home_team": "Los Angeles Rams", "away_team": "Dallas Cowboys",
        "commence_time": "2026-12-20T21:25:00Z",
        "bookmakers": [
            {"key": "draftkings", "title": "DraftKings", "markets": [
                {"key": "player_rush_yds", "outcomes": [
                    {"name": "Over", "description": "Blake Corum", "price": -110, "point": 70.5},
                    {"name": "Under", "description": "Blake Corum", "price": -110, "point": 70.5}]},
                {"key": "player_anytime_td", "outcomes": [
                    {"name": "Yes", "description": "Blake Corum", "price": -150}]}]},
            {"key": "fanduel", "title": "FanDuel", "markets": [
                {"key": "player_rush_yds", "outcomes": [
                    {"name": "Over", "description": "Blake Corum", "price": -130, "point": 70.5},
                    {"name": "Under", "description": "Blake Corum", "price": 100, "point": 70.5}]},
                {"key": "player_anytime_td", "outcomes": [
                    {"name": "Yes", "description": "Blake Corum", "price": -200}]}]},
            {"key": "betmgm", "title": "BetMGM", "markets": [
                {"key": "player_rush_yds", "outcomes": [   # off-market line, minority
                    {"name": "Over", "description": "Blake Corum", "price": -105, "point": 72.5},
                    {"name": "Under", "description": "Blake Corum", "price": -125, "point": 72.5}]},
                {"key": "player_sacks", "outcomes": [     # unsupported market is ignored
                    {"name": "Over", "description": "Someone", "price": -110, "point": 0.5}]}]},
        ]}


def test_parse_and_consensus_devig():
    props = S.parse_props(_event())
    assert set(props["market"]) == {"rush_yds", "anytime_td"}
    c = S.consensus_props(props).set_index("market")
    ry = c.loc["rush_yds"]
    assert ry["line"] == 70.5 and ry["n_books"] == 2 and ry["devig"] == "two-sided"
    dk = 0.5
    fd_o, fd_u = 130 / 230, 0.5
    assert ry["p_mkt_over"] == pytest.approx((dk + fd_o / (fd_o + fd_u)) / 2)
    assert ry["best_over"] == (-110.0, "DraftKings")      # -110 pays more than -130
    assert ry["best_under"] == (100.0, "FanDuel")
    td = c.loc["anytime_td"]
    assert td["devig"] == "one-sided (vig in)" and td["best_under"] is None
    assert td["p_mkt_over"] == pytest.approx((0.6 + 200 / 300) / 2)


def test_consensus_game_lines_sign_convention():
    odds = [{"home_team": "Los Angeles Rams", "away_team": "Dallas Cowboys", "bookmakers": [
        {"markets": [{"key": "spreads", "outcomes": [{"name": "Los Angeles Rams", "point": -3.5},
                                                     {"name": "Dallas Cowboys", "point": 3.5}]},
                     {"key": "totals", "outcomes": [{"name": "Over", "point": 51.5},
                                                    {"name": "Under", "point": 51.5}]}]},
        {"markets": [{"key": "spreads", "outcomes": [{"name": "Los Angeles Rams", "point": -4.5}]},
                     {"key": "totals", "outcomes": [{"name": "Over", "point": 50.5}]}]}]}]
    lines = S.consensus_game_lines(odds)
    # Rams (home) -4 in book notation -> nflverse spread_line +4 (home favored)
    assert lines[("DAL", "LA")] == (4.0, 51.0)


def test_match_events_takes_the_nearest_meeting():
    events = [
        {"id": "now", "home_team": "Los Angeles Rams", "away_team": "Dallas Cowboys",
         "commence_time": "2026-12-20T21:25:00Z"},
        {"id": "later", "home_team": "Los Angeles Rams", "away_team": "Dallas Cowboys",
         "commence_time": "2027-01-10T21:25:00Z"},
        {"id": "other", "home_team": "Minnesota Vikings", "away_team": "Detroit Lions",
         "commence_time": "2026-12-21T01:20:00Z"},
    ]
    m = S.match_events(events, [], {("DAL", "LA"): "2026-12-20", ("DET", "MIN"): "2026-12-20"})
    assert m == {("DAL", "LA"): "now", ("DET", "MIN"): "other"}   # SNF is 01:20Z = 8:20 PM ET same day


def test_triage_and_top_plays():
    df = pd.DataFrame(dict(
        edge=[0.20, 0.08, 0.06, 0.05, 0.01, 0.07],
        p_plays=[1.0, 1.0, 0.6, 1.0, 1.0, 1.0],
        _pid=["a", "b", "c", "d", "e", "b"], _market=["rush_yds"] * 5 + ["rush_yds"]))
    t = S.triage(df, review_edge=0.12)
    assert t["tag"].tolist() == ["Review", "Play", "Wait", "Play", "Play", "Play"]
    top = S.top_plays(t, n=20, min_edge=0.02)
    # Review excluded, below-min-edge excluded, one row per player-market (b's best kept)
    assert top["_pid"].tolist() == ["b", "c", "d"]
    assert top.index.tolist() == [1, 2, 3]
    assert S.review_queue(t)["_pid"].tolist() == ["a"]


class _FakeState:
    def __init__(self):
        self.players = pd.DataFrame({"name": ["Blake Corum", "Matthew Stafford"],
                                     "position": ["RB", "QB"], "group": ["RB", "QB"]}, index=["c", "q"])


def _fake_slate():
    rng = np.random.default_rng(0)
    corum = dict(rush_yds=rng.normal(80, 25, 4000).round(), tds=rng.poisson(0.9, 4000),
                 played=np.ones(4000, bool), p_play=1.0)
    staff = dict(pass_yds=rng.normal(230, 40, 4000).round(), tds=np.zeros(4000),
                 played=np.ones(4000, bool), p_play=1.0)
    return [S.GameSim(("DAL", "LA"), "DAL @ LA", 3.5, 51.5, "test", 0.0, "", {"LA": {"c": corum, "q": staff,
                                                                                    "meta": {}}})]


def test_score_lines_end_to_end_without_calibration():
    st, slate = _FakeState(), _fake_slate()
    lines = {("DAL", "LA"): S.consensus_props(S.parse_props(_event()))}
    rows, missed = S.score_lines(st, slate, lines, cal={}, use_cal=False)
    assert missed.empty
    ry = rows[(rows["market"] == "Rushing yards")].set_index("side")
    p_over = float(np.mean(slate[0].sims["LA"]["c"]["rush_yds"] >= 70.5))
    assert ry.loc["Over", "p_model"] == pytest.approx(p_over)
    assert ry.loc["Under", "p_model"] == pytest.approx(1 - p_over)
    assert ry.loc["Over", "edge"] == pytest.approx(-ry.loc["Under", "edge"])
    # EV at the best Over price (-110): p * 100/110 - (1 - p)
    assert ry.loc["Over", "ev_best"] == pytest.approx(p_over * 100 / 110 - (1 - p_over))
    td = rows[rows["market"] == "Anytime TD"]
    assert td["side"].tolist() == ["Yes"]                 # one-sided: no "No" row


def test_score_contracts_fee_and_matching():
    st, slate = _FakeState(), _fake_slate()
    c = pd.DataFrame([dict(player="Blake Corum", market="Rushing yards", threshold=71, yes_c=40, no_c=62),
                      dict(player="Nobody Here", market="Receptions", threshold=5, yes_c=50, no_c=50),
                      dict(player="Matthew Stafford", market="Passing yards", threshold=226, yes_c=50, no_c=52)])
    rows, missed = S.score_contracts(st, slate, c, cal={}, use_cal=False)
    assert missed["player"].tolist() == ["Nobody Here"]
    yes = rows[(rows["player"] == "Blake Corum") & (rows["side"] == "YES")].iloc[0]
    p = float(np.mean(slate[0].sims["LA"]["c"]["rush_yds"] >= 71))
    assert yes["ev_c"] == pytest.approx(100 * (p - 0.40 - 0.02))    # 2c fee at 40c
    assert len(rows[rows["player"] == "Matthew Stafford"]) == 2


def test_bias_shifts_p_over_and_keeps_raw_edge():
    st, slate = _FakeState(), _fake_slate()
    lines = {("DAL", "LA"): S.consensus_props(S.parse_props(_event()))}
    raw, _ = S.score_lines(st, slate, lines, cal={}, use_cal=False)
    adj, _ = S.score_lines(st, slate, lines, cal={}, use_cal=False, bias={"rush_yds": 0.045})
    r = raw[(raw.market == "Rushing yards") & (raw.side == "Over")].iloc[0]
    a = adj[(adj.market == "Rushing yards") & (adj.side == "Over")].iloc[0]
    assert a["p_model"] == pytest.approx(r["p_model"] - 0.045)
    assert a["edge_raw"] == pytest.approx(r["edge"])
    u = adj[(adj.market == "Rushing yards") & (adj.side == "Under")].iloc[0]
    assert u["p_model"] == pytest.approx(1 - a["p_model"])


def test_qb_uncertain_rows_wait():
    st, slate = _FakeState(), _fake_slate()
    slate[0].notes = {"LA": {"qb_uncertain": "X returning", "qb": "Matthew Stafford"}}
    lines = {("DAL", "LA"): S.consensus_props(S.parse_props(_event()))}
    rows, _ = S.score_lines(st, slate, lines, cal={}, use_cal=False)
    t = S.triage(rows, review_edge=1.0)
    assert set(t["tag"]) == {"Wait"} and set(t["why"]) == {"QB uncertain"}


def test_rank_contracts_picks_better_side():
    st, slate = _FakeState(), _fake_slate()
    c = pd.DataFrame([dict(player="Blake Corum", market="Rushing yards", threshold=71, yes_c=40, no_c=62)])
    rows, _ = S.score_contracts(st, slate, c, cal={}, use_cal=False)
    top, review = S.rank_contracts(rows, min_ev_c=-100, review_edge=1.0)
    assert len(top) == 1 and top.iloc[0]["ev_c"] == rows["ev_c"].max()


def test_bias_for_forms():
    b = {"rush_yds": {"RB": 0.045}, "pass_yds": -0.02}
    assert S.bias_for(b, "rush_yds", "RB") == 0.045
    assert S.bias_for(b, "rush_yds", "QB") == 0.0
    assert S.bias_for(b, "pass_yds", "QB") == -0.02          # flat form applies to every group
    assert S.bias_for(None, "rush_yds", "RB") == 0.0


def test_position_scoped_bias_leaves_qb_rushing_alone():
    st, slate = _FakeState(), _fake_slate()
    rng = np.random.default_rng(3)
    slate[0].sims["LA"]["q"]["rush_yds"] = rng.normal(8, 6, 4000).round()
    ev = {"bookmakers": [{"title": "DK", "markets": [{"key": "player_rush_yds", "outcomes": [
        {"name": "Over", "description": "Matthew Stafford", "price": -110, "point": 6.5},
        {"name": "Under", "description": "Matthew Stafford", "price": -110, "point": 6.5}]}]}]}
    lines = {("DAL", "LA"): S.consensus_props(S.parse_props(ev))}
    rows, _ = S.score_lines(st, slate, lines, cal={}, use_cal=False, bias={"rush_yds": {"RB": 0.045}})
    o = rows[rows.side == "Over"].iloc[0]
    assert o["edge"] == pytest.approx(o["edge_raw"])


def test_credits_per_fetch():
    assert S.credits_per_fetch(16, 5, "us", S.DEFAULT_BOOKS) == 80        # 5 books = one region
    assert S.credits_per_fetch(16, 5, "us,us2", None) == 160
    assert S.credits_per_fetch(16, 5, "us", ",".join(f"b{i}" for i in range(11))) == 160


def test_books_any_counts_books_at_any_line():
    ev = {"bookmakers": [
        {"title": "A", "markets": [{"key": "player_reception_yds", "outcomes": [
            {"name": "Over", "description": "X Y", "price": -110, "point": 48.5},
            {"name": "Under", "description": "X Y", "price": -110, "point": 48.5}]}]},
        {"title": "B", "markets": [{"key": "player_reception_yds", "outcomes": [
            {"name": "Over", "description": "X Y", "price": -110, "point": 49.5},
            {"name": "Under", "description": "X Y", "price": -110, "point": 49.5}]}]}]}
    c = S.consensus_props(S.parse_props(ev)).iloc[0]
    assert c["n_books"] == 1 and c["books_any"] == 2


def test_redact_and_key_format():
    url = "https://api.the-odds-api.com/v4/sports/x/events?apiKey=abc123&regions=us"
    assert "abc123" not in S.redact(url, "abc123")
    assert S.redact("bad key abc123 here", "abc123") == "bad key *** here"
    assert S.looks_like_odds_key("0123456789abcdef0123456789abcdef")
    assert not S.looks_like_odds_key('pkill -f "streamlit run"; sleep 1')


def test_odds_client_error_hides_key(monkeypatch):
    class R:
        status_code, reason, headers = 401, "Unauthorized", {}
        url = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl/events?apiKey=FAKEKEY123"
    monkeypatch.setattr(S.requests, "get", lambda *a, **k: R())
    with pytest.raises(S.requests.HTTPError) as e:
        S.OddsClient("FAKEKEY123").events()
    assert "FAKEKEY123" not in str(e.value) and "401" in str(e.value)


def test_recent_volume_and_role_check():
    stats = pd.DataFrame(dict(player_id=["c"] * 6, season=[2026] * 6, week=[9, 10, 11, 12, 13, 15],
                              carries=[5, 20, 20, 20, 20, 99], targets=[1] * 6, attempts=[0] * 6))
    rv = S.recent_volume(stats, 2026, 15)            # week 15 excluded; last 4 = weeks 10-13
    assert rv.loc["c", "carries"] == 20
    sp = dict(rush_att=np.full(1000, 10.0), played=np.ones(1000, bool))
    mv, r, flag = S.role_check(sp, "rush_yds", "c", rv)
    assert mv == 10 and r == 20 and flag and "carries" in flag
    sp["rush_att"] = np.full(1000, 19.0)
    assert S.role_check(sp, "rush_yds", "c", rv)[2] is None
    assert S.role_check(sp, "rush_yds", "nobody", rv)[2] is None


def test_triage_role_flag_goes_to_review():
    df = pd.DataFrame(dict(edge=[0.03, 0.03], p_plays=[1.0, 1.0], qb_flag=[None, None],
                           role_flag=["role: model 10.0 carries vs 20.0 last 4", None]))
    t = S.triage(df, review_edge=0.08)
    assert t["tag"].tolist() == ["Review", "Play"]
    assert t["why"].iloc[0].startswith("role:")
