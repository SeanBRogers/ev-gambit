"""Research program: price cap, sharp reference, line snapshots, hypothesis rollups."""

import numpy as np
import pandas as pd
import pytest

from gambit import research as R
from gambit import slate as S


def test_hypotheses_load_and_labels():
    h = R.load_hypotheses()
    assert {"H1", "H2", "H3", "H4", "H5"} <= set(h)
    opts = R.hypothesis_options(h)
    assert opts[0].startswith("H1 · ") and opts[-1] == "untagged"
    assert R.hypothesis_key(opts[0]) == "H1" and R.hypothesis_key("untagged") == ""


def test_implied_cents_accepts_cents_and_american():
    assert R.to_implied_cents(55) == 55
    assert R.to_implied_cents(-200) == pytest.approx(100 * 2 / 3)
    assert R.to_implied_cents(+150) == pytest.approx(40)
    assert np.isnan(R.to_implied_cents("")) and np.isnan(R.to_implied_cents(None))


def test_price_cap_american_and_cents():
    assert R.within_cap_american(-150, -200) and R.within_cap_american(-200, -200)
    assert not R.within_cap_american(-250, -200)
    assert R.within_cap_american(+120, -200) and R.within_cap_american(np.nan, -200)
    assert R.within_cap_american(-900, None)
    # DK: 64c + 2c fee = 66c <= 66.7c passes; 65c + 2c = 67c does not
    assert R.within_cap_cents(64, -200) and not R.within_cap_cents(65, -200)
    df = pd.DataFrame(dict(best_price=[-150.0, -260.0, 110.0, np.nan]))
    assert R.apply_price_cap(df, -200, "book")["best_price"].tolist()[:2] == [-150.0, 110.0]
    assert len(R.apply_price_cap(df, -200, "book")) == 3
    assert len(R.apply_price_cap(df, None, "book")) == 4


def _event_with_sharp():
    return {"bookmakers": [
        {"key": "draftkings", "title": "DraftKings", "markets": [{"key": "player_rush_yds", "outcomes": [
            {"name": "Over", "description": "Blake Corum", "price": -115, "point": 70.5},
            {"name": "Under", "description": "Blake Corum", "price": -105, "point": 70.5}]}]},
        {"key": "pinnacle", "title": "Pinnacle", "markets": [{"key": "player_rush_yds", "outcomes": [
            {"name": "Over", "description": "Blake Corum", "price": -130, "point": 70.5},
            {"name": "Under", "description": "Blake Corum", "price": +110, "point": 70.5},
            {"name": "Over", "description": "Other Guy", "price": -110, "point": 40.5},
            {"name": "Under", "description": "Other Guy", "price": -110, "point": 40.5}]}]},
        {"key": "fanduel", "title": "FanDuel", "markets": [{"key": "player_rush_yds", "outcomes": [
            {"name": "Over", "description": "Other Guy", "price": -110, "point": 42.5},
            {"name": "Under", "description": "Other Guy", "price": -110, "point": 42.5}]}]}]}


def test_split_and_attach_sharp_same_line_only():
    props = S.parse_props(_event_with_sharp())
    assert set(props["book_key"]) == {"draftkings", "pinnacle", "fanduel"}
    soft, sharp = R.split_books(props, {"pinnacle"})
    assert "pinnacle" not in set(soft["book_key"]) and set(sharp["book_key"]) == {"pinnacle"}
    c = R.attach_sharp(S.consensus_props(soft), S.consensus_props(sharp)).set_index("player")
    o, u = 130 / 230, 100 / 210
    assert c.loc["Blake Corum", "p_sharp_over"] == pytest.approx(o / (o + u))
    # Other Guy: soft line 42.5, sharp 40.5 -> different bet, no sharp probability
    assert np.isnan(c.loc["Other Guy", "p_sharp_over"]) and c.loc["Other Guy", "sharp_line"] == 40.5


class _FakeState:
    def __init__(self):
        self.players = pd.DataFrame({"name": ["Blake Corum"], "position": ["RB"], "group": ["RB"]}, index=["c"])


def _fake_slate():
    rng = np.random.default_rng(0)
    corum = dict(rush_yds=rng.normal(80, 25, 4000).round(), tds=rng.poisson(0.9, 4000),
                 played=np.ones(4000, bool), p_play=1.0)
    return [S.GameSim(("DAL", "LA"), "DAL @ LA", 3.5, 51.5, "test", 0.0, "", {"LA": {"c": corum, "meta": {}}})]


def test_score_lines_carries_sharp_ev():
    props = S.parse_props(_event_with_sharp())
    soft, sharp = R.split_books(props, {"pinnacle"})
    lines = {("DAL", "LA"): R.attach_sharp(S.consensus_props(soft), S.consensus_props(sharp))}
    rows, _ = S.score_lines(_FakeState(), _fake_slate(), lines, cal={}, use_cal=False)
    r = rows[rows["player"] == "Blake Corum"].set_index("side")
    o, u = 130 / 230, 100 / 210
    ps = o / (o + u)
    assert r.loc["Over", "p_sharp"] == pytest.approx(ps)
    assert r.loc["Under", "p_sharp"] == pytest.approx(1 - ps)
    # best soft Over is DK -115: EV vs sharp = ps * 100/115 - (1 - ps)
    assert r.loc["Over", "ev_vs_sharp"] == pytest.approx(ps * 100 / 115 - (1 - ps))
    assert r.loc["Over", "edge_vs_sharp"] == pytest.approx(r.loc["Over", "p_model"] - ps)


def test_snapshots_and_jitter(tmp_path):
    def cons(line, p):
        return pd.DataFrame([dict(player="Blake Corum", market="rush_yds", line=line, p_mkt_over=p,
                                  best_over=(-110.0, "DK"), best_under=(-110.0, "FD"), n_books=3)])
    f = tmp_path / "snaps.csv"
    R.append_snapshots(f, R.snapshot_frame({("DAL", "LA"): cons(70.5, 0.50)}, "2026-12-20T10:00:00", 16))
    R.append_snapshots(f, R.snapshot_frame({("DAL", "LA"): cons(70.5, 0.505)}, "2026-12-20T12:00:00", 16))
    allx = R.append_snapshots(f, R.snapshot_frame({("DAL", "LA"): cons(72.5, 0.52)}, "2026-12-20T15:00:00", 16))
    assert len(allx) == 3
    j = R.jitter(allx).iloc[0]
    assert j["n_snaps"] == 3 and j["line_open"] == 70.5 and j["line_last"] == 72.5
    assert j["line_move"] == 2.0 and j["p_move"] == pytest.approx(0.02)
    assert j["n_moves"] == 1          # the 0.5-pt price wiggle is below the step; the line move counts
    assert R.side_move("Over", 2.0, 0.02) == "toward" and R.side_move("Under", 2.0, 0.02) == "away"
    assert R.side_move("Over", 0.0, -0.03) == "away" and R.side_move("Over", 0.0, 0.004) == "flat"


def test_rollup_by_hypothesis_and_trust():
    led = pd.DataFrame([
        dict(hypothesis="H1", trust=4, entry_price=50, closing_price=55, result=1),
        dict(hypothesis="H1", trust=4, entry_price=-150, closing_price=-170, result=1),
        dict(hypothesis="H1", trust=2, entry_price=52, closing_price=50, result=0),
        dict(hypothesis="", trust=3, entry_price=48, closing_price="", result=""),
    ])
    r = R.rollup(led, "hypothesis").set_index("hypothesis")
    assert r.loc["H1", "bets"] == 3 and r.loc["H1", "with_close"] == 3
    clv = [5, 100 * 170 / 270 - 60, -2]
    assert r.loc["H1", "mean_clv_c"] == pytest.approx(np.mean(clv), abs=0.01)
    assert r.loc["H1", "hit_rate"] == pytest.approx(2 / 3, abs=0.001)
    assert r.loc["H1", "implied"] == pytest.approx((0.50 + 0.60 + 0.52) / 3, abs=0.001)
    assert r.loc["H1", "status"] == "too few to judge"
    assert r.loc["untagged", "bets"] == 1 and r.loc["untagged", "with_close"] == 0
    t = R.rollup(led, "trust").set_index("trust")
    assert t.loc["4", "bets"] == 2
