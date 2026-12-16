"""Choice-set share split (v3.3): recovers who gets the ball when everyone is healthy."""

import numpy as np

from gambit import model as M


def _simulate(true, presence, n_per_game=25, seed=0):
    rng = np.random.default_rng(seed)
    counts = np.zeros(presence.shape)
    for g, pres in enumerate(presence):
        p = true * pres
        counts[g] = rng.multinomial(n_per_game, p / p.sum())
    return counts


def test_recovers_split_when_starter_misses_games():
    true = np.array([0.70, 0.20, 0.10])                 # starter, RB2, RB3
    pres = np.ones((16, 3), bool)
    pres[:6, 0] = False                                  # starter out for 6 of 16 games
    counts = _simulate(true, pres)
    s = M._choice_set_split(pres, counts, np.ones(16), prior=np.ones(3), prior_n=1.0)
    assert np.allclose(s, true, atol=0.06)
    # the legacy estimator (share when he plays, renormalized) shortchanges the starter
    share_when_playing = counts.sum(0) / (counts.sum(1)[:, None] * pres).sum(0)
    legacy = share_when_playing / share_when_playing.sum()
    assert legacy[0] < s[0] - 0.05


def test_prior_only_player_gets_prior_split():
    pres = np.zeros((0, 2), bool)
    s = M._choice_set_split(pres, np.zeros((0, 2)), np.zeros(0), prior=np.array([0.6, 0.2]), prior_n=8.0)
    assert np.allclose(s, [0.75, 0.25])


def test_weights_follow_recency():
    pres = np.ones((10, 2), bool)
    counts = np.array([[20, 5]] * 5 + [[5, 20]] * 5, float)   # role flipped halfway
    flat = M._choice_set_split(pres, counts, np.ones(10), np.ones(2), 1.0)
    recent = M._choice_set_split(pres, counts, 0.7 ** np.arange(9, -1, -1), np.ones(2), 1.0)
    assert abs(flat[0] - 0.5) < 0.02 and recent[1] > 0.7
