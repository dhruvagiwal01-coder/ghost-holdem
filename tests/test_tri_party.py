"""Unit tests for Tri-Party Monte Carlo Equity Engine."""

import pytest

try:
    from Projects.ghost_holdem.core.card import parse_cards
    from Projects.ghost_holdem.engine.tri_party_equity import TriPartyEquityEngine
except ImportError:
    from core.card import parse_cards
    from engine.tri_party_equity import TriPartyEquityEngine


def test_tri_party_probability_sum():
    engine = TriPartyEquityEngine(seed=123)
    hero = parse_cards("Ah Kh")
    board = parse_cards("Qh Jh 2c")
    res = engine.simulate(hero, board, num_simulations=5000)

    total_prob = res.p_hero_wins_both + res.p_opp_wins_both + res.p_ghost_wins_all
    assert abs(total_prob - 1.0) < 0.02, f"Total prob was {total_prob}"


def test_nut_hand_dominance():
    engine = TriPartyEquityEngine(seed=42)
    hero = parse_cards("As Ks")
    board = parse_cards("Qs Js Ts 2c 3d")
    res = engine.simulate(hero, board, num_simulations=3000)

    assert res.p_hero_wins_both >= 0.99
    assert res.p_ghost_wins_all == 0.0
    assert res.hurdle_survival_rate >= 0.99


def test_hurdle_survival_bounded():
    engine = TriPartyEquityEngine(seed=999)
    hero = parse_cards("7s 8s")
    board = parse_cards("Kd Qc 2h")
    res = engine.simulate(hero, board, num_simulations=3000)

    assert 0.0 <= res.hurdle_survival_rate <= 1.0
    assert res.p_hero_wins_both <= res.p_hero_beats_opp + 1e-4
