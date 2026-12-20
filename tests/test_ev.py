"""Unit tests for Ghost Hold'em Decision Engine and EV formulations."""

import pytest

try:
    from Projects.ghost_holdem.core.card import parse_cards
    from Projects.ghost_holdem.engine.tri_party_equity import TriPartyEquityEngine
    from Projects.ghost_holdem.engine.decision_analyzer import DecisionEngine
except ImportError:
    from core.card import parse_cards
    from engine.tri_party_equity import TriPartyEquityEngine
    from engine.decision_analyzer import DecisionEngine


def test_fold_equity_break_even():
    dec_engine = DecisionEngine()
    pot = 20.0
    bet_x = 10.0
    # For a pure bluff facing a bet where baseline action is fold (EV=0),
    # break-even fold equity is f* = X / (P + X) = 10 / 30 = 0.3333
    expected_f_star = bet_x / (pot + bet_x)

    engine = TriPartyEquityEngine(seed=42)
    # Hero holds 7c 2d on rainbow board with no flush or pair
    hero = parse_cards("7c 2d")
    board = parse_cards("As Kd Qh Jc 9s")
    res = engine.simulate(hero, board, num_simulations=2000)

    # Hero faces a bet of 5 BB with 0 equity (baseline action is FOLD, EV=0)
    rec, sizings = dec_engine.evaluate_decisions(
        equity_result=res,
        pot=pot,
        jackpot=50.0,
        call_cost=5.0,
        custom_candidate_bets=[bet_x],
    )

    s10 = sizings[0]
    assert abs(s10.break_even_f - expected_f_star) < 0.05


def test_monster_jackpot_sensitivity():
    engine = TriPartyEquityEngine(seed=42)
    dec_engine = DecisionEngine()

    hero = parse_cards("As Ks")
    board = parse_cards("Qs Js Ts 2c 3d")
    res = engine.simulate(hero, board, num_simulations=2000)

    rec1, _ = dec_engine.evaluate_decisions(res, pot=10.0, jackpot=20.0, call_cost=0.0)
    rec2, _ = dec_engine.evaluate_decisions(res, pot=10.0, jackpot=50.0, call_cost=0.0)

    delta_j = 50.0 - 20.0  # 30 BB
    delta_ev = rec2.expected_value - rec1.expected_value
    assert abs(delta_ev - delta_j) < 1.0
