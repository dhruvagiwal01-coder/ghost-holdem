"""Unit tests for Card representation and Cactus Kev 5-of-7 hand evaluator."""

import pytest

try:
    from Projects.ghost_holdem.core.card import Card, Deck, Rank, Suit, parse_cards
    from Projects.ghost_holdem.core.evaluator import Evaluator, HandCategory
except ImportError:
    from core.card import Card, Deck, Rank, Suit, parse_cards
    from core.evaluator import Evaluator, HandCategory


def test_card_parsing():
    c = Card.from_str("As")
    assert c.rank == Rank.ACE
    assert c.suit == Suit.SPADES

    c2 = Card.from_str("2c")
    assert c2.rank == Rank.TWO
    assert c2.suit == Suit.CLUBS

    cards = parse_cards("Ah Kd Qs")
    assert len(cards) == 3
    assert repr(cards[0]) == "Ah"
    assert repr(cards[1]) == "Kd"
    assert repr(cards[2]) == "Qs"


def test_deck_completeness():
    deck = Deck()
    assert len(deck.cards) == 52
    assert len(set(deck.cards)) == 52


def test_royal_flush_beats_all():
    Evaluator._init_tables()
    royal = parse_cards("As Ks Qs Js Ts")
    score_royal = Evaluator.evaluate_5(*royal)
    assert score_royal == 1  # 1 is theoretical best score
    assert Evaluator.get_rank_class(score_royal) == HandCategory.STRAIGHT_FLUSH

    quad_aces = parse_cards("Ah As Ad Ac Kh")
    score_quads = Evaluator.evaluate_5(*quad_aces)
    assert score_quads > score_royal
    assert Evaluator.get_rank_class(score_quads) == HandCategory.FOUR_OF_A_KIND


def test_hand_hierarchy():
    Evaluator._init_tables()
    hands = [
        ("As Ks Qs Js Ts", HandCategory.STRAIGHT_FLUSH),
        ("Ah As Ad Ac Kh", HandCategory.FOUR_OF_A_KIND),
        ("Kh Ks Kd 2c 2h", HandCategory.FULL_HOUSE),
        ("As Js 8s 6s 2s", HandCategory.FLUSH),
        ("9c 8d 7s 6h 5c", HandCategory.STRAIGHT),
        ("Qh Qs Qd 5c 3d", HandCategory.THREE_OF_A_KIND),
        ("Jh Js 9c 9d 4s", HandCategory.TWO_PAIR),
        ("Ah Ac 8s 5d 3c", HandCategory.ONE_PAIR),
        ("Kd Jc 8s 5d 2c", HandCategory.HIGH_CARD),
    ]

    scores = []
    for hand_str, cat in hands:
        cards = parse_cards(hand_str)
        s = Evaluator.evaluate_5(*cards)
        assert Evaluator.get_rank_class(s) == cat
        scores.append(s)

    for i in range(len(scores) - 1):
        assert scores[i] < scores[i + 1], f"Hand {hands[i][0]} should beat {hands[i+1][0]}"


def test_evaluate_7_cards():
    cards = parse_cards("As Ks 8s 4s 2s Th Td")
    score = Evaluator.evaluate_7(cards)
    assert Evaluator.get_rank_class(score) == HandCategory.FLUSH
