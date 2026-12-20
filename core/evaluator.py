"""High-speed 5-card and 7-card poker hand evaluator based on Cactus Kev's algorithm.

Every 5-card hand maps to an equivalence rank in [1, 7462]:
  1     = Royal Flush (A-K-Q-J-T suited)
  ...
  10    = Steel Wheel (5-4-3-2-A suited)
  11    = Four of a Kind (Quad Aces, King kicker)
  ...
  7462  = Worst High Card (7-5-4-3-2 offsuit)

Lower score is strictly better. Two hands tie iff their scores are equal.
7-card evaluation evaluates the best 5-card subset across all C(7, 5) = 21 combinations.
"""

from itertools import combinations
from typing import Dict, List, Sequence, Tuple
from .card import Card, Rank, PRIMES


class HandCategory:
    STRAIGHT_FLUSH = 1
    FOUR_OF_A_KIND = 2
    FULL_HOUSE = 3
    FLUSH = 4
    STRAIGHT = 5
    THREE_OF_A_KIND = 6
    TWO_PAIR = 7
    ONE_PAIR = 8
    HIGH_CARD = 9

    NAMES = {
        STRAIGHT_FLUSH: "Straight Flush",
        FOUR_OF_A_KIND: "Four of a Kind",
        FULL_HOUSE: "Full House",
        FLUSH: "Flush",
        STRAIGHT: "Straight",
        THREE_OF_A_KIND: "Three of a Kind",
        TWO_PAIR: "Two Pair",
        ONE_PAIR: "One Pair",
        HIGH_CARD: "High Card",
    }


class Evaluator:
    """Fast lookup Cactus Kev hand evaluator."""

    _flushes: Dict[int, int] = {}
    _unique5: Dict[int, int] = {}
    _products: Dict[int, int] = {}
    _initialized: bool = False

    @classmethod
    def _init_tables(cls):
        if cls._initialized:
            return

        # 1. Straight ranks (5 distinct ranks)
        straight_ranks = [
            0x1F00,  # A-K-Q-J-T
            0x0F80,  # K-Q-J-T-9
            0x07C0,  # Q-J-T-9-8
            0x03E0,  # J-T-9-8-7
            0x01F0,  # T-9-8-7-6
            0x00F8,  # 9-8-7-6-5
            0x007C,  # 8-7-6-5-4
            0x003E,  # 7-6-5-4-3
            0x001F,  # 6-5-4-3-2
            0x100F,  # 5-4-3-2-A (wheel)
        ]

        # Straight Flushes: ranks 1 to 10
        for i, mask in enumerate(straight_ranks):
            cls._flushes[mask] = i + 1

        # All 1287 distinct 5-card rank combinations out of 13 ranks
        all_unique5 = []
        for combo in combinations(range(12, -1, -1), 5):
            mask = sum(1 << r for r in combo)
            all_unique5.append(mask)

        # Flushes (non-straight) occupy ranks 323 to 1599 (1277 combinations)
        flush_rank = 323
        for mask in all_unique5:
            if mask not in cls._flushes:
                cls._flushes[mask] = flush_rank
                flush_rank += 1

        # Straights (non-flush) occupy ranks 1600 to 1609
        for i, mask in enumerate(straight_ranks):
            cls._unique5[mask] = 1600 + i

        # High Card occupies ranks 6186 to 7462 (1277 combinations)
        high_card_rank = 6186
        for mask in all_unique5:
            if mask not in cls._unique5:
                cls._unique5[mask] = high_card_rank
                high_card_rank += 1

        # 2. Paired hands using prime products
        # Four of a Kind: ranks 11 to 166
        rank = 11
        for quad in range(12, -1, -1):
            for kicker in range(12, -1, -1):
                if quad == kicker:
                    continue
                prod = (PRIMES[quad] ** 4) * PRIMES[kicker]
                cls._products[prod] = rank
                rank += 1

        # Full House: ranks 167 to 322
        rank = 167
        for trip in range(12, -1, -1):
            for pair in range(12, -1, -1):
                if trip == pair:
                    continue
                prod = (PRIMES[trip] ** 3) * (PRIMES[pair] ** 2)
                cls._products[prod] = rank
                rank += 1

        # Three of a Kind: ranks 1610 to 2467
        rank = 1610
        for trip in range(12, -1, -1):
            for kickers in combinations([r for r in range(12, -1, -1) if r != trip], 2):
                prod = (PRIMES[trip] ** 3) * PRIMES[kickers[0]] * PRIMES[kickers[1]]
                cls._products[prod] = rank
                rank += 1

        # Two Pair: ranks 2468 to 3325
        rank = 2468
        for p1, p2 in combinations(range(12, -1, -1), 2):
            for kicker in range(12, -1, -1):
                if kicker == p1 or kicker == p2:
                    continue
                prod = (PRIMES[p1] ** 2) * (PRIMES[p2] ** 2) * PRIMES[kicker]
                cls._products[prod] = rank
                rank += 1

        # One Pair: ranks 3326 to 6185
        rank = 3326
        for pair in range(12, -1, -1):
            for kickers in combinations([r for r in range(12, -1, -1) if r != pair], 3):
                prod = (PRIMES[pair] ** 2) * PRIMES[kickers[0]] * PRIMES[kickers[1]] * PRIMES[kickers[2]]
                cls._products[prod] = rank
                rank += 1

        cls._initialized = True

    @classmethod
    def evaluate_5(cls, c1: Card, c2: Card, c3: Card, c4: Card, c5: Card) -> int:
        """Evaluates a 5-card hand and returns its rank score in [1, 7462]. Lower is better."""
        if not cls._initialized:
            cls._init_tables()

        # Flush check
        suit_and = c1.code & c2.code & c3.code & c4.code & c5.code & 0xF000
        if suit_and:
            mask = (c1.code | c2.code | c3.code | c4.code | c5.code) >> 16
            return cls._flushes[mask]

        # Unique 5 check (straight or high card)
        mask = (c1.code | c2.code | c3.code | c4.code | c5.code) >> 16
        if mask in cls._unique5:
            return cls._unique5[mask]

        # Paired hand: prime product
        prod = (c1.code & 0xFF) * (c2.code & 0xFF) * (c3.code & 0xFF) * (c4.code & 0xFF) * (c5.code & 0xFF)
        return cls._products[prod]

    @classmethod
    def evaluate_7(cls, cards: Sequence[Card]) -> int:
        """Evaluates best 5-card hand out of 7 cards."""
        if len(cards) != 7:
            raise ValueError(f"Expected 7 cards, got {len(cards)}")
        if not cls._initialized:
            cls._init_tables()

        best = 7463
        for c5 in combinations(cards, 5):
            score = cls.evaluate_5(*c5)
            if score < best:
                best = score
        return best

    @classmethod
    def evaluate_cards(cls, cards: Sequence[Card]) -> int:
        """Evaluates best 5-card hand from 5, 6, or 7 cards."""
        n = len(cards)
        if n == 5:
            return cls.evaluate_5(*cards)
        elif n == 7:
            return cls.evaluate_7(cards)
        elif n == 6:
            if not cls._initialized:
                cls._init_tables()
            best = 7463
            for c5 in combinations(cards, 5):
                score = cls.evaluate_5(*c5)
                if score < best:
                    best = score
            return best
        else:
            raise ValueError(f"Hand evaluator requires 5 to 7 cards, received {n}")

    @classmethod
    def get_rank_class(cls, score: int) -> int:
        """Maps score [1, 7462] to HandCategory."""
        if score <= 10:
            return HandCategory.STRAIGHT_FLUSH
        elif score <= 166:
            return HandCategory.FOUR_OF_A_KIND
        elif score <= 322:
            return HandCategory.FULL_HOUSE
        elif score <= 1599:
            return HandCategory.FLUSH
        elif score <= 1609:
            return HandCategory.STRAIGHT
        elif score <= 2467:
            return HandCategory.THREE_OF_A_KIND
        elif score <= 3325:
            return HandCategory.TWO_PAIR
        elif score <= 6185:
            return HandCategory.ONE_PAIR
        else:
            return HandCategory.HIGH_CARD

    @classmethod
    def describe_rank(cls, score: int) -> str:
        cat = cls.get_rank_class(score)
        return HandCategory.NAMES[cat]
