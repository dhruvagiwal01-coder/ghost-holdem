"""Tri-Party Monte Carlo Equity Engine for Ghost Hold'em.

In Ghost Hold'em, every hand pits Hero, Villain (active opponent), and a passive Ghost.
The Ghost never bets and is dealt 2 random unseen cards.

Key Equity Metrics computed:
  1. p_hero_wins_both: P(Hero > Opponent AND Hero > Ghost)
     -> Hero collects Active Pot (P) + Ghost Jackpot (J).
  2. p_ghost_wins_all: P(Ghost > Hero AND Ghost > Opponent)
     -> Ghost defeats both players; Active Pot (P) rolls over to Jackpot (J_new = J + P).
  3. p_hero_beats_opp: P(Hero > Opponent)
     -> Classical Heads-Up equity (without Ghost barrier).
  4. p_hero_beats_ghost: P(Hero > Ghost)
     -> Hurdle survival probability against random ghost cards.
  5. p_opp_wins_both: P(Opponent > Hero AND Opponent > Ghost)
     -> Opponent collects P + J.
  6. p_tie: Fractional ties for split-pot scenarios.
"""

from dataclasses import dataclass
import random
from typing import Dict, List, Optional, Sequence, Set, Tuple
try:
    from ..core.card import Card, Deck, Rank, Suit, parse_cards
    from ..core.evaluator import Evaluator, HandCategory
except ImportError:
    from core.card import Card, Deck, Rank, Suit, parse_cards
    from core.evaluator import Evaluator, HandCategory


@dataclass
class TriPartyResult:
    """Detailed tri-party equity metrics."""
    # Joint probabilities
    p_hero_wins_both: float      # Hero wins showdown: claims P + J
    p_opp_wins_both: float       # Opponent wins showdown: claims P + J
    p_ghost_wins_all: float      # Ghost defeats both: pot rolls over into Jackpot
    p_active_split_beat_ghost: float  # Hero and Opponent tie, both beat Ghost

    # Marginal probabilities
    p_hero_beats_opp: float      # Classical Heads-Up equity vs Opponent
    p_hero_beats_ghost: float    # Marginal hurdle rate vs Ghost
    p_opp_beats_ghost: float     # Marginal opponent hurdle rate vs Ghost

    # Hand category breakdown
    hero_made_hand_dist: Dict[str, float]
    ghost_made_hand_dist: Dict[str, float]

    # Meta
    simulations_run: int
    board_cards_dealt: int

    @property
    def hurdle_survival_rate(self) -> float:
        """P(Hero > Ghost | Hero > Opponent).

        Measures how often winning against the human opponent survives the Ghost barrier.
        """
        if self.p_hero_beats_opp > 1e-6:
            return self.p_hero_wins_both / self.p_hero_beats_opp
        return 0.0

    @property
    def rollover_rate(self) -> float:
        """Probability that nobody claims the pot and it rolls over to the Ghost Jackpot."""
        return self.p_ghost_wins_all


# Standard pre-flop hand rankings (top 15%, top 30%, top 50%, 100%)
PREFLOP_TOP_15 = {
    "AA", "KK", "QQ", "JJ", "TT", "99", "88",
    "AKs", "AQs", "AJs", "ATs", "KQs", "KJs", "QJs", "JTs",
    "AKo", "AQo", "AJo", "KQo"
}

PREFLOP_TOP_30 = PREFLOP_TOP_15 | {
    "77", "66", "55",
    "A9s", "A8s", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
    "KTs", "QTs", "J9s", "T9s", "98s", "87s",
    "ATo", "KJo", "QJo", "KTo", "QTo", "JTo"
}

PREFLOP_TOP_50 = PREFLOP_TOP_30 | {
    "44", "33", "22",
    "K9s", "K8s", "Q9s", "Q8s", "J8s", "T8s", "97s", "86s", "76s", "65s", "54s",
    "A9o", "A8o", "K9o", "Q9o", "J9o", "T9o", "98o"
}


def classify_hole_cards(c1: Card, c2: Card) -> str:
    """Returns canonical label for 2 hole cards e.g. 'AKs', 'AKo', '77'."""
    r1, r2 = c1.rank, c2.rank
    if r1 < r2:
        r1, r2 = r2, r1
        c1, c2 = c2, c1
    r_str = f"23456789TJQKA"[r1] + f"23456789TJQKA"[r2]
    if r1 == r2:
        return r_str
    if c1.suit == c2.suit:
        return r_str + "s"
    return r_str + "o"


class TriPartyEquityEngine:
    """Monte Carlo tri-party equity calculator for Ghost Hold'em."""

    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
        Evaluator._init_tables()
        self._all_cards = Deck.full_deck()

    def simulate(
        self,
        hero_hand: Sequence[Card],
        board: Sequence[Card] = (),
        opp_range_type: str = "random",  # 'random', 'top15', 'top30', 'top50'
        num_simulations: int = 15000,
    ) -> TriPartyResult:
        """Simulate tri-party outcomes across Hero, Villain, and Ghost.

        Args:
            hero_hand: 2 cards held by Hero.
            board: 0, 3, 4, or 5 community cards.
            opp_range_type: Filtering for Opponent hole cards.
            num_simulations: Number of Monte Carlo rollouts.

        Returns:
            TriPartyResult containing all joint and conditional probabilities.
        """
        if len(hero_hand) != 2:
            raise ValueError(f"Hero must have exactly 2 hole cards, got {len(hero_hand)}")
        if len(board) not in (0, 3, 4, 5):
            raise ValueError(f"Board must have 0, 3, 4, or 5 cards, got {len(board)}")

        dead_set: Set[Card] = set(hero_hand) | set(board)
        deck_pool: List[Card] = [c for c in self._all_cards if c not in dead_set]

        # Pre-filter candidate opponent combos if range is constrained
        target_range: Optional[Set[str]] = None
        if opp_range_type == "top15":
            target_range = PREFLOP_TOP_15
        elif opp_range_type == "top30":
            target_range = PREFLOP_TOP_30
        elif opp_range_type == "top50":
            target_range = PREFLOP_TOP_50

        # Pre-generate valid opponent combos from remaining deck
        candidate_opp_combos: List[Tuple[Card, Card]] = []
        n_deck = len(deck_pool)
        for i in range(n_deck):
            for j in range(i + 1, n_deck):
                c1, c2 = deck_pool[i], deck_pool[j]
                if target_range is None or classify_hole_cards(c1, c2) in target_range:
                    candidate_opp_combos.append((c1, c2))

        if not candidate_opp_combos:
            raise ValueError(f"No valid opponent hands found matching range '{opp_range_type}' with current board/dead cards.")

        cards_needed_board = 5 - len(board)

        # Counters
        hero_wins_both = 0.0
        opp_wins_both = 0.0
        ghost_wins_all = 0.0
        active_split_beat_ghost = 0.0

        hero_beats_opp_cnt = 0.0
        hero_beats_ghost_cnt = 0.0
        opp_beats_ghost_cnt = 0.0

        hero_made_hist: Dict[str, int] = {name: 0 for name in HandCategory.NAMES.values()}
        ghost_made_hist: Dict[str, int] = {name: 0 for name in HandCategory.NAMES.values()}

        # Simulation loop
        for _ in range(num_simulations):
            # 1. Sample opponent hand
            opp_c1, opp_c2 = random.choice(candidate_opp_combos)

            # 2. Remaining cards after Hero, Opponent, and initial board
            rem_pool = [c for c in deck_pool if c != opp_c1 and c != opp_c2]

            # 3. Sample Ghost hand (2 cards) and remaining board cards in one sample
            total_draw = 2 + cards_needed_board
            drawn = random.sample(rem_pool, total_draw)
            ghost_c1, ghost_c2 = drawn[0], drawn[1]
            runout_board = list(board) + drawn[2:]

            # 4. Evaluate each entity (best 5 of 7)
            hero_7 = list(hero_hand) + runout_board
            opp_7 = [opp_c1, opp_c2] + runout_board
            ghost_7 = [ghost_c1, ghost_c2] + runout_board

            s_hero = Evaluator.evaluate_7(hero_7)
            s_opp = Evaluator.evaluate_7(opp_7)
            s_ghost = Evaluator.evaluate_7(ghost_7)

            # Record made hands
            hero_made_hist[Evaluator.describe_rank(s_hero)] += 1
            ghost_made_hist[Evaluator.describe_rank(s_ghost)] += 1

            # Marginal counts (lower score = stronger hand)
            if s_hero < s_opp:
                hero_beats_opp_cnt += 1.0
            elif s_hero == s_opp:
                hero_beats_opp_cnt += 0.5

            if s_hero < s_ghost:
                hero_beats_ghost_cnt += 1.0
            elif s_hero == s_ghost:
                hero_beats_ghost_cnt += 0.5

            if s_opp < s_ghost:
                opp_beats_ghost_cnt += 1.0
            elif s_opp == s_ghost:
                opp_beats_ghost_cnt += 0.5

            # Tri-party joint resolution
            # Scenario A: Hero strictly beats Opponent
            if s_hero < s_opp:
                if s_hero < s_ghost:
                    # Hero claims P + J
                    hero_wins_both += 1.0
                elif s_hero == s_ghost:
                    # Hero ties Ghost: splits pot/jackpot with ghost
                    hero_wins_both += 0.5
                    ghost_wins_all += 0.5
                else:
                    # Ghost beats Hero (and thus Ghost beats both active players)
                    ghost_wins_all += 1.0

            # Scenario B: Opponent strictly beats Hero
            elif s_opp < s_hero:
                if s_opp < s_ghost:
                    # Opponent claims P + J
                    opp_wins_both += 1.0
                elif s_opp == s_ghost:
                    opp_wins_both += 0.5
                    ghost_wins_all += 0.5
                else:
                    # Ghost beats Opponent (and beats both active players)
                    ghost_wins_all += 1.0

            # Scenario C: Active players tie (s_hero == s_opp)
            else:
                if s_hero < s_ghost:
                    # Both active players tie and both beat Ghost -> split P + J
                    active_split_beat_ghost += 1.0
                    hero_wins_both += 0.5
                    opp_wins_both += 0.5
                elif s_hero == s_ghost:
                    # All three tie
                    active_split_beat_ghost += 0.333
                    hero_wins_both += 0.333
                    opp_wins_both += 0.333
                    ghost_wins_all += 0.334
                else:
                    # Ghost beats both tied players
                    ghost_wins_all += 1.0

        n = float(num_simulations)
        return TriPartyResult(
            p_hero_wins_both=hero_wins_both / n,
            p_opp_wins_both=opp_wins_both / n,
            p_ghost_wins_all=ghost_wins_all / n,
            p_active_split_beat_ghost=active_split_beat_ghost / n,
            p_hero_beats_opp=hero_beats_opp_cnt / n,
            p_hero_beats_ghost=hero_beats_ghost_cnt / n,
            p_opp_beats_ghost=opp_beats_ghost_cnt / n,
            hero_made_hand_dist={k: v / n for k, v in hero_made_hist.items()},
            ghost_made_hand_dist={k: v / n for k, v in ghost_made_hist.items()},
            simulations_run=num_simulations,
            board_cards_dealt=len(board),
        )
