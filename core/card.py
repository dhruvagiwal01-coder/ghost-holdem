"""Card representation using Cactus Kev's 32-bit prime encoding scheme.

Each card is represented as a 32-bit integer:
  - bits 0-7:   Prime number for the rank (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
  - bits 8-11:  Rank value (0=2, 1=3, ..., 12=Ace)
  - bits 12-15: Suit bitmask (1=Spades, 2=Hearts, 4=Diamonds, 8=Clubs)
  - bits 16-31: Rank bitmask (1 << rank)

Allows:
  1. Instant flush detection via bitwise AND of suit masks: (c1 & c2 & c3 & c4 & c5 & 0xF000) != 0
  2. Order-independent hand signature via prime multiplication: prod(c_i & 0xFF)
"""

from enum import IntEnum
from typing import List, Tuple, Union


class Rank(IntEnum):
    TWO = 0
    THREE = 1
    FOUR = 2
    FIVE = 3
    SIX = 4
    SEVEN = 5
    EIGHT = 6
    NINE = 7
    TEN = 8
    JACK = 9
    QUEEN = 10
    KING = 11
    ACE = 12


class Suit(IntEnum):
    SPADES = 1
    HEARTS = 2
    DIAMONDS = 4
    CLUBS = 8


# Prime numbers corresponding to ranks 2 through Ace
PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]

RANK_CHARS = "23456789TJQKA"
SUIT_CHARS = {
    Suit.SPADES: "s",
    Suit.HEARTS: "h",
    Suit.DIAMONDS: "d",
    Suit.CLUBS: "c",
}
CHAR_TO_SUIT = {
    "s": Suit.SPADES,
    "S": Suit.SPADES,
    "h": Suit.HEARTS,
    "H": Suit.HEARTS,
    "d": Suit.DIAMONDS,
    "D": Suit.DIAMONDS,
    "c": Suit.CLUBS,
    "C": Suit.CLUBS,
}
CHAR_TO_RANK = {c: Rank(i) for i, c in enumerate(RANK_CHARS)}

# ANSI display symbols and colors for terminal presentation
SUIT_SYMBOLS = {
    Suit.SPADES: "♠",
    Suit.HEARTS: "♥",
    Suit.DIAMONDS: "♦",
    Suit.CLUBS: "♣",
}

ANSI_RED = "\033[91m"
ANSI_BLUE = "\033[94m"
ANSI_RESET = "\033[0m"
ANSI_BOLD = "\033[1m"


class Card:
    """Immutable representation of a playing card using Cactus Kev encoding."""

    __slots__ = ("_code",)

    def __init__(self, code: int):
        self._code = code

    @classmethod
    def from_rank_suit(cls, rank: Union[Rank, int], suit: Suit) -> "Card":
        r = int(rank)
        s = int(suit)
        p = PRIMES[r]
        b = 1 << (16 + r)
        code = (b) | (s << 12) | (r << 8) | p
        return cls(code)

    @classmethod
    def from_str(cls, s: str) -> "Card":
        s = s.strip()
        if len(s) != 2:
            raise ValueError(f"Invalid card string: '{s}'. Expected 2 characters e.g. 'As', 'Kh', 'Td'.")
        r_char, s_char = s[0].upper(), s[1].lower()
        if r_char not in CHAR_TO_RANK:
            raise ValueError(f"Invalid rank: '{r_char}' in '{s}'")
        if s_char not in CHAR_TO_SUIT:
            raise ValueError(f"Invalid suit: '{s_char}' in '{s}'")
        return cls.from_rank_suit(CHAR_TO_RANK[r_char], CHAR_TO_SUIT[s_char])

    @property
    def code(self) -> int:
        return self._code

    @property
    def rank(self) -> Rank:
        return Rank((self._code >> 8) & 0xF)

    @property
    def suit(self) -> Suit:
        return Suit((self._code >> 12) & 0xF)

    @property
    def prime(self) -> int:
        return self._code & 0xFF

    @property
    def bitmask(self) -> int:
        return self._code >> 16

    def __repr__(self) -> str:
        return f"{RANK_CHARS[self.rank]}{SUIT_CHARS[self.suit]}"

    def __eq__(self, other) -> bool:
        if isinstance(other, Card):
            return self._code == other._code
        return False

    def __hash__(self) -> int:
        return hash(self._code)

    def __lt__(self, other: "Card") -> bool:
        return (self.rank, self.suit) < (other.rank, other.suit)

    def ansi_str(self) -> str:
        """Formatted string with terminal colors and unicode suit."""
        sym = SUIT_SYMBOLS[self.suit]
        r = RANK_CHARS[self.rank]
        if self.suit in (Suit.HEARTS, Suit.DIAMONDS):
            return f"{ANSI_RED}{ANSI_BOLD}{r}{sym}{ANSI_RESET}"
        else:
            return f"{ANSI_BLUE}{ANSI_BOLD}{r}{sym}{ANSI_RESET}"


class Deck:
    """Standard 52-card poker deck."""

    def __init__(self):
        self._cards = [
            Card.from_rank_suit(r, s)
            for r in range(13)
            for s in (Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS, Suit.CLUBS)
        ]

    @property
    def cards(self) -> List[Card]:
        return list(self._cards)

    @classmethod
    def full_deck(cls) -> List[Card]:
        return [
            Card.from_rank_suit(r, s)
            for r in range(13)
            for s in (Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS, Suit.CLUBS)
        ]


def parse_cards(card_str: str) -> List[Card]:
    """Parse space, comma, or continuous string of cards (e.g. 'AhKd', 'Ah Kd 2c', 'Ts,Js,Qs')."""
    cleaned = card_str.replace(",", " ").strip()
    tokens = [t for t in cleaned.split() if t]
    cards = []
    for tok in tokens:
        if len(tok) % 2 != 0:
            raise ValueError(f"Cannot parse card chunk: '{tok}'")
        for i in range(0, len(tok), 2):
            cards.append(Card.from_str(tok[i : i + 2]))
    return cards
