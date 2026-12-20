#!/usr/bin/env python3
"""Interactive Ghost Hold'em Decision & Equity Analyzer.

Analyzes optimal decisions in Ghost Hold'em under tri-party hurdle dynamics.

Usage examples:
  python ghost_analyzer.py --hand "Ah Kh" --board "Qh Jh 2c" --pot 15 --jackpot 50
  python ghost_analyzer.py --hand "7c 8c" --board "Kd 2s 3h" --pot 20 --jackpot 30 --call 5
  python ghost_analyzer.py  # Launches interactive prompt
"""

import argparse
import sys
from typing import List, Optional
try:
    from ..core.card import Card, parse_cards
    from ..core.evaluator import Evaluator
    from ..engine.tri_party_equity import TriPartyEquityEngine, TriPartyResult
    from ..engine.decision_analyzer import DecisionEngine, ActionRecommendation, SizingEvaluation
except ImportError:
    from core.card import Card, parse_cards
    from core.evaluator import Evaluator
    from engine.tri_party_equity import TriPartyEquityEngine, TriPartyResult
    from engine.decision_analyzer import DecisionEngine, ActionRecommendation, SizingEvaluation

# Formatting helpers
BOLD = "\033[1m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
MAGENTA = "\033[95m"
RESET = "\033[0m"


def print_card_strip(cards: List[Card]) -> str:
    return " ".join(c.ansi_str() for c in cards)


def format_table(
    headers: List[str],
    rows: List[List[str]],
    alignments: Optional[List[str]] = None,
) -> str:
    """Renders clean ASCII table with padded columns."""
    if alignments is None:
        alignments = ["<"] + [">"] * (len(headers) - 1)

    col_widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            # Strip ANSI codes for length calculation
            clean_len = len(cell.replace(BOLD, "").replace(GREEN, "").replace(YELLOW, "").replace(CYAN, "").replace(MAGENTA, "").replace(RESET, ""))
            if clean_len > col_widths[idx]:
                col_widths[idx] = clean_len

    sep_line = "+" + "+".join("-" * (w + 2) for w in col_widths) + "+"
    header_str = "| " + " | ".join(f"{h:{alignments[i]}{col_widths[i]}}" for i, h in enumerate(headers)) + " |"

    res = [sep_line, header_str, sep_line]
    for row in rows:
        formatted_cells = []
        for i, cell in enumerate(row):
            clean_len = len(cell.replace(BOLD, "").replace(GREEN, "").replace(YELLOW, "").replace(CYAN, "").replace(MAGENTA, "").replace(RESET, ""))
            pad = col_widths[i] - clean_len
            if alignments[i] == ">":
                formatted_cells.append(" " * pad + cell)
            else:
                formatted_cells.append(cell + " " * pad)
        res.append("| " + " | ".join(formatted_cells) + " |")
    res.append(sep_line)
    return "\n".join(res)


def run_analysis(
    hand_str: str,
    board_str: str = "",
    pot: float = 10.0,
    jackpot: float = 25.0,
    call_cost: float = 0.0,
    stack: float = 100.0,
    range_type: str = "random",
    sims: int = 15000,
):
    try:
        hero_hand = parse_cards(hand_str)
        board = parse_cards(board_str) if board_str.strip() else []
    except Exception as e:
        print(f"Error parsing cards: {e}")
        return

    if len(hero_hand) != 2:
        print(f"Error: Hero must have 2 cards, got {len(hero_hand)}")
        return

    print("\n" + "=" * 65)
    print(f"{BOLD}{MAGENTA}   GHOST HOLD'EM ANALYTICAL DECISION & EV SOLVER{RESET}")
    print("=" * 65)

    print(f"\n{BOLD}Game State:{RESET}")
    print(f"  Hero Cards      : {print_card_strip(hero_hand)}")
    print(f"  Board Cards     : {print_card_strip(board) if board else '(Pre-Flop)'}")
    print(f"  Active Pot (P)  : {BOLD}{pot:.1f} BB{RESET}")
    print(f"  Ghost Jackpot(J): {BOLD}{YELLOW}{jackpot:.1f} BB{RESET}")
    if call_cost > 0:
        print(f"  Facing Bet (C)  : {BOLD}{call_cost:.1f} BB{RESET}")
    print(f"  Effective Stack : {stack:.1f} BB")
    print(f"  Opponent Range  : {range_type.upper()}")

    print(f"\nSimulating {sims:,} tri-party Monte Carlo rollouts against Ghost barrier...")
    engine = TriPartyEquityEngine(seed=42)
    equity_res = engine.simulate(
        hero_hand=hero_hand,
        board=board,
        opp_range_type=range_type,
        num_simulations=sims,
    )

    dec_engine = DecisionEngine()
    rec, sizings = dec_engine.evaluate_decisions(
        equity_result=equity_res,
        pot=pot,
        jackpot=jackpot,
        call_cost=call_cost,
        stack=stack,
    )

    # 1. Equity breakdown
    print(f"\n{BOLD}Tri-Party Equity Breakdown:{RESET}")
    eq_headers = ["Metric", "Probability", "Strategic Significance"]
    eq_rows = [
        [
            "P(Hero Wins Both)",
            f"{equity_res.p_hero_wins_both:.1%}",
            f"Claims Active Pot ({pot:.1f}) + Jackpot ({jackpot:.1f}) = {pot+jackpot:.1f} BB",
        ],
        [
            "P(Opponent Wins Both)",
            f"{equity_res.p_opp_wins_both:.1%}",
            "Opponent defeats Hero and Ghost at showdown",
        ],
        [
            "P(Ghost Wins All)",
            f"{equity_res.p_ghost_wins_all:.1%}",
            f"Active pot surrendered; Jackpot rolls over to {jackpot + pot:.1f} BB",
        ],
        [
            "Heads-Up Eq vs Opponent",
            f"{equity_res.p_hero_beats_opp:.1%}",
            "Standard 2-player equity without the Ghost hurdle",
        ],
        [
            "Ghost Hurdle Survival Rate",
            f"{equity_res.hurdle_survival_rate:.1%}",
            "P(Hero > Ghost | Hero > Opponent) [Option Barrier Survival]",
        ],
    ]
    print(format_table(eq_headers, eq_rows, ["<", ">", "<"]))

    # 2. Sizing and EV Table
    if sizings:
        print(f"\n{BOLD}Bet Sizing Expected Value & Fold Equity Frontier:{RESET}")
        size_headers = ["Action / Bet", "Size (BB)", "Size (% Pot)", "Assumed f", "Break-Even f*", "EV (BB)"]
        size_rows = []

        # Baseline row
        base_name = "CHECK" if call_cost == 0 else ("CALL" if rec.action == "CALL" else "FOLD")
        base_ev_str = f"{rec.expected_value:+.2f}"
        if rec.action in ("CHECK", "CALL", "FOLD"):
            base_ev_str = f"{GREEN}{BOLD}{base_ev_str}{RESET}"
        size_rows.append([
            f"{base_name} (Baseline)",
            f"{call_cost:.1f}" if call_cost > 0 else "0.0",
            "0%",
            "--",
            "--",
            base_ev_str,
        ])

        for s in sizings:
            ev_str = f"{s.ev:+.2f}"
            if rec.action not in ("CHECK", "CALL", "FOLD") and abs(s.size_chips - rec.bet_size) < 1e-2:
                ev_str = f"{GREEN}{BOLD}{ev_str} ★{RESET}"
            size_rows.append([
                f"BET {s.size_chips:.1f} BB",
                f"{s.size_chips:.1f}",
                f"{s.size_pot_pct:.0f}%",
                f"{s.assumed_f:.1%}",
                f"{s.break_even_f:.1%}",
                ev_str,
            ])
        print(format_table(size_headers, size_rows, ["<", ">", ">", ">", ">", ">"]))

    # 3. Action Recommendation
    print(f"\n{BOLD}RECOMMENDED ACTION:{RESET}")
    act_color = GREEN if rec.action in ("BET_SMALL", "BET_MEDIUM", "BET_LARGE", "ALL_IN", "CALL") else YELLOW
    print(f"  {BOLD}Action{RESET}        : {act_color}{BOLD}{rec.action}{RESET}" + (f" ({rec.bet_size:.1f} BB)" if rec.bet_size > 0 else ""))
    print(f"  {BOLD}Expected Profit{RESET}: {BOLD}{rec.expected_value:+.2f} BB{RESET}")
    print(f"  {BOLD}Rationale{RESET}      : {rec.strategic_rationale}")
    print("=" * 65 + "\n")


def interactive_cli():
    print("\n" + "=" * 55)
    print("  Welcome to the Ghost Hold'em Analytical Solver")
    print("=" * 55)
    try:
        hand_in = input("Enter Hero hole cards (e.g. 'Ah Kd' or '7c 8c'): ").strip()
        if not hand_in:
            hand_in = "Ah Kd"

        board_in = input("Enter Board cards (leave empty for preflop, or e.g. 'Kh 7c 2d'): ").strip()

        pot_in = input("Enter Active Pot in BB (default 10): ").strip()
        pot = float(pot_in) if pot_in else 10.0

        jackpot_in = input("Enter Ghost Jackpot in BB (default 25): ").strip()
        jackpot = float(jackpot_in) if jackpot_in else 25.0

        call_in = input("Enter Call Cost if facing bet (default 0 for check): ").strip()
        call_cost = float(call_in) if call_in else 0.0

        range_in = input("Enter Opponent Range (random, top15, top30, top50) [default random]: ").strip().lower()
        if not range_in:
            range_in = "random"

        run_analysis(
            hand_str=hand_in,
            board_str=board_in,
            pot=pot,
            jackpot=jackpot,
            call_cost=call_cost,
            range_type=range_in,
        )
    except (KeyboardInterrupt, EOFError):
        print("\nExiting.")


def main():
    parser = argparse.ArgumentParser(description="Ghost Hold'em Equity & Decision Engine")
    parser.add_argument("--hand", type=str, help="Hero hole cards (e.g. 'Ah Kh')")
    parser.add_argument("--board", type=str, default="", help="Board cards (e.g. 'Qh Jh 2c')")
    parser.add_argument("--pot", type=float, default=10.0, help="Current active pot in BB")
    parser.add_argument("--jackpot", type=float, default=25.0, help="Current Ghost Jackpot in BB")
    parser.add_argument("--call", type=float, default=0.0, help="Facing call cost in BB")
    parser.add_argument("--stack", type=float, default=100.0, help="Effective stack in BB")
    parser.add_argument("--range", type=str, default="random", choices=["random", "top15", "top30", "top50"], help="Opponent range")
    parser.add_argument("--sims", type=int, default=15000, help="Number of Monte Carlo simulations")

    args = parser.parse_args()

    if args.hand:
        run_analysis(
            hand_str=args.hand,
            board_str=args.board,
            pot=args.pot,
            jackpot=args.jackpot,
            call_cost=args.call,
            stack=args.stack,
            range_type=args.range,
            sims=args.sims,
        )
    else:
        interactive_cli()


if __name__ == "__main__":
    main()
