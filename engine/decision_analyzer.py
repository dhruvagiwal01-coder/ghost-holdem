"""Game-Theoretic Decision and Expected Value (EV) Engine for Ghost Hold'em.

Formalizes the tri-party payoffs, barrier hurdle dynamics, and optimal action selection.

Payoff Architecture:
  1. Fold:
     EV = 0.0 (relative to decision node)

  2. Call / Check (cost = C):
     EV(Call) = E_both * (P + J) - (1 - E_both) * C
     where:
       P = Active pot
       J = Ghost Jackpot
       C = Cost to call (0 if checking)
       E_both = P(Hero > Opponent AND Hero > Ghost)

  3. Bet / Raise (size = X, opponent fold prob = f):
     If Opponent Folds (prob f):
       Hero wins active pot P immediately; Ghost is mucked; Jackpot J is untouched.
       Payoff = +P
     If Opponent Calls (prob 1 - f):
       Pot becomes P + 2X. Hero must beat both Opponent and Ghost.
       Payoff = E_both_called * (P + 2X + J) - X
     Total:
       EV(Bet X) = f * P + (1 - f) * [E_both_called * (P + 2X + J) - X]

  4. Break-Even Fold Equity (f*):
     f* = (EV_baseline + X - E_both_called * (P + 2X + J)) / (P + X - E_both_called * (P + 2X + J))
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from .tri_party_equity import TriPartyResult


@dataclass
class ActionRecommendation:
    action: str                  # 'FOLD', 'CHECK', 'CALL', 'BET_SMALL', 'BET_MEDIUM', 'BET_LARGE', 'ALL_IN'
    bet_size: float              # 0.0 for Fold/Check/Call, positive for Bet
    expected_value: float        # Expected profit in BB / chips
    win_probability: float       # P(Hero > Opponent AND Hero > Ghost)
    hurdle_survival_rate: float  # P(Hero > Ghost | Hero > Opponent)
    fold_equity_assumed: float   # Assumed opponent fold probability f
    break_even_fold_equity: float # f* where Bet EV >= Check/Fold EV
    strategic_rationale: str     # Clear quantitative rationale


@dataclass
class SizingEvaluation:
    size_chips: float
    size_pot_pct: float
    assumed_f: float
    ev: float
    break_even_f: float


class DecisionEngine:
    """Quantitative decision engine evaluating Hero's optimal action in Ghost Hold'em."""

    def __init__(self, fold_elasticity: float = 0.8):
        """
        Args:
            fold_elasticity: Parameter governing how opponent fold probability scales
                             with bet size relative to pot (f(X) = 1 - exp(-k * X/P)).
        """
        self.fold_elasticity = fold_elasticity

    def estimate_fold_equity(self, bet_size: float, pot: float) -> float:
        """Estimates opponent fold probability based on bet sizing relative to pot.

        Uses smooth concave response bounded in [0.05, 0.85].
        """
        if bet_size <= 0:
            return 0.0
        rel_size = bet_size / max(pot, 1e-4)
        # alpha = X / (P + X) is standard MDF threshold
        # We blend MDF with empirical elasticity
        mdf_fold = rel_size / (1.0 + rel_size)
        f = 1.0 - (1.0 / (1.0 + self.fold_elasticity * rel_size))
        return min(max(f, 0.05), 0.88)

    def evaluate_decisions(
        self,
        equity_result: TriPartyResult,
        pot: float,
        jackpot: float,
        call_cost: float = 0.0,
        stack: float = 100.0,
        custom_candidate_bets: Optional[List[float]] = None,
    ) -> Tuple[ActionRecommendation, List[SizingEvaluation]]:
        """Evaluate EV across Fold, Check/Call, and multiple Bet sizes.

        Args:
            equity_result: TriPartyResult from Monte Carlo simulation.
            pot: Active pot before current decision (in chips / BB).
            jackpot: Current accumulated Ghost Jackpot (in chips / BB).
            call_cost: Cost facing Hero to call (0.0 if Hero can check or opens).
            stack: Remaining effective stack behind.
            custom_candidate_bets: Optional list of explicit bet sizes to evaluate.

        Returns:
            Tuple of (Best ActionRecommendation, List of all SizingEvaluations).
        """
        e_both = equity_result.p_hero_wins_both
        e_hu = equity_result.p_hero_beats_opp
        hurdle_survival = equity_result.hurdle_survival_rate

        # 1. Baseline EV of Non-Betting Action (Fold or Check/Call)
        if call_cost > 0:
            ev_fold = 0.0
            # Calling: Pot at showdown will be pot + call_cost (from Hero) + Ghost Jackpot J
            # Net profit if Hero wins = pot + J. If Hero loses = -call_cost
            ev_call = e_both * (pot + jackpot) - (1.0 - e_both) * call_cost
            baseline_ev = max(ev_fold, ev_call)
            baseline_action = "CALL" if ev_call >= ev_fold else "FOLD"
            baseline_cost = call_cost if baseline_action == "CALL" else 0.0
        else:
            ev_fold = 0.0
            # Checking: Free showdown, cost = 0.
            # Hero claims pot + jackpot with prob e_both
            ev_call = e_both * (pot + jackpot)
            baseline_ev = ev_call
            baseline_action = "CHECK"
            baseline_cost = 0.0

        # 2. Candidate Bet Sizing
        if custom_candidate_bets is None:
            # Standard poker fractional sizes relative to pot: 33%, 50%, 75%, 100%, 150%, All-In
            pct_multipliers = [0.33, 0.50, 0.75, 1.00, 1.50]
            candidate_bets = [round(pot * m, 1) for m in pct_multipliers if pot * m < stack]
            if stack not in candidate_bets and stack > 0:
                candidate_bets.append(stack)
        else:
            candidate_bets = [b for b in custom_candidate_bets if b <= stack]

        sizing_evals: List[SizingEvaluation] = []
        best_bet_ev = -float("inf")
        best_bet_size = 0.0
        best_bet_eval: Optional[SizingEvaluation] = None

        # When Hero bets and is called, opponent's calling range is tighter,
        # so Hero's showdown equity against calling range is typically discounted:
        # e_both_called = e_both * conditioning_factor
        conditioning_factor = 0.85 if e_both < 0.8 else 0.95
        e_both_called = min(e_both * conditioning_factor, 1.0)

        for X in candidate_bets:
            if X <= 0:
                continue
            f = self.estimate_fold_equity(X, pot)

            # EV(Bet X) = f * P + (1 - f) * [e_both_called * (P + 2X + J) - X]
            payoff_if_called = e_both_called * (pot + 2.0 * X + jackpot) - X
            ev_bet = f * pot + (1.0 - f) * payoff_if_called

            # Break-even fold equity f* against baseline action:
            # f* * P + (1 - f*) * payoff_if_called = baseline_ev
            # f* * (P - payoff_if_called) = baseline_ev - payoff_if_called
            denom = pot - payoff_if_called
            if abs(denom) > 1e-5:
                f_star = (baseline_ev - payoff_if_called) / denom
                f_star = min(max(f_star, 0.0), 1.0)
            else:
                f_star = 0.0

            s_eval = SizingEvaluation(
                size_chips=X,
                size_pot_pct=(X / pot) * 100.0 if pot > 0 else 0.0,
                assumed_f=f,
                ev=ev_bet,
                break_even_f=f_star,
            )
            sizing_evals.append(s_eval)

            if ev_bet > best_bet_ev:
                best_bet_ev = ev_bet
                best_bet_size = X
                best_bet_eval = s_eval

        # 3. Formulate Action Recommendation
        # Compare best Bet EV against Baseline EV (Check/Call/Fold)
        if best_bet_ev > baseline_ev + 0.05:
            # Bet is superior
            # Categorize bet size
            rel_size = best_bet_size / max(pot, 1e-4)
            if best_bet_size >= stack - 1e-3:
                act_name = "ALL_IN"
            elif rel_size <= 0.40:
                act_name = "BET_SMALL"
            elif rel_size <= 0.80:
                act_name = "BET_MEDIUM"
            else:
                act_name = "BET_LARGE"

            # Determine strategic rationale
            if e_both > 0.65:
                if jackpot > 2.0 * pot:
                    rationale = (
                        f"Monster Hand (Equity {e_both:.1%}). With massive Jackpot J={jackpot:.1f} BB, "
                        f"downsizing bet to {best_bet_size:.1f} BB ({best_bet_eval.size_pot_pct:.0f}% pot) induces calls "
                        f"to unlock the Ghost Jackpot at showdown while avoiding fold forfeiture."
                    )
                else:
                    rationale = (
                        f"Strong Value Hand (Equity {e_both:.1%}). Bet {best_bet_size:.1f} BB "
                        f"extracts maximum expected value from opponent calling range and Ghost pot."
                    )
            elif e_both < 0.25:
                rationale = (
                    f"Exploitative Bluff (Equity {e_both:.1%}). High hurdle barrier against Ghost makes showdown unprofitable. "
                    f"Bet {best_bet_size:.1f} BB captures active pot P={pot:.1f} BB risk-free with assumed {best_bet_eval.assumed_f:.1%} fold equity "
                    f"(break-even threshold f* = {best_bet_eval.break_even_f:.1%}), bypassing the Ghost entirely."
                )
            else:
                rationale = (
                    f"Semi-Bluff / Value-Merge (Equity {e_both:.1%}). Sizing {best_bet_size:.1f} BB offers optimal trade-off "
                    f"between fold equity on current street and jackpot equity if called."
                )

            recommendation = ActionRecommendation(
                action=act_name,
                bet_size=best_bet_size,
                expected_value=best_bet_ev,
                win_probability=e_both,
                hurdle_survival_rate=hurdle_survival,
                fold_equity_assumed=best_bet_eval.assumed_f,
                break_even_fold_equity=best_bet_eval.break_even_f,
                strategic_rationale=rationale,
            )
        else:
            # Baseline action (Check, Call, or Fold) is superior
            if baseline_action == "FOLD":
                rationale = (
                    f"Negative EV on Call: Tri-party equity ({e_both:.1%}) fails pot odds hurdle "
                    f"(Call cost={call_cost:.1f} BB vs Pot={pot:.1f} BB + Jackpot={jackpot:.1f} BB). "
                    f"Ghost hurdle cuts heads-up equity ({e_hu:.1%}) down to {e_both:.1%}. Safe fold."
                )
                rec_action = "FOLD"
                rec_size = 0.0
                rec_ev = 0.0
            elif baseline_action == "CHECK":
                rationale = (
                    f"Optimal Check: Checking yields EV={ev_call:+.2f} BB. Sizing up bets risk pricing out opponent "
                    f"or suffering negative EV when called. Free realization to showdown."
                )
                rec_action = "CHECK"
                rec_size = 0.0
                rec_ev = ev_call
            else:  # CALL
                rationale = (
                    f"Profitable Call: Tri-party showdown equity {e_both:.1%} provides positive expectation (+{ev_call:.2f} BB) "
                    f"against pot P={pot:.1f} BB + Ghost Jackpot J={jackpot:.1f} BB."
                )
                rec_action = "CALL"
                rec_size = call_cost
                rec_ev = ev_call

            recommendation = ActionRecommendation(
                action=rec_action,
                bet_size=rec_size,
                expected_value=rec_ev,
                win_probability=e_both,
                hurdle_survival_rate=hurdle_survival,
                fold_equity_assumed=0.0,
                break_even_fold_equity=0.0,
                strategic_rationale=rationale,
            )

        return recommendation, sizing_evals
