# Ghost Hold'em: Analytical Decision & EV Solver

An analytical equity engine and game-theoretic decision solver for **Ghost Hold'em**, a novel 3-player asymmetric poker variant featuring an unrevealed, passive "Ghost" hand and an accumulating rollover jackpot.

---

## 1. Game Mechanics: Ghost Hold'em

In standard Texas Hold'em, equity is strictly evaluated heads-up or multiway among active betting players. Ghost Hold'em introduces a **passive third party ("The Ghost")**, creating a natural financial **hurdle rate / barrier option** mechanism:

1. **The Entities**: Two active players (Hero & Villain) + one passive Ghost player dealt two private cards blind each round.
2. **Passive Nature**: The Ghost never checks, bets, raises, or contributes active chips.
3. **Pre-Showdown Fold (Pot Theft)**:
   - If Hero bets and Villain folds prior to showdown, Hero immediately wins the **Active Pot ($P$)**.
   - The Ghost hand is **mucked unrevealed**.
   - The **Ghost Jackpot ($J$) remains locked** and rolls over into future hands.
4. **Showdown Resolution**:
   - If the hand reaches showdown, the active winner must defeat **both** the human opponent AND the Ghost ($S_{\text{Hero}} < S_{\text{Opp}} \land S_{\text{Hero}} < S_{\text{Ghost}}$) to claim the **Active Pot ($P$) + Ghost Jackpot ($J$)**.
5. **Ghost Rollover**:
   - If the Ghost holds the winning hand at showdown ($S_{\text{Ghost}} < S_{\text{Hero}} \land S_{\text{Ghost}} < S_{\text{Opp}}$), neither active player wins.
   - The active pot $P$ is surrendered into the Ghost Jackpot:
     $$J_{\text{new}} = J + P$$

---

## 2. Mathematical & Strategic Formulation

### A. Tri-Party Joint Probabilities
Let $S_i$ be the Cactus Kev hand score ($1 \le S \le 7462$, lower is strictly stronger):
- **Hero Showdown Win Equity**:
  $$E_{\text{Both}} = \mathbb{P}(S_{\text{Hero}} < S_{\text{Opp}} \land S_{\text{Hero}} < S_{\text{Ghost}})$$
- **Heads-Up Opponent Equity**:
  $$E_{\text{HU}} = \mathbb{P}(S_{\text{Hero}} < S_{\text{Opp}})$$
- **Ghost Hurdle Survival Rate (Option Barrier Survival)**:
  $$\rho_{\text{Hurdle}} = \mathbb{P}(S_{\text{Hero}} < S_{\text{Ghost}} \mid S_{\text{Hero}} < S_{\text{Opp}}) = \frac{E_{\text{Both}}}{E_{\text{HU}}}$$
- **Pot Rollover Probability**:
  $$\mathbb{P}_{\text{Rollover}} = \mathbb{P}(S_{\text{Ghost}} < S_{\text{Hero}} \land S_{\text{Ghost}} < S_{\text{Opp}})$$

---

### B. Action Payoffs & Expected Value

#### 1. Fold
$$\text{EV}(\text{Fold}) = 0$$

#### 2. Call / Check (Facing Call Cost $C$)
$$\text{EV}(\text{Call}) = E_{\text{Both}} \cdot (P + J) - (1 - E_{\text{Both}}) \cdot C$$

#### 3. Bet / Raise ($X$, with Opponent Fold Equity $f$)
When Hero bets $X$, the opponent folds with probability $f$ and calls with probability $1 - f$:
$$\text{EV}(\text{Bet } X) = f \cdot P + (1 - f) \cdot \left[ E_{\text{Both} \mid \text{called}} \cdot (P + 2X + J) - X \right]$$

#### 4. Break-Even Fold Equity ($f^*$)
To make a bet superior to checking/folding with baseline expectation $\text{EV}_{\text{base}}$:
$$f^* = \frac{\text{EV}_{\text{base}} - \text{Payoff}_{\text{called}}}{P - \text{Payoff}_{\text{called}}}$$
For a pure bluff ($E_{\text{Both}} \approx 0$):
$$f^* = \frac{X}{P + X}$$

---

### C. Strategic Paradoxes Derived

1. **The Bluff Incentive (The Ghost Bypass)**:
   - At showdown, marginal hands (e.g., One Pair, Ace-High) face an ~80% barrier loss rate against the Ghost.
   - However, a pre-showdown bluff folds the opponent, **guaranteeing 100% of the active pot $P$** and bypassing the Ghost hurdle entirely.
2. **The Monster Value Paradox (Jackpot Downsizing)**:
   - When holding nutted hands ($E_{\text{Both}} \approx 1$), making the opponent fold forfeits the accumulated Jackpot $J$ ($f \cdot P$ vs $(1-f) \cdot (P + 2X + J)$).
   - If $J \gg P$, optimal play **downsizes bet sizing** to guarantee a call, maximizing the probability of reaching showdown to unlock the jackpot.

---

## 3. Visual Benchmarks

### EV vs. Ghost Jackpot Size ($J$)
![EV vs Jackpot](benchmarks/ev_vs_jackpot.png)

### The Ghost Barrier Phase Transition
![Ghost Barrier Phase Transition](benchmarks/ghost_hurdle_phase_transition.png)

### Bluffing Fold-Equity Frontier
![Bluff Fold Equity](benchmarks/bluff_fold_equity.png)

---

## 4. Setup & CLI Usage

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy matplotlib pytest
```

### Quick Analysis via Flags
```bash
# Analyze Nut Flush Draw with 50 BB Jackpot
python -m cli.ghost_analyzer --hand "Ah Kh" --board "Qh Jh 2c" --pot 15 --jackpot 50

# Analyze River Bluff Facing Bet
python -m cli.ghost_analyzer --hand "7c 8c" --board "Ad Ks 2h Qs 3d" --pot 20 --jackpot 30 --call 5
```

### Interactive CLI Mode
```bash
python -m cli.ghost_analyzer
```

---

## 5. Running Tests
```bash
pytest -v
```
All 10 unit tests verify Cactus Kev hand ordering, tri-party probability conservation, option barrier bounds, and game-theoretic break-even thresholds.
