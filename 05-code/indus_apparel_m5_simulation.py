# =============================================================================
# Indus Apparel: should we build our own stitching line?
# Capstone 8.3, Milestone 5: Monte Carlo simulation in code
#
# HOW TO READ THIS FILE (for spreadsheet users)
#   - Every line that starts with # is a NOTE for humans. Python ignores it,
#     the way Excel ignores a comment attached to a cell.
#   - "NAME = value" gives a value a name, like a labelled input cell.
#   - A "def ...:" block is a reusable formula; the indented lines under it
#     are its steps. Calling it later is like filling a formula down.
#   - Python works on WHOLE COLUMNS at once. One line such as
#         sales = rng.normal(...)
#     fills a column of 10,000 rows, like a formula filled down 10,000 rows.
#   - print(...) shows a result on screen, like reading a summary cell.
#
# The model is the same as the Claude Sheet (Inputs, Plan model and Trials tabs):
#   EFFECTIVE SALES = SALES - LOSS SALES x BUYER LEAVES
#   NET PROFIT X    = EFFECTIVE SALES - EFFECTIVE SALES x VC RATIO X - FIXED COSTS X
#
# Run:  python indus_apparel_m5_simulation.py
# Needs: numpy, scipy, matplotlib (all standard scientific Python libraries)
# =============================================================================

import json                                  # saves results to a text file the sheet can be filled from
import numpy as np                           # NumPy: column arithmetic (like Excel's grid of cells)
from scipy.optimize import brentq            # a root finder: Python's version of Excel's Goal Seek
from scipy.stats import norm                 # the normal distribution, like Excel's NORM.DIST / NORM.INV
import matplotlib                            # the charting library
matplotlib.use("Agg")                        # draw charts to a file, not to a screen
import matplotlib.pyplot as plt              # the part of the library that draws charts

# -----------------------------------------------------------------------------
# 1. INPUTS  (= the yellow cells on the Inputs tab; nothing is typed below this block)
# -----------------------------------------------------------------------------
SEED = 42                                    # fixed starting point for random numbers, so anyone gets the same results
TRIALS = 10_000                              # number of simulated years (underscores are just thousands separators)

SALES_MEAN = 120.0                           # Sales: normal distribution, mean (PKR m per year)       Inputs!C29
SALES_SD = 18.0                              # Sales: standard deviation (15% of the mean)              Inputs!C30

VCA_MIN, VCA_MAX = 0.70, 0.76                # Option A variable cost ratio: uniform, min and max       Inputs!C31:C32
VCB_MIN, VCB_MAX = 0.48, 0.56                # Option B variable cost ratio: uniform, min and max       Inputs!D31:D32

FA_LOW, FA_MODE, FA_HIGH = 14.0, 15.0, 18.0  # Option A fixed costs: triangular low, most likely, high  Inputs!C33:C35
FB_LOW, FB_MODE, FB_HIGH = 36.0, 38.0, 46.0  # Option B fixed costs: triangular low, most likely, high  Inputs!D33:D35

LOSS_PROB = 0.15                             # chance the largest buyer leaves in a year                Inputs!C9
LOSS_SALES = 20.0                            # sales lost if the buyer leaves (PKR m)                   Inputs!C10

PLAN_VC_A, PLAN_VC_B = 0.72, 0.50            # plan (most likely) variable cost ratios                  Inputs!C7:D7
PLAN_SALES = 120.0                           # plan sales                                               Inputs!C6
CFO_PLAN_A, CFO_PLAN_B = 18.6, 22.0          # CFO single-number plan profits                           Inputs!C12:D12

WEAK_YEAR = 10.0                             # weak-year threshold and goal-seek target (PKR m)         Inputs!C13
LOSS_LINE = 0.0                              # profit below this counts as a loss                       Inputs!C43
P_LOW, P_HIGH = 5, 95                        # percentiles reported (P5 and P95)                        Inputs!C41:C42
TORNADO_LOW, TORNADO_HIGH = 10, 90           # tornado moves each input from its P10 to its P90
CONFIDENCE = 0.90                            # goal seek: 90% chance of reaching the target
SALES_SD_SHARE = SALES_SD / SALES_MEAN       # 0.15: sd stays 15% of the mean when the mean moves (assumption A13)
CONVERGENCE_SIZES = [1_000, 10_000, 100_000] # trial counts for the convergence check
CHECK_ALLOWANCE = 3                          # a simulated figure may sit up to 3 standard errors from theory
# Step 6 (added for the Milestone 6 memo): conditions that could change the recommendation
CAP_FIXED_B = 38.0                           # a contract capping Option B fixed costs at the plan figure (overruns borne by supplier)
CONDITION_SALES = [130.0, 135.0, 140.0]      # higher expected sales levels, e.g. backed by signed orders


# -----------------------------------------------------------------------------
# 2. THE MODEL  (= the formulas in Trials!D, I and J, written once and reused)
# -----------------------------------------------------------------------------
def net_profit(sales, vc_ratio, fixed, buyer_leaves):
    effective = sales - LOSS_SALES * buyer_leaves      # Trials!D: =B2-LossSales*C2
    return effective - effective * vc_ratio - fixed    # Trials!I: =D2-D2*E2-G2 (same written form as the sheet)


# -----------------------------------------------------------------------------
# 3. DRAW THE RANDOM INPUTS  (= the RAND() columns of the Trials tab)
# -----------------------------------------------------------------------------
def draw_inputs(n, seed):
    rng = np.random.default_rng(seed)                         # the random number generator, started from the seed
    return {
        "sales": rng.normal(SALES_MEAN, SALES_SD, n),          # Trials!B: =NORM.INV(RAND(),SalesMean,SalesSD)
        "vc_a": rng.uniform(VCA_MIN, VCA_MAX, n),              # Trials!E: =VCA_Min+(VCA_Max-VCA_Min)*RAND()
        "vc_b": rng.uniform(VCB_MIN, VCB_MAX, n),              # Trials!F: same for Option B
        "fix_a": rng.triangular(FA_LOW, FA_MODE, FA_HIGH, n),  # Trials!G: triangular draw for Option A
        "fix_b": rng.triangular(FB_LOW, FB_MODE, FB_HIGH, n),  # Trials!H: triangular draw for Option B
        "event_u": rng.random(n),                              # one RAND() per year for the buyer-loss event
    }
    # Note: ONE sales column is drawn and used for BOTH options (common random numbers),
    # exactly as each row of the Trials tab feeds the same sales figure to A and B.
    # The event column is always drawn, even when the event is switched off, so the
    # runs with and without the event share every other random number.


def profits(d, event_on):
    leaves = (d["event_u"] < LOSS_PROB) * event_on                  # Trials!C: =(RAND()<LossProb)*SimEvent  (1 = buyer leaves)
    a = net_profit(d["sales"], d["vc_a"], d["fix_a"], leaves)       # column of Option A profits
    b = net_profit(d["sales"], d["vc_b"], d["fix_b"], leaves)       # column of Option B profits (same sales, same event)
    return a, b, leaves


# -----------------------------------------------------------------------------
# 4. SUMMARY MEASURES  (= the Summary tab formulas)
# -----------------------------------------------------------------------------
def summarise(a, b):
    def one(p, plan):
        return {
            "mean": p.mean(),                                    # =AVERAGE(NP_A)
            "sd": p.std(ddof=1),                                 # =STDEV(NP_A)  (ddof=1 is the sample formula, as STDEV)
            "p5": np.percentile(p, P_LOW),                       # =PERCENTILE(NP_A,P_Low)
            "p50": np.percentile(p, 50),                         # =MEDIAN(NP_A)
            "p95": np.percentile(p, P_HIGH),                     # =PERCENTILE(NP_A,P_High)
            "miss_plan": (p < plan).mean(),                      # =COUNTIF(NP_A,"<"&CFOPlan_A)/COUNT(NP_A)
            "loss": (p < LOSS_LINE).mean(),                      # =COUNTIF(NP_A,"<"&LossLine)/COUNT(NP_A)
            "weak": (p < WEAK_YEAR).mean(),                      # =COUNTIF(NP_A,"<"&WeakYear)/COUNT(NP_A)
        }
    return {"A": one(a, CFO_PLAN_A), "B": one(b, CFO_PLAN_B),
            "b_beats_a": (b > a).mean(),                         # =SUMPRODUCT(--(NP_B>NP_A))/COUNT(NP_A)
            "avg_gain_b": (b - a).mean()}                        # =AVERAGE(BminusA)


def show(title, s):
    print(f"\n{title}")
    print(f"{'Measure':<28}{'Option A':>10}{'Option B':>10}")
    for key, label, pct in [("mean", "Mean net profit", False), ("sd", "Standard deviation", False),
                            ("p5", "P5 (bad year)", False), ("p50", "Median", False), ("p95", "P95 (good year)", False),
                            ("miss_plan", "Chance of missing own plan", True), ("loss", "Chance of a loss", True),
                            ("weak", "Chance profit below 10", True)]:
        fa, fb = s["A"][key], s["B"][key]
        print(f"{label:<28}{(f'{fa:.1%}' if pct else f'{fa:.2f}'):>10}{(f'{fb:.1%}' if pct else f'{fb:.2f}'):>10}")
    print(f"{'Chance B beats A':<28}{s['b_beats_a']:>20.1%}")
    print(f"{'Average gain of B over A':<28}{s['avg_gain_b']:>20.2f}")


# =============================================================================
# STEP 0. VALIDATION: test the code on a case with a known answer (paper 9.2)
#   Costs held at plan, event off, only sales uncertain. Option A profit is below 10
#   exactly when sales are below (10 + 15) / 0.28 = 89.29, so the true chance is
#   NORM.DIST of that sales level. The simulation must land within sampling error.
# =============================================================================
d = draw_inputs(TRIALS, SEED)                                         # the 10,000 base draws (seed 42)
test_sales_cut = (WEAK_YEAR + FA_MODE) / (1 - PLAN_VC_A)              # break point for this test: 89.29
exact = norm.cdf(test_sales_cut, SALES_MEAN, SALES_SD)                # =NORM.DIST(89.29,120,18,TRUE)
test_profit = net_profit(d["sales"], PLAN_VC_A, FA_MODE, 0)           # Option A with costs fixed at plan
simulated = (test_profit < WEAK_YEAR).mean()                          # share of trials below 10
std_err = np.sqrt(exact * (1 - exact) / TRIALS)                       # typical sampling error of a share
validation_pass = abs(simulated - exact) <= CHECK_ALLOWANCE * std_err # TRUE if within 3 standard errors
print(f"STEP 0 Validation: exact {exact:.2%}, simulated {simulated:.2%}, pass = {validation_pass}")

# =============================================================================
# STEP 1. BASE RUN: 10,000 trials, seed 42, buyer-loss event OFF
# =============================================================================
a0, b0, _ = profits(d, event_on=0)                                   # profit columns without the event
base = summarise(a0, b0)                                             # the Summary-tab measures
show("STEP 1 Base run (10,000 trials, seed 42, event off)", base)

# =============================================================================
# STEP 2. CONVERGENCE: does the answer settle as the number of trials grows?
#   Each size is a fresh run from the same seed, so the 10,000 row equals Step 1.
# =============================================================================
convergence = []
for n in CONVERGENCE_SIZES:                                          # repeat for 1,000, 10,000 and 100,000 trials
    dn = draw_inputs(n, SEED)                                        # new set of draws of that size
    an, bn, _ = profits(dn, event_on=0)
    sn = summarise(an, bn)
    convergence.append({"trials": n, "mean_a": sn["A"]["mean"], "mean_b": sn["B"]["mean"],
                        "p5_a": sn["A"]["p5"], "p5_b": sn["B"]["p5"],
                        "miss_a": sn["A"]["miss_plan"], "miss_b": sn["B"]["miss_plan"],
                        "b_beats_a": sn["b_beats_a"]})
print("\nSTEP 2 Convergence (event off)")
print(f"{'Trials':>8}{'Mean A':>8}{'Mean B':>8}{'P5 A':>7}{'P5 B':>7}{'Miss A':>8}{'Miss B':>8}{'B>A':>7}")
for c in convergence:
    print(f"{c['trials']:>8,}{c['mean_a']:>8.2f}{c['mean_b']:>8.2f}{c['p5_a']:>7.2f}{c['p5_b']:>7.2f}"
          f"{c['miss_a']:>8.1%}{c['miss_b']:>8.1%}{c['b_beats_a']:>7.1%}")

# =============================================================================
# STEP 3. TORNADO: move ONE input from its P10 to its P90, others at plan
#   (P10 and P90 are read from the 10,000 draws, like =PERCENTILE(SimSales,0.1))
# =============================================================================
def pct(x, q):
    return np.percentile(x, q)                                       # =PERCENTILE(range, q%)

def tornado_rows(vc_key, fix_key, plan_vc, plan_fix):
    s_lo, s_hi = pct(d["sales"], TORNADO_LOW), pct(d["sales"], TORNADO_HIGH)   # sales at its P10 and P90
    v_lo, v_hi = pct(d[vc_key], TORNADO_LOW), pct(d[vc_key], TORNADO_HIGH)     # VC ratio at its P10 and P90
    f_lo, f_hi = pct(d[fix_key], TORNADO_LOW), pct(d[fix_key], TORNADO_HIGH)   # fixed costs at its P10 and P90
    rows = [  # each row: input name, its P10, its P90, profit with it at P10, profit with it at P90 (others at plan)
        ("Sales", s_lo, s_hi,
         net_profit(s_lo, plan_vc, plan_fix, 0), net_profit(s_hi, plan_vc, plan_fix, 0)),
        ("Variable cost ratio", v_lo, v_hi,
         net_profit(PLAN_SALES, v_lo, plan_fix, 0), net_profit(PLAN_SALES, v_hi, plan_fix, 0)),
        ("Fixed costs", f_lo, f_hi,
         net_profit(PLAN_SALES, plan_vc, f_lo, 0), net_profit(PLAN_SALES, plan_vc, f_hi, 0)),
    ]
    out = [{"input": r[0], "input_p10": r[1], "input_p90": r[2], "profit_at_p10": r[3], "profit_at_p90": r[4],
            "swing": abs(r[4] - r[3])} for r in rows]                 # swing = how far profit moves
    return sorted(out, key=lambda r: -r["swing"])                     # largest swing first (top of the tornado)

tornado = {"A": tornado_rows("vc_a", "fix_a", PLAN_VC_A, FA_MODE),   # Option A, others at A's plan values
           "B": tornado_rows("vc_b", "fix_b", PLAN_VC_B, FB_MODE)}   # Option B, others at B's plan values
print("\nSTEP 3 Tornado (P10 to P90, others at plan)")
for opt in "AB":
    for r in tornado[opt]:
        print(f"  Option {opt} {r['input']:<22} swing {r['swing']:6.2f}   profit {r['profit_at_p10']:6.2f} to {r['profit_at_p90']:6.2f}")

# =============================================================================
# STEP 4. ADD THE 15% BUYER-LOSS EVENT (same draws, so the comparison is fair)
# =============================================================================
a1, b1, leaves = profits(d, event_on=1)                              # profit columns with the event switched on
with_event = summarise(a1, b1)
show("STEP 4 With the 15% buyer-loss event", with_event)
event_rate = leaves.mean()                                           # share of years in which the buyer left
print(f"Years in which the buyer left: {event_rate:.1%} (theory {LOSS_PROB:.0%})")

# =============================================================================
# STEP 5. PROBABILISTIC GOAL SEEK: what EXPECTED sales give a 90% chance of profit >= 10?
#   Sales vary 15% around the guess (sd = 15% of mean, assumption A13). The same
#   10,000 "sales surprises" and cost draws are reused for every guess (common
#   random numbers), so only the expected sales level changes, like Goal Seek
#   changing one input cell while everything else stays put.
# =============================================================================
surprise = (d["sales"] - SALES_MEAN) / SALES_SD                      # each year's sales surprise, in standard deviations

def chance_of_target(expected_sales, vc, fix, event_on):
    s = expected_sales * (1 + SALES_SD_SHARE * surprise)             # sales column at this expected level
    leaves = (d["event_u"] < LOSS_PROB) * event_on                   # same event draws as Step 4
    return (net_profit(s, vc, fix, leaves) >= WEAK_YEAR).mean()      # share of years with profit of at least 10

goal_seek = {}
for opt, vc_key, fix_key in [("A", "vc_a", "fix_a"), ("B", "vc_b", "fix_b")]:
    for event_on in (0, 1):
        needed = brentq(lambda m: chance_of_target(m, d[vc_key], d[fix_key], event_on) - CONFIDENCE,
                        50, 400)                                     # try sales between 50 and 400 until the chance hits 90%
        goal_seek[f"{opt}_event_{'on' if event_on else 'off'}"] = needed
print("\nSTEP 5 Expected sales for a 90% chance of profit of at least 10")
for opt in "AB":
    print(f"  Option {opt}: event off {goal_seek[f'{opt}_event_off']:.1f}   event on {goal_seek[f'{opt}_event_on']:.1f}")

# =============================================================================
# STEP 6. CONDITIONS FOR THE BOARD MEMO (Milestone 6)
#   Same 10,000 draws again. Each scenario changes one thing and re-measures:
#   - "buyer contract": the largest buyer is locked in, so the event is removed
#   - "fixed-cost cap": Option B fixed costs cannot exceed 38 (=MIN(draw, 38))
#   - higher expected sales (sd stays 15% of the mean, as in Step 5)
#   Also: the expected sales at which B's AVERAGE gain over A is zero.
# =============================================================================
def scenario(expected_sales, event_on, cap_b=None):
    s = expected_sales * (1 + SALES_SD_SHARE * surprise)             # sales column at this expected level
    leaves = (d["event_u"] < LOSS_PROB) * event_on                   # same event draws as before
    fix_b = d["fix_b"] if cap_b is None else np.minimum(d["fix_b"], cap_b)   # =MIN(fixed cost draw, cap)
    a = net_profit(s, d["vc_a"], d["fix_a"], leaves)
    b = net_profit(s, d["vc_b"], fix_b, leaves)
    return {"mean_a": a.mean(), "mean_b": b.mean(), "avg_gain_b": (b - a).mean(), "b_beats_a": (b > a).mean(),
            "loss_b": (b < LOSS_LINE).mean(), "weak_a": (a < WEAK_YEAR).mean(), "weak_b": (b < WEAK_YEAR).mean()}

conditions = {
    "As modelled (event on)": scenario(PLAN_SALES, 1),
    "Buyer contract (event removed)": scenario(PLAN_SALES, 0),
    "Fixed-cost cap at 38 (event on)": scenario(PLAN_SALES, 1, CAP_FIXED_B),
    "Cap at 38 + buyer contract": scenario(PLAN_SALES, 0, CAP_FIXED_B),
}
for m in CONDITION_SALES:
    conditions[f"Expected sales {m:.0f} (event on)"] = scenario(m, 1)
breakeven_gain = {f"event_{'on' if e else 'off'}": brentq(lambda m: scenario(m, e)["avg_gain_b"], 60, 200)
                  for e in (1, 0)}                                   # Goal Seek: B's average gain = 0
print("\nSTEP 6 Conditions (10,000 trials, seed 42)")
print(f"{'Scenario':<34}{'Gain B':>8}{'B>A':>7}{'Loss B':>8}{'<10 A':>7}{'<10 B':>7}")
for k, v in conditions.items():
    print(f"{k:<34}{v['avg_gain_b']:>8.2f}{v['b_beats_a']:>7.1%}{v['loss_b']:>8.1%}{v['weak_a']:>7.1%}{v['weak_b']:>7.1%}")
print(f"Expected sales where B's average gain is zero: event on {breakeven_gain['event_on']:.1f}, "
      f"event off {breakeven_gain['event_off']:.1f}")

# =============================================================================
# CHECKS: simulated draw averages match theory (= Summary tab check C7)
# =============================================================================
theory = {"sales": SALES_MEAN, "vc_a": (VCA_MIN + VCA_MAX) / 2, "vc_b": (VCB_MIN + VCB_MAX) / 2,
          "fix_a": (FA_LOW + FA_MODE + FA_HIGH) / 3, "fix_b": (FB_LOW + FB_MODE + FB_HIGH) / 3, "event": LOSS_PROB}
draws = {**{k: d[k] for k in ["sales", "vc_a", "vc_b", "fix_a", "fix_b"]}, "event": leaves.astype(float)}
checks = {k: abs(draws[k].mean() - theory[k]) <= CHECK_ALLOWANCE * draws[k].std(ddof=1) / np.sqrt(TRIALS)
          for k in theory}                                           # TRUE if within 3 standard errors
print("\nC7-style checks (draw averages within 3 standard errors of theory):", all(checks.values()))

# =============================================================================
# SAVE: results file (written into the sheet's Results tab) and tornado chart
# =============================================================================
results = {"seed": SEED, "trials": TRIALS, "validation": {"exact": exact, "simulated": simulated, "pass": bool(validation_pass)},
           "base": base, "convergence": convergence, "tornado": tornado, "with_event": with_event,
           "event_rate": event_rate, "goal_seek": goal_seek, "conditions": conditions, "breakeven_gain": breakeven_gain, "checks_pass": bool(all(checks.values()))}
with open("m5_results.json", "w") as f:
    json.dump(results, f, indent=2, default=float)                   # like File > Save As for the results

INK, MUTED, BAR, GRID = "#1f1f1f", "#5f5f5f", "#3b6fb6", "#d9d9d9"
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharex=True)       # two panels side by side, same horizontal scale
for ax, opt, plan in [(axes[0], "A", CFO_PLAN_A), (axes[1], "B", CFO_PLAN_B)]:
    rows = tornado[opt][::-1]                                        # reversed so the largest bar is drawn on top
    for i, r in enumerate(rows):
        lo, hi = sorted([r["profit_at_p10"], r["profit_at_p90"]])
        ax.barh(i, hi - lo, left=lo, height=0.5, color=BAR)          # one bar from low profit to high profit
        ax.text(lo - 0.6, i, f"{lo:.1f}", va="center", ha="right", fontsize=9, color=INK)
        ax.text(hi + 0.6, i, f"{hi:.1f}", va="center", ha="left", fontsize=9, color=INK)
    ax.axvline(plan, color=MUTED, lw=1, ls="--")                     # dashed line at the plan profit
    ax.text(plan + 0.3, -0.62, f"CFO plan {plan:.1f}", ha="left", va="center", fontsize=8.5, color=MUTED)
    ax.set_xlim(5, 38)                                               # same scale on both panels, room for labels
    ax.set_ylim(-0.85, len(rows) - 0.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r['input']}  (swing {r['swing']:.1f})" for r in rows], fontsize=9, color=INK)
    ax.set_title(f"Option {opt}: {'keep outsourcing' if opt == 'A' else 'own stitching line'}", fontsize=10.5, color=INK, loc="left", pad=10)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", colors=MUTED, labelsize=8.5)
    ax.set_xlabel("Net profit, PKR m (one input at its P10 or P90, others at plan)", fontsize=8.5, color=MUTED)
fig.suptitle("Tornado: which uncertain input moves net profit most?  10,000 trials, seed 42, buyer-loss event off",
             fontsize=11, color=INK, x=0.01, ha="left")
fig.tight_layout()
fig.savefig("m5_tornado.png", dpi=200)                               # save the chart as a picture
print("\nSaved m5_results.json and m5_tornado.png")
