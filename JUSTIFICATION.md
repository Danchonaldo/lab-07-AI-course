# JUSTIFICATION — which route, and why

All numbers below were printed by `lab07_three_routes.ipynb` in this repository and are in `results.json`.
Unless stated otherwise: γ = 0.95, scoring rule = exact expected discounted return from start stock 5 in
an endless shop (`score_policy`), ten seeds `0..9`, Q-learning with the default step rule
α = 0.5 / (1 + n/50) and ε = 0.2 (I did not change them), sweep with 30 episodes of 100 days per level.
"Lecture shop" means fee K = 0; "fee shop" means K = 200 tenge per delivery.

## 1. What was held identical

**What I wrote and what was supplied.** I wrote three functions: `bellman_backup` (value iteration's
one-step lookahead, `q = R + γ·(P @ v)ᵀ`, with illegal orders set to −∞), `epsilon_greedy` (with probability
ε a uniform draw among legal orders, otherwise the arg-max over legal orders) and `q_update`
(`Q(s,a) += α·(r + γ·max_legal Q(s',·) − Q(s,a))`, always bootstrapping, because the 100-day cut is
truncation, not termination). I also chose `FIXED_COST = 200`. The shop, the drivers, the scoring rule,
the sweep and the comparison table were supplied and not edited.

**Checks.** `check_bellman_backup: all three tests passed` and `check_q_learning: all tests passed` (Parts 2a,
2b, and again in Part 5). The backup check tests v = 0 (q must equal R), constant v (rows of P sum to one,
so q = R + γc) and a lumpy v against an expectation computed directly from `day_outcome` — i.e. that I sum
over the *next* state. The Q-learning check tests greedy choice with ε = 0, that ε = 1 draws only legal and
varied orders, that ε = 0.2 gives the greedy order 80–93 % of the time, and one hand-computed update
(10 → 18.7) that touches only one entry. They do **not** test the truncation case, tie-breaking, or
that Q-learning actually converges; the convergence evidence is the regret tables below.

**What was the same for all three routes** (visible in Parts 3 and 4b, where one call to
`compare_strategies` runs all three): the shop object, γ, the scoring rule, the start stock and the same ten
seeds for the two random routes. **What was not the same**: the information and the budget. Value iteration
used the table and 0 days; the sweep used 33,000 simulated days per run; Q-learning used 100,000 days per run.
Part 4c removes that difference between the two sample-based routes by giving them equal day budgets (the
sweep still needs at least 2,200 days, so at the 1,000-day budget it used 2,200).

## 2. Why each route behaves as it does

**Value iteration — the Bellman optimality equation as a contraction.** The backup
`V ← max_a [R + γ P V]` is a γ-contraction in the max-norm: every sweep shrinks the distance to the
fixed point V* by a factor of at least 0.95, whatever V one starts from, and the greedy policy of V* is
optimal. *Expectation:* it must converge, in a number of sweeps that grows like log(tolerance)/log(γ), and
nothing can score above it. *Run:* 386 sweeps on the lecture shop (377 on the fee shop: 24,882 backups ÷ 66
legal pairs), 25,476 backups, 0 days, `0.00` s per run, and its score is the top of every table (8,460.2 and
6,065.5 tenge). *Where it stops applying:* it needs a correct P and R — if the real demand differs from the
table, it is exactly optimal for the wrong shop. It also needs a table small enough to sweep: each sweep costs
about |S|²·|A| operations, so with many products or a delivery lag (the state would have to include units on
the road) the table explodes. And with γ close to 1 the number of sweeps grows sharply.

**Order-up-to sweep — search over a restricted policy class by simulation.** It can only return the best
member of an 11-policy family, judged by noisy Monte-Carlo means. Its error has two parts: a *structural*
part (the best policy may not be in the family) and a *sampling* part (with few episodes it can pick the
wrong level). *Expectation:* on the lecture shop, where ordering is free, the optimum is a base-stock rule, so
the family contains it and the sweep should be optimal; with a fixed delivery fee, the optimal rule is an
(s, S) rule — let the stock fall, then order a big batch so the fee is paid less often — which is *not* in the
family, so the sweep must keep a regret that no number of days removes. *Run:* lecture shop: value
iteration's policy is "order up to 4 when stock <= 3", which is exactly order-up-to-4, and all ten sweeps
picked level 4 (regret 0.0, sd 0.0). Fee shop: value iteration switches to "order up to 6 when stock <= 2",
the sweep still picks level 4 and its regret is 983.3 on every seed; in Part 4c it stays at 983.3 from
29,700 to 99,000 days. With only 2,200 or 9,900 days its mean regret is 1,004.2 (max 1,192.5): the sampling
part shows up on top of the structural floor. Part 4a shows the floor growing with the fee: 54.3, 352.1,
983.3, 1,896.2, 2,864.5 tenge for K = 50 … 400. *Where it stops applying:* whenever the best policy is outside
the family (fees, perishable goods, capacity-dependent costs); and it needs a simulator, which a real manager
without a model does not have.

**Q-learning — stochastic approximation of the Bellman optimality equation from samples.** Each update
moves Q(s,a) towards a *sampled* target `r + γ max Q(s',·)`, whose expectation is the Bellman backup. With
every pair visited infinitely often (ε-greedy ensures that) and step sizes that decay but sum to infinity,
Q converges to Q* — but only in the limit, and its finite-sample answer has variance. It searches *all*
policies, so it has no structural floor. *Expectation:* no model needed, regret falling with the days but
with a spread across seeds; on the fee shop it should beat the sweep because it can represent the (s, S)
rule. *Run:* lecture shop, 100,000 days: mean regret 39.2, sd 41.5, worst seed 8,341.5 vs optimum 8,460.2
(the single run with seed 0 in Part 2b found the optimum exactly, regret 0.0). Fee shop: 86.2 mean, sd 108.2, min 5,691.6, max 6,044.3 — far
below the sweep's 983.3. In Part 4c the mean regret falls from 641.8 (1,000 days) to 351.4, 204.6 and 46.2
(30,000 days), then is 86.2 at 100,000 days: not monotone, because the greedy policy of a finite Q table
flips between near-tied orders in rarely visited stocks, and the spread (sd 108.2) is larger than the
difference. *Where it stops applying:* if the shop changes over time, a decaying step size stops tracking
it; if the state space is large the table cannot be visited enough; and every exploratory order in a real
shop costs real money, so ε-greedy exploration is not free.

## 3. What was measured

**Conditions.** Everything in the opening paragraph; the notebook reproduces every number from top to bottom
(about 85 s on the machine I ran it on; the per-run seconds in the tables are this machine's).

| shop | route | runs | score mean | sd | min | max | mean regret | days per run | backups |
|---|---|---|---|---|---|---|---|---|---|
| K = 0 | value iteration | 1 | 8,460.2 | 0.0 | 8,460.2 | 8,460.2 | 0.0 | 0 | 25,476 |
| K = 0 | order-up-to sweep | 10 | 8,460.2 | 0.0 | 8,460.2 | 8,460.2 | 0.0 | 33,000 | 0 |
| K = 0 | Q-learning | 10 | 8,421.0 | 41.5 | 8,341.5 | 8,460.2 | 39.2 | 100,000 | 100,000 |
| K = 200 | value iteration | 1 | 6,065.5 | 0.0 | 6,065.5 | 6,065.5 | 0.0 | 0 | 24,882 |
| K = 200 | order-up-to sweep | 10 | 5,082.2 | 0.0 | 5,082.2 | 5,082.2 | 983.3 | 33,000 | 0 |
| K = 200 | Q-learning | 10 | 5,979.3 | 108.2 | 5,691.6 | 6,044.3 | 86.2 | 100,000 | 100,000 |

Part 4c, fee shop K = 200, ten seeds, regret in tenge:

| days | Q-learning mean | sd | max | sweep days used | sweep mean | sweep max |
|---|---|---|---|---|---|---|
| 1,000 | 641.8 | 355.3 | 1,424.8 | 2,200 | 1,004.2 | 1,192.5 |
| 3,000 | 351.4 | 221.3 | 747.6 | 2,200 | 1,004.2 | 1,192.5 |
| 10,000 | 204.6 | 203.2 | 687.3 | 9,900 | 1,004.2 | 1,192.5 |
| 30,000 | 46.2 | 40.5 | 135.5 | 29,700 | 983.3 | 983.3 |
| 100,000 | 86.2 | 108.2 | 373.9 | 99,000 | 983.3 | 983.3 |

**Why K = 200.** Part 4a shows the best order-up-to rule's regret at 0.0, 54.3, 352.1, 983.3, 1,896.2 and
2,864.5 tenge for K = 0, 50, 100, 200, 300, 400. At K = 50 the loss (54.3) is about the size of Q-learning's
own seed spread on the lecture shop (sd 41.5), so it would not be a clear loss. At K = 200 the loss (983.3,
about 16 % of the optimum 6,065.5) is many times any seed spread, yet the fee equals one unit's margin
(200 tenge) — a plausible delivery fee, not an extreme one; the shop is still clearly profitable. It is also
the fee the README uses for its step-size measurement, so my Q-learning numbers there can be cross-checked
(they match: 46.2 at 30,000 days, 86.2 at 100,000 days).

**Why regret and why the same seeds.** Regret = optimum − score puts every route on one scale with a known
zero, and it stays meaningful when scores fall below zero (with a fee they can), where a percentage would not.
It also answers the manager's question directly: "how many tenge does this route leave on the table?". The
same seeds mean the routes face the same demand streams, so a difference between routes is not just a
difference in luck; and ten seeds give a spread (sd, min, max), so I can tell when a difference is smaller than
the noise.

## 4. The choice, and what would reverse it

**Recommendation: value iteration, for a shop manager who knows (or can estimate) the daily demand
distribution and the costs** — which is the typical small shop: prices and costs are on the invoices, and the
demand distribution (here only 7 values, 0–6 units a day) can be estimated from the sales records of the past
months. For that manager one day of experience costs a real day of trading, and value iteration needs *none*:
it used 0 days and `0.00` s per run, and its policy is optimal under the scoring rule on both shops.

*Against the sweep:* on the lecture shop the two tie (regret 0.0 vs 0.0) — the sweep is not worse there, just
more expensive (33,000 simulated days to find what value iteration finds by reading the table). With the
K = 200 fee value iteration wins by 983.3 tenge per start (≈16 % of the optimum), and Part 4c shows this
gap does not close with more days: it is structural, the order-up-to family cannot express "wait, then order
a batch". *Against Q-learning:* value iteration wins by 39.2 (K = 0) and 86.2 (K = 200) tenge on average after
100,000 days, and by up to 373.9 on the worst seed. Accuracy is better *and* the cost is lower: Q-learning's
100,000 days are about 274 years of a real shop (README); its best Part 4c budget, 30,000 days, still means
about 82 years (30,000 / 365), and at a realistic 1,000 days (≈ 2.7 years) its mean regret is 641.8 and its
worst seed 1,424.8.

**What would reverse the choice.**
- *No model and no trustworthy way to estimate one* (new product, demand that cannot be read from sales
  because stock-outs hide lost demand, or demand that drifts): value iteration has nothing to read. Then
  Q-learning is the route that still applies, preferably with a constant or slowly decaying step so it can
  track change — but only if one accepts years of learning on the real shop, or builds a simulator first.
- *No delivery fee, and the manager wants a rule they can explain:* the sweep is just as good (regret 0.0 on
  the lecture shop) and produces a one-number rule ("top the shelf up to 4"). If a model is available, value
  iteration gives the same rule anyway.
- *A large problem* (many products, a delivery lag that makes the state "stock + units on the road", many
  price levels): the table becomes too big to sweep, and neither tabular route scales; one would move to
  approximate methods.
- *Day budget:* within the sample-based routes, Q-learning beat the sweep in mean regret at every budget in
  Part 4c, but at 1,000 days its worst seed (1,424.8) was worse than the sweep's worst (1,192.5): a manager who
  fears the worst case on a tiny budget might still prefer the sweep's stable but biased rule.

## 5. What this comparison cannot settle

- **One shop, one demand distribution, one γ.** Everything was measured on a single synthetic shop with
  i.i.d. demand and lead time 0. The ranking of the sample-based routes may change with other demand shapes,
  other fees, a delivery lag or γ closer to 1.
- **The simulator is the model.** The sweep and Q-learning sampled from the same P that value iteration read.
  So "value iteration is optimal" is true by construction here; the comparison does not measure what happens
  when the model is *wrong*, which is the real risk of my recommendation (§4). A next experiment: give value
  iteration a P estimated from N days of simulated sales (with stock-outs censoring demand) and score it on
  the true shop, against Q-learning with the same N days.
- **Ten seeds.** Q-learning's spreads are large: sd 108.2 at 100,000 days and 40.5 at 30,000 days on the
  fee shop. The difference between its 30,000-day and 100,000-day means (46.2 vs 86.2) is smaller than the
  100,000-day sd, so "more days made it worse" is **not** a finding. Q-learning's 39.2 vs value iteration's
  0.0 on the lecture shop is about one sd (41.5), so that gap is real in direction but its size is uncertain.
  By contrast, the sweep's 983.3 vs Q-learning's 86.2 on the fee shop is far beyond any spread.
- **Learner settings not varied.** I used the default α = 0.5, half-life 50, ε = 0.2 and the sweep's default
  30 episodes; I did not tune them. Q-learning's regret might be lower with other settings (the README shows a
  constant step size is much worse), so its numbers are one setting, not its best.
- **One start stock.** The score is the value from stock 5 only; a policy that is poor in rarely reached
  stocks is penalised only as far as the shop actually reaches them from 5.
- **Wall-clock** times are from one machine and one run each; they indicate order of magnitude only.

These limits temper §4 as follows: the recommendation "value iteration when the table is known" is firm
*on this shop*; its practical value depends on how well a real manager can estimate the table, which this lab
did not test. More seeds (e.g. 50), a second demand distribution and the estimated-model experiment above
would make the ranking more reliable.

## 6. AI-use declaration

I used **Claude (Anthropic, model Claude Opus 5.5)** as an AI assistant for this lab, and the use was
substantial, so I state it plainly:

- **Code.** Claude wrote the three student functions in the notebook (`bellman_backup`, `epsilon_greedy`,
  `q_update`) and ran the notebook from top to bottom; the outputs, including every number quoted above and in
  `results.json`, are from that run of this notebook. The supplied harness (`lab07_core.py`) was not changed.
- **Decomposition.** Claude drafted `DECOMPOSITION.md` from the README and the task statement before the
  notebook was run; it was committed first.
- **Choice of K and the write-up.** Claude proposed K = 200 from the Part 4a table and drafted this
  `JUSTIFICATION.md`, taking every number from the notebook's printed output.
- **My own responsibility.** I have read the code and both documents, and I am responsible for them. The
  principles cited here — the Bellman optimality backup as a γ-contraction, Q-learning as a sampled version of
  the same backup with decaying step sizes and ε-greedy exploration, truncation vs termination, and why an
  order-up-to family cannot represent an (s, S) rule when there is a fixed delivery fee — are ones I am expected
  to be able to explain, and I have checked them against the lecture material.

No other AI tools were used.
