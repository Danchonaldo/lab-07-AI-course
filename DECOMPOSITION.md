# DECOMPOSITION — the task in named parts, before any code

**The task:** given the shop, obtain an ordering policy by each of three routes (order-up-to sweep,
value iteration, Q-learning), score all three by one rule, see what changes when one condition of the
shop changes, and recommend one route in writing.

Notation used below: `S = capacity + 1 = 11` stock levels (states `0..10`), `A = 11` order sizes
(actions `0..10`), an order `a` is *legal* at stock `s` iff `s + a <= capacity`. A **policy** is a
table `probs[S, A]` whose rows are distributions over legal orders (here always deterministic: one 1 per row).

## 1. The subproblems

I split the task into seven subproblems. Each one has exactly one job; the table says what it is and
what it is *not* responsible for, which is how the boundaries are drawn.

| #  | Subproblem | What it does | What it does not do |
|----|------------|--------------|---------------------|
| S1 | **Shop model** | Defines the shop: states, legal orders, the day's reward, the demand distribution. Offers two views of the same shop: a *simulator* (one sampled day at a time) and a *table* (`P`, `R`, exact expectations). | Does not choose orders, does not score anything. |
| S2 | **Scoring rule** | Turns *any* legal policy into one number: its exact expected discounted return from start stock 5 in an endless shop, γ = 0.95. Also defines regret = optimum − score. | Does not know which route produced the policy. |
| S3 | **Route A: order-up-to sweep** | Simulates every level `L = 0..10` for a number of 100-day episodes, keeps the level with the highest mean simulated return, outputs the policy "order up to L". | Never reads `P` or `R`; searches only the 11 order-up-to rules. |
| S4 | **Route B: value iteration** | Reads `P`, `R`; repeats the Bellman optimality backup `Q(s,a) = R(s,a) + γ Σ P(s'|s,a) V(s')`, `V(s) = max_legal Q(s,a)`, until `V` moves by less than a tolerance; outputs the greedy policy. | Draws no days from the simulator. |
| S5 | **Route C: Q-learning** | Lives in the simulator for a budget of days; on each day chooses an order ε-greedily, observes `(s, a, r, s')`, updates one `Q(s,a)` toward `r + γ max Q(s',·)`; outputs the greedy policy of its final table. | Never reads `P` or `R`. |
| S6 | **Experiment design and runner** | Runs S3, S4, S5 under identical conditions (same shop, γ, scoring rule, ten seeds), on three experiments: (E1) the lecture shop, (E2) the shop with a delivery fee K chosen from a fee scan, (E3) the shop of E2 with equal day budgets for S3 and S5. Collects the numbers into tables and `results.json`. | Does not decide which route is better. |
| S7 | **Analysis and recommendation** | Reads the tables, explains them from the principles of each route, recommends a route for a stated kind of shop manager, names the conditions that would reverse the choice and what the comparison cannot settle. | Produces no new numbers. |

**Completeness check.** Reading the task sentence clause by clause: *"given the shop"* → S1; *"obtain a
policy by each of three routes"* → S3, S4, S5; *"score all three by one rule"* → S2; *"see what changes
when one condition changes"* → S6 (E2, E3); *"recommend one route in writing"* → S7. Every clause maps
to a subproblem and every subproblem maps back to a clause, so nothing is missing and nothing is there
twice.

**No overlap.** The three routes share nothing except their inputs from S1 and their output type (a
policy) that goes to S2. Scoring is deliberately *not* inside the routes: if each route scored itself
(the sweep by its simulated mean, Q-learning by its own Q values), the three numbers would not be
comparable.

**Could the set be smaller?** S2 could be folded into S6, and S1's two views could be two separate
subproblems. I keep S2 separate because "one scoring rule" is the single thing that makes the comparison
fair, and it must be testable on its own (e.g. order-up-to-4 must give the same number whichever route
proposes it). I keep S1 as one subproblem because the simulator and the table must describe *the same*
shop; splitting them would invite them to drift apart.

## 2. Inputs, outputs and data flow

| # | Inputs (name: type) | Outputs (name: type) | When the input is wrong or the result unusable |
|---|---------------------|----------------------|------------------------------------------------|
| S1 | `params: ShopParams` (capacity, price 500, unit cost 300, holding 40, shortage 100, demand_probs (7 floats summing to 1), start_stock 5, horizon 100, order_fixed_cost K ≥ 0) | simulator `step(s, a, rng) -> (s': int, r: float, truncated: bool)`; table `P: float[A, S, S]`, `R: float[S, A]`; `mask: bool[S, A]` | Rejects probabilities that do not sum to 1, negative costs, start stock outside `0..capacity`; `step` raises on an illegal order. |
| S2 | `params`, `policy: float[S, A]`, `gamma: float < 1` | `score: float` (tenge); `regret = optimum − score: float` | Rejects a policy whose rows are not distributions or that puts weight on an illegal order; rejects γ ≥ 1 (the endless sum would diverge). |
| S3 | simulator, `gamma`, `n_episodes: int`, `seed: int` | `policy` (order up to L*), `L*: int`, days used `= 11 · n_episodes · 100` | With few episodes the picked level is noisy; this is reported, not hidden (it is a result). |
| S4 | `P`, `R`, `mask`, `gamma`, `tol: float` (1e-6 tenge), `max_sweeps: int` | `policy` (greedy in final Q), `Q: float[S, A]`, sweeps, backups = sweeps × legal pairs, days used = 0 | Raises if `Q` has the wrong shape or a non-finite legal entry, or if `V` is still moving after `max_sweeps`. Illegal entries of `Q` are ignored. |
| S5 | simulator, `mask`, `gamma`, `n_steps: int` (days), `seed: int`, `alpha0 = 0.5`, `half_life = 50`, `epsilon = 0.2` | `policy` (greedy in final Q), `Q: float[S, A]`, days used = backups = `n_steps` | Illegal entries of `Q` hold −∞ so they are never chosen or bootstrapped from; a pair never visited keeps Q = 0, so the greedy policy can be poor on rare states — this shows up as regret, not as an error. |
| S6 | the three routes, S2, `seeds = (0..9)`, fee list `(0, 50, 100, 200, 300, 400)`, chosen `K`, budgets `(1 000 … 100 000)` days | per experiment and route: mean, sd, min, max of score; mean regret; days; backups; seconds. `results.json` | Refuses fewer than 2 seeds (no spread to report); refuses K ≤ 0 for E2. |
| S7 | the tables of S6 (only numbers the notebook printed) | `JUSTIFICATION.md` | A difference smaller than the spread across seeds is reported as "not a finding". |

**Data flow** (arrows are "output feeds input"):

```
                 ┌──────────── table P, R, mask ─────────────▶ S4 value iteration ──┐
S1 shop(params) ─┤                                                                   │ policy
                 ├──────────── simulator ──▶ S3 order-up-to sweep ──────────────────┤──▶ S2 scoring ──▶ S6 tables ──▶ S7 write-up
                 └──────────── simulator ──▶ S5 Q-learning ─────────────────────────┘        ▲
                 └──────────── table P, R (for exact scoring only) ──────────────────────────┘
S4's score = optimum  ──────────────────────────────────────────────▶ regret of S3, S5 (in S2/S6)
```

Order of execution: (1) build S1 for the lecture shop; (2) S4 → optimum; (3) S3 and S5 for each of the ten
seeds; (4) S2 scores all policies, regret = optimum − score; (5) S6 repeats 1–4 for the fee scan, picks K,
repeats 1–4 at K, then repeats S3/S5 at K for each day budget; (6) S7.

**Can each be implemented alone?** Yes: each row gives the types, shapes and the formula it computes.
For instance S4 needs only `P[a, s, s']`, `R[s, a]`, `mask` and the backup formula, and S5 needs only the
`step` function, the mask and the update rule; neither needs to know the other exists.

## 3. Constraints, assumptions and the reason for the split

**Constraints, per subproblem.**
- S2, S6: the same γ = 0.95, the same scoring rule, the same start stock (5), the same ten seeds for every
  route that uses randomness. A route's own estimate of its value is never used as its score.
- S3, S5 may use the simulator only; they must not read `P` or `R` (that is what distinguishes them from S4).
- S4 may use `P`, `R` and uses zero days.
- S5: ε-greedy exploration must pick only legal orders; the 100-day calendar cut is *truncation*, so the
  last day's update still bootstraps from `max Q(s', ·)` (the shop has no end state).
- All routes output a deterministic policy over legal orders, so S2 can score any of them.
- Everything must run in Colab with numpy only, in about a minute.

**Assumptions, and where each matters.**
- A1 (S1, all routes): the shop is a finite Markov decision process — tomorrow's stock depends only on
  today's stock and order (lead time 0, lost sales, demand i.i.d. across days). Value iteration's
  optimality and Q-learning's convergence both rest on this.
- A2 (S4): the table `P, R` is *correct*. If the real demand differs from `demand_probs`, value iteration
  is optimal for the wrong shop.
- A3 (S3): the best policy is (close to) an order-up-to rule. With a delivery fee this may fail: ordering
  every day costs K each time, so an (s, S) rule ("order up to S only when stock ≤ s") may be better.
  That is exactly what E2 tests.
- A4 (S5): every legal (state, order) pair is visited often enough, and the step size decays; otherwise
  Q-learning has no guarantee of reaching the optimum within the budget.
- A5 (S6): ten seeds are enough to tell a real difference from noise when the difference is larger than
  the spread.

**Why this split.** It follows the one distinction the task is about: *what each route needs*. Grouping
by "needs a model" vs "needs only samples" lets the same S1 serve both kinds of route, and putting scoring
in its own subproblem (S2) is what makes "one scoring rule" enforceable: every route hands over only a
policy, and S2 cannot be influenced by how it was produced.

**Rejected alternative split: by computation pattern — "planning" vs "learning".** One could group the
work into (i) *model building* (estimate `P`, `R`), (ii) *planning* (value iteration and the sweep, both
"evaluate candidate policies and pick the best") and (iii) *learning* (Q-learning). I rejected it for two
reasons. First, it puts the sweep and value iteration in one box although they need different things
(simulation vs the exact table) — the very difference the comparison is meant to expose would be hidden
inside one subproblem. Second, it has no separate scoring step, so each group would tend to report its own
internal estimate (simulated mean, value function), and the numbers would not be on one scale. A second,
smaller alternative — one subproblem per notebook part (Part 1 … Part 5) — I also rejected: it follows
the order of the file, not the structure of the problem, and Part 3 and Part 4b would duplicate the same job.

**The assumption that would hurt most if wrong: A1/A2 — that the table describes the real shop.** The
whole ranking is measured on a simulator built from the same `P` that value iteration reads, so value
iteration is optimal *by construction*. If the real demand were different, non-stationary, or had a
delivery delay, value iteration's "exact" answer would be exact for the wrong shop, and the model-free
routes (which learn from whatever the shop actually does) could be the better choice.
