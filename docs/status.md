# Project OMEGA — Status, Intent vs Reality, Goals, Roadmap

Repo: github.com/Mahesh0002/projectOmega

> **Current validation state (2026-12-07):** this analysis was written against
> `1ea0850`. Repository HEAD is now `56847fc` ("Update benchmarks and source
> files"), a refactor of `benchmark_runner.py` and every file in `benchmarks/`
> that has not been executed or unit-tested yet. Nothing below has been
> re-checked against that commit.

Snapshot for the analysis below: HEAD `1ea0850` (2026-11-05). Every "current"
statement was checked against the code in that snapshot, not against README or
presentation claims. Items that could not be verified are marked **(unverified)**.

---

## 0. TL;DR (blunt)

- OMEGA is a **narrow neuro-symbolic search engine for symbolic regression**
  (find closed-form equations from data). It is not an LLM and should never be
  compared to one on anything except that one task.
- The **core loop works**: Transformer policy + MCTS proposes equation skeletons,
  L-BFGS fits constants, residual peeling builds multi-term laws.
- The **design intent is only partly built.** The ideas that make OMEGA more than
  "NGGP-lite" (structural crossover, protecting low-scoring novel branches,
  informant feedback, staged coarse→precise search) are **not implemented** or are
  dead code.
- The **evidence is thin.** One benchmark is documented as running end-to-end
  (Duffing), one recorded Lorenz result exists, nothing is measured across seeds,
  and no baseline comparison exists. Right now the novelty claim is a hypothesis,
  not a result.
- Fastest path to something defensible: **measure what exists (seeds + ablations +
  one external baseline), then build the missing intent features one at a time
  behind flags and A/B them.**

---

## 1. What OMEGA is

**Task:** given noisy numeric data from a physical system, recover the governing
closed-form equation (e.g. a Duffing oscillator, Lorenz dx/dt) instead of a
black-box fit.

**Research lineage (honest framing):** AlphaZero-style policy/value network +
MCTS, with genetic-programming-style ideas layered on top. Closest published
relative: neural-guided genetic programming (Mundhenk et al., NeurIPS 2021),
plus quality-diversity ideas (MAP-Elites, novelty search). No single component
is new. The defensible novelty claim is the **specific combination** — and only
if it is actually built as one system and measured.

---

## 2. Working principle (as implemented in `src/omega.py`)

```
data ──► Explorer (2-layer Transformer actor-critic, RPN tokens)
            │  proposes skeleton token-by-token, guided by MCTS (UCB1),
            │  up to 128 batched rollouts per step
            ▼
         IronDome (stack-machine evaluator, guarded div / clamps)
            ▼
         Alchemist (L-BFGS, strong-Wolfe line search; warm-started
            from parent constants) ──► R²
            ▼
         Causal-sensitivity check (finite-difference Jacobian)
            reward = R² × causality ; Pareto insert only if causality ≥ 0.5
            ▼
         Pareto front (R² vs parsimony)  +  global_elites (top 50)
            ▼
         Shadow: Gaussian noise into Explorer weights on stagnation
         Protocol Zero: fit dominant term → subtract → search residual (≤4 layers)
         Global refinement: joint L-BFGS over all peeled layers' constants
```

Supporting mechanics that exist in the core:
- **Orthogonality filter:** reject a candidate whose prediction vector has
  cosine similarity > 0.95 with an existing elite (fixed threshold).
- **StructureRegistry** (new in latest commit): `hash(tuple(seq))`-keyed oracle
  cache (cap 50,000) and graveyard set.
- **Graft:** blend 15% of a sibling node's constants into a node (`graft_alpha`).
- **Policy update:** single-sample advantage-weighted actor-critic. The method is
  named `_ppo_update`, but it is **not PPO** (no clipping, no importance ratio) —
  the README already says so.
- Default dtype is **float64**.

---

## 3. Intended behaviour (design intent)

From the original explanation and the "Constitution" drafts, stripped of branding:

| # | Intent | Plain description |
|---|---|---|
| I1 | Greedy pruning | Kill bad candidates early to save compute |
| I2 | Memoization | Never evaluate the same structure twice |
| I3 | Orthogonal paths | Search different directions; skip near-duplicate ones (cosine ~0.90–0.95) |
| I4 | Protect "Path A" | A low-scoring but structurally novel branch must not be starved just because Path B leads at generation 10 |
| I5 | Hybridisation | Teacher extracts structure from the weak branch and crosses it with the strong one |
| I6 | Tournament replacement | Hybrids compete with and replace existing population members |
| I7 | Informant feedback | Successful hybrids/donors feed back so the Teacher gets better over generations |
| I8 | Two-stage search | Coarse direction first, precision refinement second |
| I9 | Teacher/Main split | Explorer owns structure, Alchemist owns constants (merge at the end) |
| I10 | Reject recycling | Failed ideas are kept and mined for parts, not discarded |
| I11 | Curriculum | Earn the hard data: solve the easy window before the hard one |
| I12 | Persistence | Memory survives across runs (Grimoire) |

---

## 4. Actual behaviour — intent vs code

| Intent | Status in code | Evidence / note |
|---|---|---|
| I1 Greedy pruning | **Partial** | RPN grammar validity + Pareto/orthogonality rejection. No explicit early-kill-on-5%-of-data rule. |
| I2 Memoization | **Partial** | `StructureRegistry` oracle cache in core (new). Cap 50k with **no eviction** — it silently stops caching when full. Four older ad-hoc caches still live in benchmarks. |
| I3 Orthogonality | **Yes, simplified** | Cosine filter @ fixed 0.95. It is a hard reject, not "explore 1 representative per cluster." |
| I4 Protect Path A | **No** | Only UCB's exploration bonus helps. No novelty/QD mechanism. |
| I5 Hybridisation | **Weak** | Only constant-blending between siblings (85/15). **No structural crossover.** |
| I6 Tournament | **No** | `global_elites` is sort-and-truncate to top 50. |
| I7 Informant feedback | **Dead code** | `is_informant` is set once (line ~741), read nowhere. |
| I8 Two-stage | **No** | Single fixed orthogonality threshold for the whole run. |
| I9 Teacher/Main split | **Yes** | Explorer proposes skeletons; Alchemist fits constants. |
| I10 Reject recycling | **Core: no. Benchmarks: yes** | Core graveyard is write-only. `failed_heap` (impossible.py) and `trash_heap` (singularity.py, score-sorted, cap 500) are genuinely read+write. |
| I11 Curriculum | **Benchmark only** | `nightmare.py` only. |
| I12 Persistence | **Benchmark only** | `chaos.py` `Civilization` JSON save/load. Not in core. |
| Residual peeling | **Yes** | `run_protocol_zero` + `global_refinement`. This is the strongest, most faithful piece. |
| Shadow / stagnation noise | **Yes** | Weight-space Gaussian noise. |
| Sensitivity ("causal") filter | **Yes, but not causal inference** | Finite-difference Jacobian; README already discloses this. |

### 4.1 Documented but absent from the code
Zero hits anywhere in the repo for these (checked repo-wide):

- **Censor** (SI-dimension tracking over Mass/Length/Time/Angle) — absent.
- **Scout** (Pearson-correlation structural screening) — absent.
- **Zobrist hashing** — absent (plain `hash(tuple)` is used).
- **Law of the Wolf** (≥2 variables), **Lego** sub-graph tokens, **LRU/Dynamic Heap** — absent.

The README has been rewritten and no longer claims these. **Your presentation
summary and "Constitution" docs still do.** Either build them or delete the claims;
do not present them as working.

### 4.2 Fragmentation
- 7 benchmark scripts, **none import from `src/omega.py`**.
- 6 of 7 benchmarks use an **LSTM** explorer; only `double_pendulum.py` and the
  core use a Transformer.
- Every file defines its own `Op` enum with different integer mappings, so shared
  infrastructure must be operator-agnostic (operate on `List[int]`).
- Three hashing styles historically (SHA-256, MD5, tuple); four cache dicts.

---

## 5. Progress to date

**Real:**
- Core engine runs end-to-end on the Duffing oscillator benchmark (README-stated).
- One recorded Lorenz result in `omega_lorenz_registry.json`:
  `-9.9978·x + 9.9978·y − 0.00199956`, score 0.99990. The true law is
  `10·(y − x)`, so the coefficients are within ~0.02% — but the −0.002 intercept is
  spurious and run conditions (seed, generations, noise) were not logged.
- Phase 0 harness exists (`benchmark_runner.py`); **no results committed**.
- `StructureRegistry` (cache + graveyard) added to the core.
- README rewritten honestly, with a "lighter than the name suggests" section.

**Not done / not shown:**
- No multi-seed statistics for anything.
- Singularity and N-body benchmarks defined but not systematically evaluated.
- No ablations, no external baseline, no efficiency measurement.
- Colab development not fully synced to the repo.

**Repo hygiene issues:** `__pycache__/*.pyc`, a LaTeX resume (`main.tex`) and a
run-output JSON are committed into a research repo. Add a `.gitignore`, move
the resume out.

---

## 6. Goals

Each goal has a measurable exit criterion. Set thresholds **before** running.

**G1 — Validate the core.**
Duffing, Lorenz (dx/dt), and one singularity/N-body case, ≥10 seeds each.
Report exact-structure recovery rate, median generations to R² > 0.99, wall-clock.
*Exit:* a table of numbers, committed.

**G2 — Prove each existing mechanism earns its place (ablations).**
Orthogonality, oracle cache, shadow, graft, residual peeling: on/off, same seeds.
*Exit:* delta table per mechanism. Delete or demote whatever shows no effect.

**G3 — Consolidate into one engine.**
Shared Op-agnostic infrastructure in `src/omega.py` (registry with real eviction,
cache, curriculum, island sharing, read-write graveyard); benchmarks import it.
*Exit:* one hashing path, one cache, one sharing mechanism; benchmarks import
from core; G1 numbers reproduce after refactor.

**G4 — Build the missing intent features (each behind a config flag).**
Structural subtree crossover → tournament replacement → MAP-Elites archive →
scheduled orthogonality threshold → informant signal into the policy update.
*Exit:* each feature A/B-tested against the G1 baseline; keep only the winners.
Note: the NGGP paper found *loose* neural↔population coupling beat tight
coupling — test both, do not assume tight is better.

**G5 — Establish the comparison that justifies the efficiency claim.**
Run PySR and/or gplearn on the same datasets with the same evaluation budget
(number of candidate expressions) on the same hardware.
*Exit:* recovery rate at fixed budget, evaluations-to-solution, wall-clock.
Only this supports an "efficiency" claim.

**G6 — Make it Colab-proof.**
Drive-mounted checkpointing (lift the Grimoire pattern into core), narrow the
bare `except Exception` blocks, benchmark CPU vs T4 under float64.
*Exit:* a run can be killed and resumed without loss.

**G7 — Write it up.**
A short technical report: method, what's implemented, tables from G1/G2/G5,
honest limitations. This is the artifact that actually demonstrates
"semi-novel," more than any feature.

---

## 7. Roadmap (ordered steps)

1. **Freeze the truth.** Sync Colab work to the repo; add `.gitignore`; remove
   `main.tex`/pyc; correct the presentation docs (Censor/Scout/Zobrist/PPO/
   "zero-allocation") to match the code.
2. **Phase 0 baseline.** Run `benchmark_runner.py` at reduced generations (e.g. 50)
   on Colab; log which mechanisms actually fire. Quick CPU-vs-T4 float64 timing.
3. **Seeds table (G1).** ≥10 seeds on Duffing + Lorenz + one more.
4. **Ablations (G2).** Toggle orthogonality / cache / shadow / graft.
5. **Consolidate (G3).** Registry eviction → cache → curriculum → island model →
   read-write graveyard; refactor benchmarks to import core; re-verify step 3.
6. **Build intent features one at a time (G4),** each flagged and A/B-tested, in
   this order: crossover → tournament → QD archive → scheduled threshold →
   informant signal.
7. **External baseline (G5).**
8. **Colab hardening (G6)** — can run in parallel with 5–6 if sessions keep dying.
9. **Write-up (G7).**
10. **Optional / evidence-gated:** Zobrist (only if profiling shows hashing is a
    bottleneck), Law of the Wolf (only if single-variable junk shows up in
    results), Lego super-tokens (large architecture change, last), real Censor
    (dimensional analysis) if you want to keep that claim.

---

## 8. Colab constraints that shape the plan
- `float64` is slow on a free T4 (very low fp64 throughput) — measure CPU vs GPU
  before assuming GPU helps.
- Sessions disconnect (idle ~90 min, ~12 h cap) and storage resets →
  checkpoint to Drive, run reduced-generation profiles first.
- `nightmare.py` (600 gen × 2000 pop) and `singularity.py` (500 × 1000) will
  likely not finish in one free session at full settings.

---

## 9. Claims discipline

| Say | Don't say |
|---|---|
| Neural-guided MCTS + residual peeling for symbolic regression | "Causal inference" (it's a sensitivity filter) |
| Advantage-weighted actor-critic update | "PPO" |
| Stack-machine evaluator with buffer reuse | "Zero-allocation" |
| Hash-based structure dedup | "Zobrist hashing" |
| Orders-of-magnitude less compute than a frontier LLM **on this one narrow task, under stated assumptions** | "More efficient than GPT-6 / Gemini" in general |
| "Semi-novel combination, pending ablations and baseline comparison" | "Novel architecture" |

---

## 10. Open decisions
1. Which 3 benchmarks form the headline comparison (suggested: Duffing, Lorenz,
   double pendulum — covers core, LSTM, Transformer).
2. Island Model default: configurable, default 1 island (backward compatible).
3. Keep the LSTM-vs-Transformer split, or unify architectures (Phase 4, later).
4. Real clipped PPO, or keep the simpler update by decision rather than default.
5. Build the Censor (dimensional analysis) or drop it from all docs.
