# QUADPACK's rescaling of the Gauss-Kronrod error estimate — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

Status (2026-11-28): revised after an adversarial review (section 7), on
branch `floor_convergence` (base `3c3e628`, the floor plan done). Task 0 ends
at a gate: the review re-opened decision A and added decisions E and F
(section 4); no library code changes before the user decides.

**Goal:** For the Gauss-Kronrod methods, replace the error estimate
$|K - G|$ with QUADPACK's rescaled estimate. That estimate is much less often
too small at corners, jumps and other features the rule does not resolve.

**Architecture:**
- The rescaling is a property of the method, held as data on `MethodClass`,
  and is applied in one function where every error estimate is made
  (`_calculate_integral`).
- The merge prediction of the optimal mesh applies the same estimator to the
  interpolated values, so a merge is predicted by the rule that will judge the
  merged subinterval.
- The two rules that assume the estimate shrinks as $h^k$: the four-piece
  split (Decision D, options 0 and 2) and the `power_law` merge cutoff (the
  exponent of the rescaled estimate).
- What to do where rounding of f, not the rule, makes $|K - G|$ (Decision E,
  section 2.1).

**Tech stack:** PyTorch, pytest, Sphinx.

**Spec:** sections 1–4 of this file. Evidence:
`2026-11-27-rounding-floor-convergence-plan.md`, section 1.1, mechanism 2.

---

## 1. What the rescaling is

For a subinterval of width $h$, a Gauss-Kronrod method computes the Kronrod
result $K$ and the embedded Gauss result $G$. PadaQuad's error estimate today
is $e = K - G$. QUADPACK (`dqk21.f`, checked lines 176–180; Netlib) and SciPy's
`quad_vec` (`_quadrature_gk`, v1.18.1 lines 536–543) instead use

$$
\tilde e \;=\; R\,\min\!\Bigl(1,\ \bigl(200\,|K - G| / R\bigr)^{3/2}\Bigr),
\qquad
R \;=\; h \sum_{j} |b_j|\,\bigl|f(t_j) - K/h\bigr| , \tag{1}
$$

where $b_j$ are the Kronrod weights (summing to 1), $t_j$ the nodes, and
$K/h$ the mean of $f$ on the subinterval. QUADPACK calls $R$ `resasc`. It is
the Kronrod rule's estimate of $\int |f - \bar f|$, a measure of how much $f$
varies on the subinterval. Eq. (1) is Eq. (26) of {cite:p}`gonnet2012`; there
the exponent 3/2 "is determined experimentally" (Sec. 2.4), and no reason is
given for the 200.

**What Eq. (1) does** (my derivation from the formula). Write
$\rho = |K - G|/R$, the discrepancy relative to the variation.

- **Inflation.** $\tilde e / |K-G| = 200^{3/2}\rho^{1/2} = 2828\sqrt{\rho}$
  while $200\rho < 1$. So the estimate is raised when $\rho > 200^{-3} =
  1.25\times10^{-7}$ and lowered below that.
  - For example $\rho = 10^{-5}$ gives 8.9×, and $\rho = 10^{-3}$ gives 89×.
  - When $\rho \ge 1/200$ the estimate is $R$ itself.
- **The idea behind it.** When the two rules disagree by an appreciable
  fraction of the function's variation, the subinterval is not resolved and
  the difference is not trusted, as at a corner where $|K-G|$ is small by
  chance. When they agree to far below the variation, $f$ is smooth there and
  $K$ is far more accurate than $G$, so the difference overstates $K$'s error.
- **The popcornn panel.** $\rho \approx 8.6\times10^{-6}$, inflation 8.3×:
  $4.08\times10^{-5} \to 3.37\times10^{-4}$, against a true error of
  $5.78\times10^{-4}$ (*measured*).

**How it scales with $h$** (PadaQuad's own derivation, not from a source).
- On a smooth subinterval with $f' \ne 0$: $|K-G| \propto h^k$, where
  $k$ is `error_exponent`, and $R \propto h^2$. So
  $\tilde e \propto h^{3k/2}/h = h^{3k/2 - 1}$.
- Where $f' = 0$ inside the subinterval, $R \propto h^3$ and the exponent is
  $3k/2 - 3/2$.
- In the saturated branch $\tilde e = R \propto h^2$, or $\propto h$ for an
  unresolved oscillation.

**What the literature says** ({cite:p}`gonnet2012`, Table 3, arXiv v2; read
2026-11-28).
- This is QUADPACK's estimator, tested on 10,000 random integrands per family
  on one interval, $n = 19$ (10-point Gauss, 21-point Kronrod).
- Gonnet's "false positive" means the estimate is below the tolerance while
  the error is above it, so the subinterval is wrongly accepted. A "false
  negative" means the estimate is above the tolerance while the error is
  below it, which costs evaluations.

| $\tau$ | $10^{-1}$ | $10^{-3}$ | $10^{-6}$ | $10^{-9}$ | $10^{-12}$ |
|---|---|---|---|---|---|
| $d_1$ (jump in $f'$): false positives / false negatives (%) | 0.21 / 76.36 | 0.35 / 44.96 | 0.45 / 0.22 | 0.52 / 0 | 0.44 / 0 |
| $d_0$ (jump in $f$) | 0.32 / 79.64 | 0.29 / 2.06 | 0.49 / 0 | 0.45 / 0 | 0.38 / 0 |
| $p_{n+1}$ (polynomial one degree too high) | 0 / 15.96 | 0 / 29.99 | 0 / 52.25 | 0 / 69.39 | 0 / 81.81 |

- The paper ranks it among "the best two error estimators" (Sec. 5.3).
- It attributes the few false positives to "accidentally small differences"
  and to the scaling's "under-predict[ion]" (Sec. 5.2).
- The plain $|K-G|$ without rescaling is not in Gonnet's tests. So the
  literature gives no direct before-and-after comparison; section 2 is ours.

## 2. Measured effect (monkeypatch `rescale` on 2.1.0; gk21, `rtol=0` unless stated)

The monkeypatch rescales `mesh_quadrature_errors` in `_calculate_integral`,
per output component, and leaves the merge prediction unchanged.

| Case | Runs over tolerance: today → rescaled | Worst error / tol | Subintervals evaluated |
|---|---|---|---|
| Corner, \|100π cos(πt+φ)\|, float64, atol 1e-6 (120 runs) | 19 → 3 | 30.4 → 7.2 | +24 % |
| Same, float64, atol 1e-9 | 14 → 5 | 7,234 → 7,234 (popcornn #104 gap, invisible to both) | +17 % |
| Same, float32, atol 1e-3 | 13 → 1 | 3.2 → 3.2 | +38 % |
| popcornn loss, 10 meshes, float32 / float64 | mesh 3: 4.3e-6 → 3.8e-8 relative | | +43 % / +35 % |
| `kink`, float64, atol 1e-8 (5 seeds) | 1 → 0 | | +25 % |
| `kink`, float64, rtol 1e-10 | 3 → 0 | | +20 % |
| `spectrum`, float64, atol 1e-8 | error 1.5e-7 → 3.1e-9 | | +11 % |
| `t`, `t_squared`, `sine_squared`, `exp`, `damped_sine` | unchanged | | 0 % (one case −9 %) |
| `oscillatory`, `chirp`, float64, rtol 1e-10 | unchanged, all below tol | | −22 %, −10 % |
| float32 hard integrands, atol 1e-5 | `spectrum` 5 → 2, `chirp` 4 → 1, `kink` 2 → 0 | | +25 % to +64 % |

### 2.1 What the adversarial review measured (2026-11-28; its monkeypatch, `rtol` tolerances)

| Case | Plain estimate | Rescaled (Eq. (1)) |
|---|---|---|
| sin(2e4 t), gk21, float32, `rtol=1e-5`, seed 0 | 10.5 M points, 23 passes, not converged, error/tol 1.7e3 | 214 M points, 41 passes, not converged, error/tol 2e2 |
| chirp, gk21, float32, `rtol=1e-5` | 0.59 M points | 21.2 M points |
| sin(3e3 t), gk21, float32, `rtol=1e-5` | 42 k points, `converged=True`, error/tol 58 | 819 k points, `converged=True`, error/tol 33 |
| sin(2e4 t), gk21, float64, `rtol=1e-13` | `converged=False`, error/tol 97 | `converged=True`, error/tol 500 (false) |
| 1000 + sin(t), float32, `atol=2e-4`, 3 seeds | converged | not converged in 3 of 3, error/tol 0.21 (false) |

Both failures have one cause. Where rounding of f, not the rule, makes
$|K-G|$, Eq. (1) treats it as a resolved or unresolved estimate by its size
alone (reasoning):
- **In float32 it inflates the noise.** The break-even $\rho = 1.25\times10^{-7}$
  is about float32's machine epsilon (1.19e-7). Noise-level discrepancies are
  therefore inflated, up to $R$, rather than shrunk. Subintervals are split
  until $R$ falls below the tolerance, which costs points and gains no accuracy.
- **In float64 it shrinks the noise.** A noise-level discrepancy
  ($\rho \sim 10^{-13}$) is reduced about 1,000 times, below a tolerance its
  true error exceeds: a false `converged=True`. This undercuts the floor plan.

QUADPACK runs in double precision and keeps the floor on the error after
rescaling; that bounds the second effect at $50\varepsilon\int|f|$, not at a
tolerance above it. A guard that skips rescaling where $|K-G| \le 50\varepsilon|K|$
halved the float32 blow-up (214 M → 123 M points) and did not remove the
float64 false positive (review run), because the noise comes from f, above the
floor. Decision E (section 4) decides what to do about it, from Task 0.

## 3. Design

1. **Which methods.**
   - The constants 200 and 3/2 were tuned for QUADPACK's Gauss-Kronrod rules
     (`dqk15` to `dqk61`; Task 4 checks `dqk15.f` and `dqk31.f` for the bib).
     QUADPACK has no 7-point rule, so gk7 is decided like Clenshaw-Curtis, by
     Task 0's criterion (Decision B).
   - Held as data: `MethodClass.__init__(..., rescale_error: bool = False)`,
     checked with the existing true-or-false check (`_check_bools` style), not
     the integer check of `degree`. The four `UniformMethodClass(...)` calls of
     `methods/gauss_kronrod.py` pass it (`_build_gauss_kronrod_tableau` builds
     only a `_Tableau`). `docs/development/adding_a_method.md` gains a
     `rescale_error` row.
2. **Where.**
   - `_RK_integral(h, y, tableau_b, y0, *, deviation: bool = False)` always
     returns three values, the third None without `deviation` (one return type
     for mypy). With it, in the same blocks of `_BLOCK_BYTES` that form
     `b * y`, it returns each row's $h\sum_j |b_j|\,|y_j - \sum_i b_i y_i|$: the
     mean is the unscaled row sum, as SciPy's `y0 = s_k / 2`, never $K/h$ (NaN
     for the zero-width rows `tests/test_rk_integral.py` covers; undefined for
     $h$ of shape [N, T > 1]). The integral's bits do not change; N = 0 works.
   - `_calculate_integral` applies Eq. (1) per output component when
     `self.method.rescale_error`, detached, through one module-level function
     `_rescale_error(error, deviation)`: unchanged where $R = 0$ or
     $|K-G| = 0$ (`dqk21.f`), sign of $K-G$ kept, NaN and Inf propagate.
   - **Constant f** (review run): $K - G$ is not 0 (gk21's $b_\text{err}$ sums
     to 5.6e-17, and in float32 f = 1 gives $|E| = 8.3\times10^{-9}$, $R = 2.2\times10^{-8}$,
     so the estimate saturates at $R$, 2.7× larger). Only exactly constant
     values give $R = 0$.
3. **Per output component, before the norm** (Decision C). For D = 1 it is
   SciPy's estimate; for D > 1 SciPy rescales the norm.
4. **What is reported.** `mesh_quadrature_errors` and `integral_error` are the
   rescaled estimate. `integral_error` stays a signed sum (sign of $K - G$);
   the docs say it is no longer a difference of two rules, and that QUADPACK
   sums absolute values.
5. **Noise** (Decision E). Task 0 measures, for each dtype: E1 Eq. (1) as
   QUADPACK; E2 inflate-only, $\tilde e = \max(|K-G|, \text{Eq. (1)})$, which
   removes the shrink side; and the plain estimate. The user chooses at the
   gate, possibly per dtype.
6. **The two rules that assume the estimate shrinks as $h^k$.**
   - **Four-piece split** (Decision D, to be re-confirmed after Task 0).
     - *Option 0*: today's code, the rescaled ratio against $2^k$. No new code.
     - *Option 2*: the plain ratio against $2^k$. Store it as the norm family's
       reduced plain error, [N] (accelerate raises with `"failure_fraction"`),
       with the floor column of `reduced_errors`; the loop passes it as
       `_adaptively_increase_mesh`'s `error_ratios`; the ratios recorded and
       returned stay the rescaled ones.
     - *Why option 2's "safe" argument was wrong* (review, reasoning). Whether
       a split in four pays depends on the halves' $\rho$, not the parent's.
       Smoothly, a halving divides $|K-G|$ by $2^k$ and $R$ by 4, so a half's
       $\rho$ is about $2^{k-2}$ times smaller and the halves are almost always
       in the shrinking regime. There a half fails only if its plain estimate is
       above about $\text{tol}\,\sqrt{R_\text{half}/(200^3\,\text{tol})}$, so a
       parent with a plain ratio in $[2^{k}, \text{about } 81 \cdot 2^k]$ can be
       split in four for nothing whenever $R_\text{half} > 8\times10^6\,\text{tol}$.
     - The review measured 768 runs (gk7–gk31): runs where accelerate evaluated
       more points than halve were 8 today, 20 with option 0 and 10 with option
       2; total points accelerate/halve 0.974 today, 1.006 and 0.9995. Neither
       option keeps accelerate's saving. Task 0 measures both again.
   - **`power_law` merge cutoff**: `MethodClass.estimate_exponent -> float`,
     `1.5 * error_exponent - 1` when `rescale_error`, else `error_exponent`;
     derived, not stored. It makes the cutoff more cautious, since the rescaled
     estimate grows at most $2^{3k/2-1}$ per merge (review, reasoning).
7. **Merge prediction** (Decision F at the gate). The merged subinterval's
   rescaled estimate needs its $R$, which is not linear in the stored values.
   - *F1, exact (same assumption as today's prediction).* Interpolate the
     stored values onto the merged nodes, $\hat y = M_L y_L + M_R y_R$, and apply
     the estimator. The matrices are applied per distinct width ratio to the
     pairs that have it, with no per-pair gather (a gather is
     $65{,}536 \times 2 \times 441 \times 8$ B = 462 MB per chunk for D = 1),
     and chunks are sized by `_MERGE_CHUNK // (C * D)`. Methods without
     rescaling keep today's four vectors (two code paths); deriving the vectors
     from the matrices for every method is one path but changes the merge
     decisions' last bits for the other methods.
   - *F2, bounds (review's proposal, reasoning, to be checked before use).* Keep
     today's vectors for $\hat Q$ and $\hat E$, and bound the merged $R$ by
     $R_\text{lo} = h_L|m_L - m| + h_R|m_R - m|$ and $R_\text{hi} = R_L + R_R +
     R_\text{lo}$ ($m_i = Q_i/h_i$, $m = (Q_L+Q_R)/H$). Since Eq. (1) is not
     monotone in $R$, the prediction is its maximum over $[R_\text{lo}, R_\text{hi}]$:
     $200|\hat E|$ if that lies inside, else the larger end value. $R_i$ comes
     from one deviation pass over the stored values at the end of the call.
     Exact for integrals by the triangle inequality, only approximately for the
     quadrature sums.
   - Either way a D = 1 merge-peak test is added, and the user guide's
     end-of-call memory numbers (`ug-end-of-call-memory`, CLAUDE.md's "5.5 MiB
     more for the merge prediction's blocks") are re-measured.

## 4. Decisions

Decided by the user on 2026-11-28, before Task 0:
- A: on for the Gauss-Kronrod methods, with no switch. **Re-opened by the
  review**: A assumed the estimate helps in both dtypes; section 2.1 shows a
  cost blow-up in float32 and a false `converged=True` in float64.
- B: Clenshaw-Curtis off unless Task 0 shows a gain as large as gk21's. The
  criterion, made precise: a method is rescaled only if, on Task 0's grid, (1)
  its relative drop in over-tolerance runs is at least gk21's, (2) its median
  increase in points is at most gk21's, and (3) it adds no false
  `converged=True`. It applies to gk7 too.
- C: per output component.
- D: option 2, to be re-confirmed against option 0 with Task 0's numbers.

Open at the gate after Task 0:
- **E. Noise.** E1 QUADPACK's Eq. (1); E2 inflate-only; either for float64
  only, with the plain estimate in float32; or stop the rescaling plan. Decided
  per dtype from Task 0's false-converged counts and point costs.
- **F. Merge prediction.** F1 exact interpolation, or F2 bounds (section 3,
  item 7).

## Global constraints

- No extra evaluation of `f`, in any mode (user rule).
- No extra read of the device in the loop. The deviation sum is formed in
  `_RK_integral`'s blocks: the peak of the quadrature calculation is unchanged.
- The integral and `mesh_quadratures` are bit for bit unchanged for a given
  mesh; only the estimates and the decisions built on them change.
- The floor plan's rules hold: `converged` judges without the floor, and Task 0
  counts every false `converged=True` it creates.
- Every cited number must be in a `docs/references.bib` `checked` field.
- mypy, numpydoc, vocabulary test, Sphinx `-W` clean.

## Review focus

1. **Exactly constant values** ($R = 0$) and $K = G$ exactly: estimate
   unchanged, no division by zero. A float32 constant gives a nonzero
   $|K-G|$ that saturates at $R$; that is expected, not a bug.
2. **A NaN value on one node**: the estimate is NaN and the subinterval is
   accepted as non-finite, as today.
3. **float32, `take_gradient=True`, a learnable integrand**: the gradient is
   unchanged when the mesh is unchanged (assert equal `h` first).
4. **Warm starts**: calls 3 to 5 from `state=` have `n_start_steps_split == 0`
   and the same `state.mesh` (after Task 3).
5. **Ill-conditioned integrands and float32 tight tolerances** (section 2.1):
   Task 0 counts; a test pins the decided behavior.
6. **Merge memory with D = 1** (item 7): a peak test.

---

### Task 0: Measurement (gate; no library code changes)

**Files:** `$SCRATCH/padaquad_rescale/` (scripts, results; compute node), and
the tables written into section 5 of this file.

- [ ] **Step 1: Harness.** A monkeypatch of `_calculate_integral` (variants
  `plain`, `E1`, `E2`, per output component, sign kept) and of
  `_adaptively_increase_mesh` (option 0: the ratios as given; option 2: the
  ratios times `R(|plain|) / R(|rescaled|)` per row, which is the plain ratio
  for the norm family at any D). Count points (a counting f), passes (calls of
  `_adaptively_increase_mesh`), `converged`, and error / tolerance against the
  exact integral (tolerance `max(atol, rtol R(|I|))`, "2" norm). A point budget
  of 5e7 per run (the counting f raises; the run is recorded as over budget).
  `max_adaptive_splits=30`, `build_state_mesh=False` (single-call metrics do
  not depend on `_get_optimal_mesh`, which only builds `state.mesh`).
- [ ] **Step 2: Grid.**
  - Methods gk7, gk15, gk21, gk31 (halve: plain, E1, E2; accelerate: plain, E1
    with options 0 and 2, E2 with options 0 and 2) and cc17, cc33 (halve:
    plain, E1, E2).
  - Integrands with exact integrals: `integrand_dict`; `oscillatory`, `chirp`,
    `sharp_peak`, `spectrum`, `kink`; the corner $|100\pi\cos(\pi t+\varphi)|$
    for three $\varphi$; sin(2e4 t); sin(3e3 t); the jump at 0.3183…; a
    Gaussian peak of width 1e-3; 1000 + sin(t). `many_outputs` (D = 1000) in a
    separate, smaller run.
  - float64: `atol` 1e-6, 1e-8, 1e-10; `rtol` 1e-10 and 1e-13 (`atol=0`).
    float32: `atol` 1e-3, 1e-4, 1e-5; `rtol` 1e-5 and 1e-6.
  - Seeds 0–4. CPU, one compute node, split into parallel processes.
- [ ] **Step 3: Tables** (section 5), per method and dtype and variant: runs
  over tolerance; false `converged=True` (converged, error > tol); runs not
  converged although error ≤ tol; median and total points relative to plain;
  runs over budget; for accelerate, runs worse than halve and total and median
  points relative to halve, for options 0 and 2. Apply Decision B's criterion.
  Then stop: the user decides A (re-opened), D, E and F.

### Task 1: The rescaled estimate

**Files:** `padaquad/methods/_base.py`, `padaquad/methods/gauss_kronrod.py`,
`padaquad/quadrature/base.py` (`_RK_integral`, `_rescale_error`,
`_calculate_integral`); tests in `tests/test_rk_integral.py`,
`tests/test_base_and_methods.py`, `tests/test_methods_registry.py`,
`tests/test_error_computation.py`, `tests/test_scipy_agreement.py`.

- [ ] **Step 1: Failing tests.**
  - `test_rescale_error_formula`: the formula at $\rho$ = 1e-9, 1e-5, 1e-2;
    0 → 0; $R = 0$ → unchanged; a negative error keeps its sign; NaN → NaN.
  - `test_rk_integral_deviation_rows`: equals
    `h * (b.abs() * (y - (b*y).sum(1, keepdim=True)).abs()).sum(1)` within 1
    ulp; the integral bit for bit with and without `deviation`; N = 0, 1,
    zero-width rows (no NaN), and blocks.
  - `test_gk21_error_matches_scipy`: per regime (shrunk $\rho \in [10^{-9},
    10^{-7}]$, inflated $[10^{-6}, 10^{-3}]$, saturated), cases built from the
    Runge function and |cos| near its corner, with each regime's count asserted
    as a precondition. Compare $R$ with SciPy's `dabs`, and the estimate with
    its `err` where that is above `round_err`, to `rtol = 1e-12 +
    10 eps |K| / |K-G|`. `scipy.integrate._quad_vec._quadrature_gk21` is
    private: `pytest.importorskip`-style guard.
  - `test_rescale_flags`: `rescale_error` and `estimate_exponent` per method,
    as decided by B.
  - `test_gradient_unchanged_by_rescaling`: same `h` first, then the same
    `theta.grad` bit for bit with `rescale_error` forced False and True
    (`monkeypatch.setattr` on the solver's own method object, never the
    registry or `_CONVERTED`).
  - The test pinning Decision E's behavior (section 2.1 cases).
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement design items 1–5.
- [ ] **Step 4:** Run the new tests; then the whole suite on a compute node.
  Expected to change (review): the snapshots; the accelerate docstring
  numbers in `test_split_statistics.py`; `test_float32_rtol_against_unit_roundoff`;
  the floor-limited float32 `exp` tests; the corner seeds test; the doctest at
  `results.py:199`; possibly `test_path_integral.py`;
  `examples/verification/integral_accuracy.py`. `test_convergence_rate.py`
  skips the Gauss-Kronrod methods and will not change. List the failures for
  the user; regenerate snapshots only after the user agrees.
- [ ] **Step 5: Commit.**

### Task 2: The four-piece split (D) and the `power_law` exponent

**Files:** `padaquad/results.py` (`MethodOutput` docstring: the error is no
longer $h\sum b_\text{err} y$; with option 2 the new field), `padaquad/quadrature/base.py`
(`_calculate_integral`; `_evaluate_f_on_split_nodes`, which rebuilds
`MethodOutput` from `quadrature_parts` and `error_parts` and needs a third
list; `_adaptively_increase_mesh`, which filters `MethodOutput` fields by
`keep_idx` and must drop or filter the new field; the loop's Step 4–5;
`_merge_inputs`), tests in `tests/test_split_statistics.py`,
`tests/test_adaptive_steps.py`, `tests/test_prune_and_optimal.py`.

- [ ] **Step 1: Failing tests.**
  - With option 2: `test_four_piece_split_uses_the_plain_ratio`, a spy on
    `_adaptively_increase_mesh` (parametrized over `take_gradient`,
    `trade_speed_for_memory` and `evaluation_buffer=0`): its `error_ratios` are
    the plain reduced ratios of the batch, its `keep_mask` from the rescaled
    ones, and `IntegrationResult.error_ratios` the rescaled ones.
  - `test_power_law_cut_uses_estimate_exponent`: the cutoff for gk21 and
    dopri5.
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement design item 6 as decided.
- [ ] **Step 4:** Run `test_split_statistics.py`, `test_max_adaptive_splits.py`,
  `test_adaptive_steps.py`, `test_trade_speed_for_memory.py`; report failures
  before changing tests.
- [ ] **Step 5: Commit.**

### Task 3: Merge prediction with the same estimator (Decision F)

**Files:** `padaquad/quadrature/base.py` (`_merged_pair_weights`,
`_cached_merged_pair_weights`, `_predict_merged_errors`, `_merge_inputs`);
`tests/test_prune_and_optimal.py`, `tests/test_record_and_sort.py`.

- [ ] **Step 1: Failing tests.**
  - `test_predicted_merge_uses_the_rescaled_estimate`: a polynomial of degree
    at most 20 (interpolation exact), equal widths; the prediction equals
    `max(|E_rescaled|, |Q_hat - Q_l - Q_r|)` computed from f at the merged
    nodes, to 1e-12 (F1), or lies between the bounds' end values (F2).
  - `test_warm_start_fixed_point_with_rescaling`: corner integrand, gk21,
    float64, `atol=1e-8`; calls 3 to 5 from `state=` have
    `n_start_steps_split == 0` and the same `state.mesh`.
  - `test_merge_prediction_peak_d1`: D = 1, many pairs; the record device's
    peak within the documented bound.
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement as decided.
- [ ] **Step 4:** `test_prune_and_optimal.py`, `test_record_and_sort.py`, the
  snapshot test; time `_get_optimal_mesh` on `spectrum` and `chirp` on a
  compute node and add the numbers to `predicted-merge-cost.md`.
- [ ] **Step 5: Commit.**

### Task 4: Documentation

- [ ] **Step 1:** `docs/user_guide/error_control.md`: Eq. (1), $R$, the
  break-even $\rho = 200^{-3} = 1.25\times10^{-7}$ (derivation; Gonnet's text
  says 1.25e-6 while calling it float32's machine precision, 1.19e-7, so the
  1e-6 is most likely a typo — say so, labeled as ours), the exponent
  derivation, Gonnet Eq. (26) and Table 3, Decision E's behavior. Replace
  "QUADPACK also rescales its error estimate, which PadaQuad does not".
- [ ] **Step 2:** Every other place that calls the estimate a plain difference
  or says PadaQuad does not rescale: `methods/gauss_kronrod.py` module
  docstring; `_round_floor`, `_calculate_integral`, `_warn_not_converged`
  docstrings; `MethodOutput` and `IntegrationResult` field docs;
  `docs/user_guide/methods.md:102`; `ug-four-pieces`;
  `docs/development/adding_a_method.md` (the `rescale_error` row); the methods
  table (`docs/_ext/methods_table.py`).
- [ ] **Step 3:** `docs/references.bib`: `gonnet2012` (Eq. (26), Sec. 2.4,
  Table 3, Secs. 5.1–5.3, arXiv v2 HTML, the break-even note);
  `quadpack_netlib` (`dqk15.f`, `dqk31.f` rescaling lines); `scipy_quadvec`
  (lines 537–546 of 1.17.1, read).
- [ ] **Step 4:** `accuracy-accidental-acceptance.md` option 6 status and
  Task 0's numbers; `CLAUDE.md` (Method portfolio, Error computation modes,
  memory numbers, the test table rows touched).
- [ ] **Step 5:** `CHANGELOG.md` under Unreleased (the version number is
  changed in a release PR, as for 2.1.0).
- [ ] **Step 6:** Sphinx `-W`, numpydoc, mypy, `tests/test_docs_*.py`. Commit.

### Task 5: Verification

- [ ] **Step 1:** Full suite on a compute node, CPU and GPU; the known
  failures of `main` (matplotlib missing in the CI venv;
  `examples/verification/merge_prediction.py` on GPU) aside.
- [ ] **Step 2:** `examples/verification/*` and the gallery scripts.
- [ ] **Step 3:** The popcornn reproducer and its 10-mesh sweep.
- [ ] **Step 4:** Ask the user whether to re-run the performance benchmark.
- [ ] **Step 5:** An adversarial review of the branch.

## 5. Measurements (Task 0, 2026-11-28)

34,440 runs on one CPU node (nid200480), the grid of Task 0 (19 integrands with
exact integrals; 5 tolerances per dtype; seeds 0–4; `max_adaptive_splits=30`;
a budget of 5e7 points; branch `floor_convergence` at `6c26cf8`). Scripts and
raw results: `$SCRATCH/padaquad_rescale/` (`task0.py`, `aggregate.py`,
`out/*.jsonl`, `tables.md`). "Over tol": error above the requested tolerance.
"False converged": `converged=True` with the error above it. Points relative to
the plain estimate on the same run.

### 5.1 Halving, per method and dtype

| method | dtype | variant | over tol | false converged | not converged, error ≤ tol | over budget | median points | total points |
|---|---|---|---|---|---|---|---|---|
| gk7 | float64 | plain / E1 / E2 | 76 / 59 / 58 | 73 / 56 / 55 | 0 / 3 / 3 | 0 / 0 / 0 | 1 / 1.000 / 1.018 | 1 / 0.768 / 1.044 |
| gk15 | float64 | plain / E1 / E2 | 65 / 35 / 35 | 55 / 29 / 25 | 0 / 3 / 3 | 0 / 0 / 0 | 1 / 1.000 / 1.000 | 1 / 0.419 / 1.019 |
| gk21 | float64 | plain / E1 / E2 | 49 / 30 / 30 | 39 / 25 / 20 | 0 / 2 / 2 | 0 / 0 / 0 | 1 / 1.000 / 1.000 | 1 / 0.297 / 1.013 |
| gk31 | float64 | plain / E1 / E2 | 53 / 34 / 32 | 43 / 29 / 22 | 0 / 3 / 3 | 0 / 0 / 0 | 1 / 1.000 / 1.000 | 1 / 0.231 / 1.010 |
| cc17 | float64 | plain / E1 / E2 | 44 / 28 / 27 | 39 / 23 / 22 | 0 / 3 / 3 | 0 / 0 / 0 | 1 / 1.000 / 1.000 | 1 / 0.482 / 1.022 |
| cc33 | float64 | plain / E1 / E2 | 42 / 26 / 24 | 32 / 21 / 14 | 0 / 2 / 2 | 0 / 0 / 0 | 1 / 1.000 / 1.000 | 1 / 0.293 / 1.015 |
| gk7 | float32 | plain / E1 = E2 | 161 / 98 | 119 / 67 | 12 / 19 | 0 / 10 | 1 / 1.281 | 1 / 3.340 |
| gk15 | float32 | plain / E1 = E2 | 150 / 70 | 110 / 43 | 8 / 16 | 5 / 15 | 1 / 1.190 | 1 / 2.745 |
| gk21 | float32 | plain / E1 = E2 | 144 / 72 | 105 / 39 | 9 / 16 | 5 / 15 | 1 / 1.181 | 1 / 2.768 |
| gk31 | float32 | plain / E1 = E2 | 128 / 64 | 88 / 31 | 9 / 12 | 5 / 15 | 1 / 1.129 | 1 / 2.836 |
| cc17 | float32 | plain / E1 = E2 | 148 / 71 | 108 / 42 | 4 / 14 | 5 / 15 | 1 / 1.235 | 1 / 2.714 |
| cc33 | float32 | plain / E1 = E2 | 131 / 65 | 90 / 33 | 8 / 11 | 5 / 15 | 1 / 1.211 | 1 / 2.725 |

(450 runs per row, 465 for gk21 with `many_outputs`.) In float32, E1 and E2
give identical results in every run: Eq. (1) never lowered a float32 estimate
on this grid, as section 2.1 predicts.

**False `converged=True` that rescaling creates** (the run was right under the
plain estimate): E1 float64 30, E1 float32 11, **E2 float64 0**, E2 float32 11.
E1's float64 cases are the shrink of section 2.1, for example sin(2e4 t) at
`rtol` 1e-13 with gk21 in all 5 seeds (error/tol 267 to 1,410, against
`converged=False` with the plain estimate). Without new ones, E2 still removes
about half of today's false `converged=True` in float64 (gk21: 39 → 20).

### 5.2 Accelerate against halve, with the same estimate (float64)

| method | plain (today) | E1 opt0 | E1 opt2 | E2 opt0 | E2 opt2 |
|---|---|---|---|---|---|
| gk7 | 18 worse, total 0.778 | 33, 0.801 | 34, 0.840 | 21, 0.783 | 17, 0.784 |
| gk15 | 4, 0.911 | 6, 0.830 | 7, 0.840 | 5, 0.911 | 4, 0.912 |
| gk21 | 0, 0.956 | 2, 0.871 | 1, 0.876 | 0, 0.954 | 0, 0.956 |
| gk31 | 0, 0.981 | 2, 0.939 | 0, 0.930 | 0, 0.979 | 0, 0.982 |

("worse": runs where accelerate evaluates more points than halve; total:
accelerate's points over halve's.) With E2 in float64 both options keep
today's savings; option 0 needs no new code. In float32, option 0 is worse than
halve in more runs (gk7 45, gk15 16) than option 2 (17, 6).

### 5.3 What the numbers say (our reading)

- **float32: rescaling should not be used.** It halves the over-tolerance
  runs but costs 2.7 to 3.3 times the points in total, 1.13 to 1.28 times in
  median, adds 10 runs over the 5e7-point budget, and adds false
  `converged=True` (11) and false `converged=False` (7 to 8 per method).
- **float64: E2 (inflate-only) is the candidate.** Over-tolerance runs fall by
  24 % (gk7) to 46 % (gk15), false `converged=True` by 25 % to 56 %, at a total
  cost of +1 % to +4 % points and no change in the median, and it creates no
  new false `converged=True`. E1 is cheaper (0.23 to 0.77 of the points) only
  because it shrinks estimates, which is what creates its 30 false
  `converged=True`.
- **Decision B's criterion, applied to float64 E2** (drop in over-tolerance
  runs at least gk21's 38.8 %, median cost at most gk21's, no new false
  `converged=True`): gk15 (46 %), gk31 (40 %) and cc33 (43 %) pass; cc17
  (38.6 %) misses by 0.2 points; gk7 (24 %) fails. The criterion is sharper
  than the data's resolution here.
- **Decision D:** with E2 in float64, options 0 and 2 are equal to within one
  run; option 0 needs no code.
- **The 3 to 2 "not converged, error ≤ tol" float64 runs** under E1 and E2 are
  inflated estimates above a tolerance the true error meets: the cost side of
  Gonnet's false negatives.

## 6. Confidence

- **Sure:** the formula and its normalization against SciPy (review run: $R$
  equals SciPy's `dabs`; the 200 and 3/2 apply to the same quantity); Gonnet's
  Table 3 rows quoted; section 2's and 2.1's measured numbers.
- **Unsure:** the net value of rescaling once noise is handled (Task 0);
  whether option 0 or 2 is better; F2's accuracy.
- **Reasoning, not from a source:** the exponents $3k/2-1$ and $3k/2-3/2$; the
  halves' $\rho$ argument; the noise mechanism of section 2.1; F2's bounds.

## 7. Changes from the adversarial review (2026-11-28)

| Critique | Change |
|---|---|
| 1. float32 cost blow-up and float64 false `converged=True` (blocking) | Section 2.1; design item 5; Decision E; Task 0 cases; A re-opened |
| 2. Option 2's safety argument wrong; mixed counts | Item 6 rewritten; option 0 measured beside option 2; D to be re-confirmed |
| 3. Merge prediction memory (462 MB per chunk for D = 1); a cheaper design | Item 7: per-ratio application, chunks by C·D, F1 or F2 at the gate, D = 1 peak test |
| 4. `MethodOutput` sites missed | Task 2 files: `_evaluate_f_on_split_nodes`, `keep_idx` filtering, recorded ratios, docstring; reduced [N] plain field |
| 5. SciPy test half vacuous, tolerance marginal | Per-regime cases with counts, R vs `dabs`, tolerance with the cancellation term, import guard |
| 6. Task 0 too large, wrong float32 tolerances, D > 1 patch | Task 0 rewritten: tolerances, cap, budget, `build_state_mesh=False`, 5 seeds, `many_outputs` apart, B's criterion |
| 7. Constant f; the mean; return type | Item 2: unscaled row-sum mean, three return values, constant-f expectation |
| 8. Gonnet's 1.25e-6 | Task 4, Step 1: our derivation, typo noted |
| 9. Tests that would pass anyway | Spy test carries option 2; equal `h` precondition; method copy monkeypatch; polynomial merge test; fixed-point assertions |
| 10. Expected failures wrong | Task 1, Step 4 list replaced |
| 11. Stale references and unlisted docs | Header; function names instead of line numbers; Task 4, Step 2 list; builder; bool check; `integral_error` |
