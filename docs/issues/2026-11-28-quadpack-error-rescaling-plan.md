# QUADPACK's rescaling of the Gauss-Kronrod error estimate — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

Status: plan, not started (2026-11-28, PadaQuad 2.1.0, `aa4c728`). Carry out
`2026-11-27-rounding-floor-convergence-plan.md` first. Task 0 ends at a gate
where the user decides the scope (section 4) before any code changes.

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
- The two rules that assume the estimate shrinks as $h^k$:
  - the four-piece split is decided from the plain $|K - G|$ of the batch,
    with today's threshold (Decision D, option 2);
  - the `power_law` merge cutoff uses the exponent of the rescaled estimate.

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

## 3. Design

1. **Which methods.**
   - The constants 200 and 3/2 were tuned for QUADPACK's Gauss-Kronrod rules.
     QUADPACK applies the same lines in `dqk15` through `dqk61`;
     `quadpack_netlib`'s `checked` field covers only `dqk21.f` lines 176–180,
     so Task 1 checks `dqk15.f` and `dqk31.f`.
   - Plan: rescale `gk7`, `gk15`, `gk21` and `gk31`. Not the Runge-Kutta
     pairs (`dopri5` has negative weights, and nothing supports the
     constants there), not `interpolatory3_variable`, and Clenshaw-Curtis
     only if Task 0's measurement supports it (Decision B).
   - Held as data: `MethodClass.__init__(..., rescale_error: bool = False)`,
     validated as a bool like `degree`. The Gauss-Kronrod builder
     (`methods/gauss_kronrod.py`) passes True. No rule-specific subclass.
2. **Where.**
   - `_RK_integral` (`quadrature/base.py:90`) gains
     `deviation: bool = False`. In the same blocks of `_BLOCK_BYTES` in which
     it forms `b * y`, it returns each row's $\sum_j |b_j|\,|y_j - K/h|$, so
     no [N, C, D] temporary larger than a block is made. The integral's bits
     do not change.
   - `_calculate_integral` (`base.py:701`), when
     `self.method.rescale_error`, applies Eq. (1) per output component,
     detached. Apply it only where $R \ne 0$ and $|K-G| \ne 0$, as `dqk21.f`
     does. Keep the sign of $K - G$ (`integral_error` is a signed sum).
   - Non-finite values stay non-finite, so `_accept_reject_masks` treats them
     as today.
   - Eq. (1) is one module-level function, `_rescale_error(error, deviation)`,
     because Task 3 uses it too.
3. **Per output component, before the norm.**
   - SciPy rescales after taking the norm: `err = norm((K-G)h)`,
     `dabs = norm(R)`. PadaQuad would rescale each component and then reduce.
   - This is one place for both `error_norm` families (the norm family and
     `"failure_fraction"`), and it is identical to SciPy for D = 1. For
     D > 1 it differs from SciPy (Decision C).
4. **What is reported.** `mesh_quadrature_errors` and `integral_error` become
   the rescaled estimate, the one that decides. The docs must say so.
5. **Rounding floor.**
   - Unchanged: PadaQuad keeps it on the tolerance (decision 4 of the floor
     plan).
   - Caution (reasoning): in float64 a noise-level discrepancy
     ($\rho \sim 10^{-13}$) is shrunk about 1,000-fold by Eq. (1). For an
     ill-conditioned integrand, whose rounding noise is well above $\varepsilon|K|$,
     this can accept a subinterval at a tolerance below its noise.
   - QUADPACK guards against this by raising the error to
     $50\varepsilon \int|f|$ after rescaling; PadaQuad's floor plan does not.
     Task 0 measures it (`chirp` at tight float64 tolerances). If it shows,
     raise it with the user rather than adding a guard here.
6. **The two rules that assume the estimate shrinks as $h^k$.**
   - **The four-piece split** (`split_rule="accelerate"`, `base.py:2347`;
     Decision D, option 2):
     - It is decided from the *plain* ratio $|K-G|/\text{tol}$ of the batch,
       with today's threshold $2^k$, $k$ = `error_exponent`.
     - Accept-or-split still uses the rescaled ratio. A subinterval is split
       in four when it fails the rescaled rule and its plain ratio is at
       least $2^k$.
     - **Why.** The rescaled estimate does not shrink at one rate. It falls by
       about $2^{3k/2-1}$ per halving where the rules agree closely, but only
       2–4× where it is capped at $R$. So no threshold on it fits both. The
       plain estimate keeps today's $h^k$ behavior and today's measured
       savings.
     - **Why it is safe.** Where $\rho > 1.25\times10^{-7}$ the rescaled
       estimate is at least the plain one (Eq. (1)). So a plain ratio of at
       least $2^k$ predicts that both halves fail the rescaled rule too. The
       exception, a well-resolved subinterval with a large plain ratio, needs
       $R > 10^{13}\,\text{tol}$; Task 0 counts it.
     - **What it needs.** The batch's plain $K - G$ alongside the rescaled
       one: one more [N, D] field of `MethodOutput`, `plain_errors` (detached,
       the same tensor when the method does not rescale), held only for the
       batch, never recorded.
     - **How.** The loop computes the plain ratio with `_compute_error_ratios`
       on it, only when `split_rule="accelerate"` and the method rescales,
       and passes it as `_adaptively_increase_mesh`'s `error_ratios`. That
       argument decides only the four-piece split; the accept mask comes from
       the rescaled ratio.
     - The re-check's extra positions, Step 7 and `_get_optimal_mesh` halve,
       as today.
   - **The `power_law` merge cutoff** (`base.py:3211`) sums rescaled errors.
     It uses a new derived property
     `MethodClass.estimate_exponent -> float`: `1.5 * error_exponent - 1`
     when `rescale_error`, else `error_exponent`. It is derived, not stored,
     so `error_exponent` stays the one source of truth. Only this cutoff
     uses it.
7. **Merge prediction** (`_predict_merged_errors`, `base.py:3318`).
   - Today it applies four linear weight vectors (`_merged_pair_weights`) to
     the stored values, giving the merged $K$ and $K - G$. $R$ is not linear
     in the values, so the interpolated values $\hat y$ at the merged nodes
     must be formed.
   - New design: `_merged_pair_weights` returns the interpolation matrices
     [R, 2, C, C] (left and right neighbor to the merged nodes; the
     barycentric basis it already builds, `shared`). The cache holds them:
     256 × 2 × 21² × 8 B = 1.8 MB.
   - $\hat y$ = M_L y_L + M_R y_R, per chunk of `_MERGE_CHUNK` elements.
     Then the method's weights and `_rescale_error` give $\hat Q$, $\hat E$
     and $\hat R$, as for an evaluated subinterval.
   - The prediction stays $\max(|\hat E|, |\hat Q - Q_i - Q_{i+1}|)$, with
     $\hat E$ now rescaled.
   - It costs about $C/2 = 10\times$ more arithmetic in the prediction for
     gk21 (open cost issue `predicted-merge-cost.md`); Task 3 measures it.
   - Methods without `rescale_error` keep today's vectors bit for bit (no
     interpolation matrices built).

## 4. Decisions for the user (at the gate after Task 0)

Decided by the user on 2026-11-28, before Task 0:
- A: on for the Gauss-Kronrod methods, with no switch.
- B: Clenshaw-Curtis off unless Task 0 shows a gain as large as gk21's.
- C: per output component.

- D: option 2. Four-piece splits are decided from the plain ratio with
  today's threshold $2^k$ (design item 6).

- **A. Default.**
  - **Recommended:** on for the Gauss-Kronrod methods, with no switch, as in
    QUADPACK and SciPy. It changes every Gauss-Kronrod result (snapshots, the
    performance page) and is a minor-version change (2.2.0, CHANGELOG).
  - **Alternative:** a constructor option. It doubles the test matrix and
    goes against least new code.
- **B. Clenshaw-Curtis.** Decide from Task 0's numbers.
  - **Recommended:** off, unless its gain is as large as gk21's, since the
    constants were not tuned for it.
- **C. D > 1.**
  - **Recommended:** per component, as in design item 3.
  - **Alternative:** SciPy's norm-then-rescale, for the norm family only.
- **D. `split_rule="accelerate"`** (decided: option 2).
  - Option 1, not taken: threshold $2^{3k/2-1}$ on the rescaled ratio. It is
    safe, but four-piece splits almost stop, and most of accelerate's measured
    savings go.
  - Option 2, taken: the plain ratio with threshold $2^k$. It needs the
    batch's plain estimate only while the batch is judged, not recorded.

## Global constraints

- No extra evaluation of `f`, in any mode (user rule).
- No extra read of the device in the loop. The deviation sum is formed in
  `_RK_integral`'s blocks: peak memory of the quadrature calculation unchanged
  (`tests/test_rk_integral.py` block test, extended).
- The integral and `mesh_quadratures` are bit for bit unchanged for a given
  mesh. Only the estimates and the decisions built on them change.
- Every cited number (Gonnet Table 3, `dqk*.f` lines, SciPy lines) must be in
  a `docs/references.bib` `checked` field.
- mypy, numpydoc, vocabulary test, Sphinx `-W` clean.

## Review focus

1. **A subinterval where $f$ is constant** ($R = 0$) or $K = G$ exactly.
   Expected: estimate unchanged (0 stays 0), no division by zero. Task 1
   test.
2. **A NaN value on one node.** Expected: the estimate is NaN and the
   subinterval is accepted as non-finite, as today. Task 1 test.
3. **float32, `take_gradient=True`, a learnable integrand.** Expected: the
   gradient bit for bit unchanged, since the estimate is detached. Task 1
   test (the gradient equals today's).
4. **Warm starts.**
   - A merged pair predicted to pass must pass when evaluated.
   - Expected: repeated calls from `state=` reach a fixed point with no
     subinterval of the state's mesh split
     (`test_prune_and_optimal.py` fixed-point test, plus a new test on the
     corner integrand).
5. **An ill-conditioned integrand at a tight float64 tolerance** (design
   item 5). Measured in Task 0; a test only if a fix is decided.
6. **`split_rule="accelerate"` with `take_gradient=True`, and with the
   re-check.** Expected: the plain ratio is computed for each batch the
   loop judges, and the re-check's extra positions halve. Task 2 spy test,
   parametrized over `take_gradient`.

---

### Task 0: Measurement (gate; no library code changes)

**Files:** a script in the scratchpad, plus a report appended to this file
(section 5, created in this task).

- [ ] **Step 1:** Write the harness from the monkeypatch of the floor plan's
  section 6 (`variants.py`, `rescale` variant; the session scratchpad may be
  gone, so rebuild it from design item 2).
  - Count runs over tolerance, worst error / tolerance, subintervals
    evaluated, wall time and passes.
  - Grid:
    - methods: `gk7`, `gk15`, `gk21`, `gk31`, `cc17`, `cc33`;
    - integrands: `integrand_dict`, `hard_integrand_dict`, the corner family
      of the floor plan, and the cases of `accuracy-accidental-acceptance.md`;
    - tolerances: `atol` 1e-6, 1e-8, 1e-10 and `rtol` 1e-10;
    - float64 and float32, seeds 0–9;
    - `split_rule` "halve" and "accelerate". With "accelerate", the
      four-piece split is decided from the plain ratio (option 2). The
      monkeypatch keeps the plain estimate for this.
    - CPU on a compute node (project memory: timings only there).
  - For "accelerate", also count:
    - the runs where it evaluates more points than "halve" under the same
      rescaled estimate;
    - the same count today, without rescaling (2.0 measured 11 of 5,024 runs,
      none with gk21, gk31 or cc33);
    - passes, and four-piece splits per run.
  - If option 2 makes accelerate cost more points than halving in more runs
    than today, stop and report it to the user.
- [ ] **Step 2:** Add the ill-conditioned check of design item 5:
  `sin(2e4 t^2)` and `chirp` at float64 `rtol` 1e-12 and 1e-13, before and
  after. Count runs that report `converged=True` with an error above the
  tolerance.
- [ ] **Step 3:** Write the tables into section 5 of this file and stop.
  The user decides A–D.

### Task 1: The rescaled estimate

**Files:**
- Modify: `padaquad/methods/_base.py` (`MethodClass.__init__`, docstring,
  validation; `estimate_exponent`).
- Modify: `padaquad/methods/gauss_kronrod.py` (builder passes
  `rescale_error=True`).
- Modify: `padaquad/quadrature/base.py`: `_RK_integral`, new
  `_rescale_error`, `_calculate_integral`.
- Tests: `tests/test_rk_integral.py`, `tests/test_base_and_methods.py`,
  `tests/test_methods_registry.py`, `tests/test_error_computation.py`,
  `tests/test_scipy_agreement.py`.

**Interfaces:**
- Produces:
  - `MethodClass.rescale_error: bool`;
  - `MethodClass.estimate_exponent: float`;
  - `_RK_integral(h, y, tableau_b, y0, *, deviation: bool = False)`,
    returning `(integral, rows)` or, with `deviation=True`,
    `(integral, rows, deviation_rows)`;
  - `_rescale_error(error: Tensor, deviation: Tensor) -> Tensor`, which
    applies Eq. (1) elementwise and keeps the sign.

- [ ] **Step 1: Failing tests**
  - `test_rescale_error_formula`: the QUADPACK formula for ρ = 1e-9, 1e-5
    and 1e-2; 0 → 0; R = 0 → unchanged; a negative error keeps its sign;
    NaN → NaN.
  - `test_rk_integral_deviation_rows`: equals
    `h * (b.abs() * (y - mean).abs()).sum(1)` within 1 ulp, and the integral
    is bit for bit the same with and without `deviation`, for N = 0, 1 and
    blocks.
  - `test_gk21_error_matches_scipy`: for 20 random float64 subintervals of
    `exp` and of `|cos(3t)|`, PadaQuad's one-subinterval
    `mesh_quadrature_errors` equals the `err` of
    `scipy.integrate._quad_vec._quadrature_gk21` to rtol 1e-12, where that
    `err` is above its `round_err`.
  - `test_rescale_flags`: every `gk*` method has `rescale_error` True and
    every other method False; `estimate_exponent` is `1.5 k - 1` and `k`.
  - `test_gradient_unchanged_by_rescaling`: `take_gradient=True` with a
    learnable `exp(theta t)` on a fixed mesh gives the same `theta.grad` bit
    for bit with `rescale_error` forced False and True (monkeypatch the
    method copy).
- [ ] **Step 2:** Run them; expect FAIL.
- [ ] **Step 3:** Implement, following design items 1, 2 and 4.
- [ ] **Step 4:** Run the new tests; expect PASS. Run the whole suite.
  - Expected new failures: snapshots, convergence-rate slopes, warning
    numbers, adaptivity counts.
  - List them for the user. Regenerate snapshots only after the user agrees
    (`TPD_REGENERATE_SNAPSHOTS=1`).
- [ ] **Step 5: Commit.**

### Task 2: The four-piece split from the plain ratio; the `power_law` exponent

**Files:**
- `padaquad/results.py` (`MethodOutput.plain_errors`);
- `padaquad/quadrature/base.py`:
  - `_calculate_integral` (fills `plain_errors`);
  - the loop's Step 4–5 (the plain ratio when `split_rule="accelerate"`);
  - `:3211` (`power_law` uses `estimate_exponent`);
  - the docstrings at `base.py:328, 360, 901, 2236, 3175`;
- `tests/test_split_statistics.py`, `tests/test_prune_and_optimal.py`,
  `tests/test_adaptive_steps.py`.

**Interfaces:**
- Consumes: Task 1's `_rescale_error`, `rescale_error` and
  `estimate_exponent`.
- Produces: `MethodOutput.plain_errors: Tensor` [N, D], equal to
  `mesh_quadrature_errors` when the method does not rescale.

- [ ] **Step 1: Failing tests**
  - `test_four_piece_split_uses_the_plain_ratio`: gk21, accelerate, one
    batch, with a spy on `_adaptively_increase_mesh`. The `error_ratios` it
    receives equal the plain `|K-G| / tol` of the batch (recomputed from
    `plain_errors`), not the rescaled ratios, while its `keep_mask` comes
    from the rescaled ratios.
  - `test_accelerate_points_with_rescaling`: sin(2e4 t), gk21, `atol=1e-11`,
    seeds 0–4. `split_rule="accelerate"` evaluates fewer points and needs
    fewer passes than `"halve"`, as today's
    `test_split_statistics.py` test asserts without rescaling.
  - `test_power_law_cut_uses_estimate_exponent`: `_merge_inputs` with
    `merge_rule="power_law"` returns `remove_cut / 2**(1.5*21 - 1 - 1)` for
    gk21 and `remove_cut / 2**(k - 1)` for dopri5.
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement design item 6.
  - The four-piece threshold stays `2**self.method.error_exponent`.
  - `power_law` uses `estimate_exponent`.
  - Write the derivation of section 1 into `estimate_exponent`'s docstring,
    marked as PadaQuad's own.
- [ ] **Step 4:** Run `tests/test_split_statistics.py`,
  `tests/test_max_adaptive_splits.py` and `tests/test_adaptive_steps.py`.
  - Expected: the existing accelerate tests pass.
  - Report any failure to the user before changing a test.
- [ ] **Step 5: Commit.**

### Task 3: Merge prediction with the same estimator

**Files:** `padaquad/quadrature/base.py`: `_merged_pair_weights`,
`_cached_merged_pair_weights`, `_predict_merged_errors`;
`tests/test_prune_and_optimal.py`.

**Interfaces:**
- Consumes: `_rescale_error`, and `_RK_integral(..., deviation=True)` or the
  method's weights directly.
- Produces: `_merged_pair_weights(rho)`, returning `[R, 2, C, C]`
  interpolation matrices when `self.method.rescale_error`, else today's
  `[R, 2, 2, C]`.

- [ ] **Step 1: Failing tests**
  - `test_predicted_merge_uses_the_rescaled_estimate`: for gk21 pairs of
    `|cos(3t + 0.7)|` with equal widths, `_predict_merged_errors` equals
    `max(|E_rescaled|, |Q_hat - Q_l - Q_r|)` computed by hand. Evaluate $f$
    at the merged nodes only to build the expected $\hat y$ when $f$ is a
    polynomial of degree ≤ 20, where interpolation is exact. Tolerance 1e-12.
  - `test_warm_start_fixed_point_with_rescaling`: the corner integrand,
    gk21, float64, `atol=1e-8`. Five calls from `state=` evaluate no
    subinterval twice after the second call, and the state's mesh does not
    change after the third.
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement design item 7. Methods without `rescale_error`
  keep today's path, bit for bit (`test_prune_and_optimal.py` existing tests
  unchanged).
- [ ] **Step 4:** Run `tests/test_prune_and_optimal.py` and the snapshot
  test.
  - Time `_get_optimal_mesh` on `spectrum` and `chirp`, before and after,
    on a compute node.
  - Add the numbers to `predicted-merge-cost.md`.
- [ ] **Step 5: Commit.**

### Task 4: Documentation

- [ ] **Step 1:** `docs/user_guide/error_control.md`.
  - Write the estimate as Eq. (1), with $R$ defined, the break-even
    $\rho = 1.25\times10^{-7}$, and the exponent derivation (marked as
    PadaQuad's).
  - Cite Gonnet Eq. (26) and Table 3, and replace "QUADPACK also rescales
    its error estimate, which PadaQuad does not".
  - The sentence "the error estimate ... is usually much larger than the
    error" now holds more strongly; re-check it against
    `examples/verification/integral_accuracy.py`.
- [ ] **Step 2:** `docs/user_guide/methods.md` and the methods table
  (`docs/_ext/methods_table.py`, generated): a column or note "rescaled
  estimate (QUADPACK)", from `MethodClass.rescale_error`.
- [ ] **Step 3:** Update `docs/references.bib`:
  - `gonnet2012` `checked`: Eq. (26), Sec. 2.4, Table 3 and Sec. 5.1–5.3,
    arXiv v2 HTML;
  - `quadpack_netlib`: `dqk15.f` and `dqk31.f` rescaling lines;
  - `scipy_quadvec`: v1.18.1 lines.
- [ ] **Step 4:** `accuracy-accidental-acceptance.md`: mark option 6 as
  implemented, with Task 0's numbers. Update `CLAUDE.md` in three places:
  - Method portfolio: `rescale_error`, `estimate_exponent`;
  - Error computation modes;
  - the test table rows touched.
- [ ] **Step 5:** `CHANGELOG.md` and `docs/release_notes.md`: the behavior
  change, and that results of the Gauss-Kronrod methods differ from 2.1.0.
  Version 2.2.0 in `pyproject.toml` (with the user's approval).
- [ ] **Step 6:** Run Sphinx `-W`, the linkcheck, numpydoc, mypy and
  `tests/test_docs_*.py`. Commit.

### Task 5: Verification

- [ ] **Step 1:** Run the full suite on a compute node, CPU and GPU
  (`salloc`, project memory).
- [ ] **Step 2:** Run `examples/verification/integral_accuracy.py` and the
  gallery scripts (`tests/test_examples_run.py`).
- [ ] **Step 3:** Re-run the popcornn reproducer and its 10-mesh sweep.
  Expected: mesh 3's loss error at or below 3.1e-7 relative.
- [ ] **Step 4:** Ask the user whether to re-run the performance benchmark
  (`examples/speed_test/run_benchmark.sh`, an 80 GB A100 node). The page's
  numbers are from 2.1.0 and will no longer match. "What the results show"
  is rewritten by hand.

## 5. Measurements (Task 0 writes here)

## 6. Confidence

- **Sure:**
  - the formula and its QUADPACK/SciPy sources (dqk21.f checked earlier for
    the bib; SciPy 1.17.1 read locally);
  - Gonnet's Table 3 rows quoted above (arXiv v2 HTML, read through a fetch
    agent with verbatim quotes);
  - the measured numbers of section 2 for the cases listed.
- **Unsure:**
  - the cost and gain on cases not yet measured (Task 0);
  - how often option 2's four-piece split costs more points than halving
    (Task 0 counts it);
  - the merge prediction's extra time;
  - whether the published ACM version's Table 3 equals arXiv v2.
- **My reasoning, not from a source:**
  - the scaling exponent $3k/2 - 1$;
  - that the merge prediction must use the same estimator to avoid
    merge-then-split cycles;
  - the per-component choice;
  - the risk of design item 5.
