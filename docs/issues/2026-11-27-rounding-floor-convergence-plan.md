# Report convergence against the requested tolerance, not the rounding floor — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

Status: plan, not started (2026-11-27, PadaQuad 2.1.0, `aa4c728`). The
user's decisions (2026-11-28) on section 3:

1. `converged=False` plus the warning, no new field.
2. Yes: Task 2 is in.
3. QUADPACK's rescaling goes to its own plan,
   `docs/issues/2026-11-28-quadpack-error-rescaling-plan.md`. This plan is
   carried out first; the two touch the same error-ratio code.
4. Keep 50 ε.

**Goal:** `converged=True` should mean that the requested `atol`/`rtol` was
met. When the rounding floor accepts a subinterval, or the tolerance is below
what the dtype can resolve, the call should report `converged=False`, and the
warning should name that cause.

**Architecture:** The loop's accept rule stays exactly as it is, so the
integral, the mesh, `state.mesh` and the calls of `f` are bit for bit
unchanged. Only the final check (`integrate`, `quadrature/base.py:1746-1775`)
changes: it judges every recorded subinterval a second time without the floor.
A subinterval that fails without the floor but passes with it is
*floor-limited*. It makes the call not converged, and `_warn_not_converged`
gives it its own remedy.

**Tech stack:** PyTorch, pytest (`tests/test_split_statistics.py`), Sphinx
docs.

**Spec:** sections 1–3 of this file. The trigger was popcornn's brief
`FLOAT32_ROUNDING_FLOOR_BRIEF.md` (popcornn branch `onging_tests`).

---

## 1. Findings

Statements marked *measured* were run in this session (scripts listed in
section 6). Statements marked *read* come from reading the code.

### 1.1 Three different mechanisms, only one of them float32-specific

1. **The rounding floor overrides a resolvable error estimate (float32; the
   popcornn case).** A subinterval is accepted when
   $|e_k| < \max(\text{tol}, 50\varepsilon|s_k|)$ (`_error_ratios_norm`,
   `base.py:4324`; user guide Eq. `error-ratio`). In float32,
   $50\varepsilon = 6.0\times10^{-6}$.
   - In the popcornn case, the panel [0.35337, 0.49054] has
     $|K-G| = 4.08\times10^{-5}$, which is 41 times the requested tolerance of
     $10^{-6}$ and below its floor of $5.65\times10^{-5}$, so the panel is
     accepted.
   - Its true error is $5.78\times10^{-4}$, and the call reports
     `converged=True` (*measured*: the brief's reproducer gives the same
     numbers on 2.1.0).
2. **The error estimate of a subinterval holding a corner is too small by
   chance (any dtype).** $|K-G|$ can be accidentally small near a
   discontinuity ({cite:p}`gonnet2012`, Sec. 2.5).
   - A synthetic $|100\pi\cos(\pi t+\varphi)|$ was integrated with gk21 at
     `rtol=0` (12 corner positions × 10 seeds; *measured*):
     - At `atol=1e-6` in float64, the error is above `atol` in 19 of 120 runs,
       up to 30× `atol`, all with `converged=True`.
     - In one interior-corner panel the estimate is 37× below the true error,
       and in another 87× (float32, `atol=1e-3`).
   - The rounding floor plays no part in these runs: removing it changes
     nothing (*measured*).
   - This is the open issue `docs/issues/accuracy-accidental-acceptance.md`.
3. **A corner in the gap between a subinterval's end and its outermost node
   (any dtype; popcornn #104).**
   - The worst synthetic run (float64, `atol=1e-9`) is 7,234× over `atol`. Its
     corner sits at fraction 0.99847 of its panel, beyond the outermost node
     (0.99783), so no estimate built from the nodes can see it.
   - The remedy is a mesh point at the corner (`mesh=`, which PadaQuad already
     supports).

The cases also differ in what the integral can deliver at all:

- **The popcornn loss.** popcornn asked for `loss_atol=1e-6` with
  $L = 131.3$, which is $7.6\times10^{-9}$ relative. That is below float32's
  $\varepsilon = 1.2\times10^{-7}$: no float32 computation can deliver it.
  PadaQuad returned $4.3\times10^{-6}$ relative (36 ε) and said converged.
- **The other nine popcornn meshes.** With the same settings they reach
  ≤ 3.1e-7 relative, and so does mesh 3 once the floor is removed
  (*measured*).

### 1.2 The floor is not a measurement of rounding

The user guide says "rounding alone makes an error of about this size"
(`docs/user_guide/error_control.md:23`). Measured on 20,000 random subintervals
per row (float32 nodes, values and sums, against float64; *measured*):

| Integrand | Rounding noise of $K-G$, in units of $\varepsilon\lvert K\rvert$ |
|---|---|
| exp(t), sin(3t)+1.1 (h = 1e-1 to 1e-5) | median 0.12–0.15, max 0.74 |
| \|100π cos(πt+0.7)\| (values near 0 at its zero) | median 0.2, 99 % ≤ 5.2, max 679 |
| sin(2e4 t²) (large argument) | median 250–6,400, max 3×10⁸ |

So for integrands computed to full precision the floor is about 70× above the
real noise, and it accepts estimates that still carry information, as in the
popcornn panel (36 ε|K|). For ill-conditioned integrands it is far below the
noise and does not protect against splitting forever. No fixed multiple of
ε|K| fits every integrand. The 50 is QUADPACK's (`dqk21.f`, and `qk21.f` in
single precision with `r1mach(4)`).

### 1.3 What QUADPACK and SciPy do differently

| | Floor applied to | Effect | Status reported when rounding limits |
|---|---|---|---|
| QUADPACK `dqk21` + `dqage`/`dqagse` | the error estimate: `abserr = max(50 epmach resabs, abserr)` | the reported error is never below the floor | `ier=6` refuses `epsabs <= 0` with `epsrel < max(50 epmach, 0.5d-28)`; `ier=2` "roundoff error detected" when bisection stops reducing the error (counters `iroff1`, `iroff2`) |
| SciPy `quad_vec` (floor: v1.18.1 lines 536–543, per the bib; status: v1.17.1 lines 420–425, read locally) | the error estimate, with float64 `sys.float_info.epsilon` whatever the input dtype | the same | `status=2` "Target precision could not be reached due to rounding error", `success=False` |
| PadaQuad 2.1.0 | the tolerance | the reported error can be below the floor, but the tolerance silently becomes the floor | `converged=True` |

Both libraries stop refining at rounding level, as PadaQuad does, but they
tell the user. The fix below keeps PadaQuad's stopping rule (which saves
evaluations of `f`, a user rule) and adds the reporting.

QUADPACK and SciPy also rescale the estimate,
$\text{resasc}\cdot\min\bigl(1, (200|K-G|/\text{resasc})^{1.5}\bigr)$
({cite:p}`gonnet2012`, Eq. (26)). That addresses mechanism 2, not this plan's
mechanism (Decision 3).

## 2. The change (revised after the adversarial review of 2026-11-28; section 7 lists what changed)

### 2.1 Three rules

1. **What counts as failing.** In the final check, a recorded subinterval
   *fails* when it does not meet the requested tolerance on its own, without
   the rounding floor.
   - The floor is replaced by the dtype's smallest positive normal number
     (`torch.finfo(dtype).tiny`), not by 0. Then a zero tolerance divides by
     `tiny`, never by 0:
     - an error estimate of exactly 0 meets every tolerance, including 0;
     - any other error estimate fails a zero tolerance.
   - A subinterval is *non-finite* only when its error estimate, or the
     tolerance (through a NaN or Inf integral), is NaN or Inf.
   - Otherwise the rule is the loop's own: the norm family fails at error
     ratio ≥ 1, `"failure_fraction"` fails at a failure fraction above
     `mesh_failure_tolerance`.
   - `converged` is False when any subinterval fails or is non-finite.
   - The same rule also fixes a bug on `main`. With
     `error_norm="failure_fraction"`, `atol=0`, `rtol>0` and an output
     component that is identically 0, every subinterval was reported
     "non-finite" (0/0), and the warning summed NaN.
2. **Why each failing subinterval was accepted**, read off the loop's own
   rule (the floored check):
   - *Floor-limited:* fails rule 1 but passes the floored check. The loop
     accepted it because the floor raised its tolerance.
   - *Too narrow to halve*, *at the split cap*, *refinable*: fails the
     floored check too. These are today's three categories, computed exactly
     as today, so the existing warnings that name narrow subintervals keep
     their text.
   - The categories do not overlap.
3. **Below resolution (Task 2).** The call is also not converged when the
   requested tolerance is below the unit roundoff of the integral,
   $u\,|I|$ with $u = \varepsilon/2$.
   - **Why u.** It is the largest relative error of a correctly rounded
     number, so no computation in that dtype can promise less.
   - **Norm family:** below resolution when
     `max(atol, rtol * R(|I|)) < R(u * |I|)`.
   - **`"failure_fraction"`:** component d is below resolution when
     `atol + rtol |I_d| < u |I_d|`. The call is flagged when the fraction of
     such components exceeds `mesh_failure_tolerance` (plus `8 eps`, as in the
     accept rule).
   - **What is judged:** |I| is `record["integral"]`, the integral of f
     without `y0`, as the tolerance of rule 1 already is
     (`test_y0_does_not_loosen_the_converged_tolerance`). In cumulative mode
     it is the final integral, which equals the last running sum.
   - **Checked numbers:**
     - float32 `exp` at `rtol=1e-7`: the error is 4.8e-8 relative, and
       $1.7\times10^{-7} > u|I| = 1.0\times10^{-7}$, so it is not flagged.
     - popcornn: $10^{-6} < u|I| = 7.8\times10^{-6}$, so it is flagged.
     - abs-cos case: $10^{-6} < 1.2\times10^{-5}$, so it is flagged.

### 2.2 What does not change

- The loop's accept rule, the re-check (Step 4b), Step 7, `error_ratios` in
  the result, and `_get_optimal_mesh`.
- So `state.mesh` does not split a floor-limited subinterval, and a later
  call from the state spends no evaluations on it.
- Nothing inside PadaQuad reads `converged` (checked by the review).

### 2.3 What users will see change (all `converged` and the warning only)

- **float32 calls whose tolerance is below the rounding floor:** the
  popcornn case.
- **float64 calls with `atol=0`:**
  - when the integral, or a running sum in cumulative mode, is near 0. The
    review measured `sin(2πt)`, absolute mode, `atol=0, rtol=1e-8`;
    `cos(2πt)`, cumulative mode; and `"failure_fraction"` with an odd
    component. In each, `rtol * |I|` is about 1e-25 and cannot be met.
  - Only `atol` helps there, and the warning says so.
- **Calls with `atol=rtol=0`:** stay not converged, as today. The warning's
  counts change.
- **Calls that cannot be fixed by calling again.** A call that fails only
  through the floor, or rule 3, gives the same result when called again
  with `state=`. The troubleshooting page says so. This matters to code that
  loops until `converged`, such as popcornn.
- **`converged` is about error estimates, not true errors.** A call can be
  exact and still not converged. The review saw `abs-cos` return exactly
  200.0 in two seeds. The docs say this.

### 2.4 Known limits (stated in the docs)

- **Sign-changing integrands.** The final sum rounds at about
  $\varepsilon\sum_k|s_k|$, more than $u|I|$, so rule 3 can miss such a
  request. Rule 1 usually catches it, because the floor accepted those
  subintervals.
- **A large `y0` in float32** can make the returned `y0 + ∫f` coarser than
  `atol`, while ∫f met it. `converged` judges ∫f.

## 3. Decisions (made by the user on 2026-11-28)

1. `converged=False` plus the warning; no new result field.
2. Rule 3 is in (Task 2).
3. QUADPACK's rescaling is a separate plan
   (`2026-11-28-quadpack-error-rescaling-plan.md`).
4. The 50 ε multiplier stays.

## Global constraints

- **Bit for bit unchanged:** the integral, `mesh_quadratures`,
  `mesh_quadrature_errors`, `h`, nodes, values, `error_ratios`, `state.mesh`,
  and the number and arguments of calls of `f`, in every mode. Task 4,
  Step 1 checks this against `$SCRATCH/padaquad_floor/baseline`, a
  `git archive main`.
- **No extra read of the device** on the converged path. The new masks and
  rule 3 join the single `.tolist()` at `base.py:1753`. Reads inside
  `_warn_not_converged` are allowed; it already makes several.
- mypy clean, numpydoc clean, vocabulary test ("subinterval" in docstrings
  and pages), Sphinx `-W`.
- Every claim about QUADPACK or SciPy added to the docs must be backed by a
  `docs/references.bib` `checked` field. Open `dqage.f` (`iroff1`, `iroff2`,
  `ier=2`, `ier=6`) and quad_vec v1.18.1 (its `ROUNDING_ERROR` lines) before
  citing them; until then the docs cite only what is already checked.

## Review focus

1. **Zero tolerances** (`atol=rtol=0`): not converged; non-finite only for
   real NaN or Inf; narrow subintervals named as today. Task 1 tests.
2. **An output component that is identically 0** with `"failure_fraction"`,
   `atol=0`: converged when the other components converge; no "non-finite"
   and no NaN in the warning. Task 1 test.
3. **float64 `sin(2πt)`, `atol=0, rtol=1e-8`:** not converged, floor-limited,
   with a remedy that offers `atol` but not `rtol`. Task 1 test.
4. **Rule 3 when no subinterval fails:** a message of its own, not
   "0 of N … nan". Task 2 test.
5. **Cumulative mode with a NaN component together with floor-limited
   subintervals:** both remedies named. Task 1 test.

---

### Task 1: Rules 1 and 2

**Files:**
- Modify `padaquad/quadrature/base.py`:
  - `_record_error_check` (1867): add the keyword `use_floor: bool = True`;
  - `_compute_error_ratios` (4110): the `mesh_quadratures=None` branch;
  - `_reduced_errors` (4205) and `_error_ratios_failure_fraction` (4330):
    take the floor instead of `mesh_quadratures`;
  - the loop's call of `_reduced_errors` (1414) and `_get_optimal_mesh`'s
    (3629);
  - the final check (1746–1775);
  - `_warn_not_converged` (1918).
- Tests:
  - `tests/test_split_statistics.py` (new tests; update the oracle of
    `test_converged_matches_a_hand_computed_tolerance_check`, lines 280–320,
    to rule 1);
  - `tests/test_error_masks.py:571` and
    `tests/test_recheck_accepted_panels.py:296` (pass `_round_floor(q)` to
    `_reduced_errors`).

**Interfaces:**
- `_reduced_errors(mesh_quadrature_errors, floor)` returns `[N, 2]` as
  today, with `floor` the [N, D] floor.
- `_error_ratios_failure_fraction(abs_err, floor, cum, integral, pair_errors)`
  uses the floor it is given.
- `_compute_error_ratios`:
  `floor = self._round_floor(mesh_quadratures)` when given, else
  `torch.full_like(mesh_quadrature_errors, torch.finfo(self.dtype).tiny)`.
  The `None` branch then means "no rounding floor, and no division by 0".
  Its docstring and the cumulative-mode requirement stay as they are.
- `_record_error_check(record, cum, integral, *, use_floor=True)`. With
  `use_floor=False`:
  - in cumulative mode with `cum=None`, it first computes `cum` from the
    sorted `mesh_quadratures`;
  - it passes `mesh_quadratures=None`;
  - for the norm family it passes `reduced_errors` with column 1 replaced
    by `tiny`, so no [N, D] array is reduced again.
- `_warn_not_converged(..., floor_limited: Tensor, floor_needed: Tensor)`:
  - `floor_limited` is the [N] mask of rule 2;
  - `floor_needed` is the smallest `atol` that would meet the tolerance on
    every floor-limited subinterval, a 0-d tensor:
    - norm family: the maximum over them of `record["reduced_errors"][:, 1]`,
      read before the `pop`;
    - `"failure_fraction"`: the maximum over them, and over components, of
      `_round_floor(mesh_quadratures)`.

- [ ] **Step 1: Write the failing tests** in `tests/test_split_statistics.py`.
  Reuse `_warning_messages`, `_warning_of` and `adaptive_quadrature`. Use
  `MESH4 = torch.linspace(0.0, 1.0, 5)[:, None]`.
  - `test_floor_limited_subinterval_is_not_converged`. Parametrize
    `take_gradient` [False, True] × `error_norm` ["2", "failure_fraction"] ×
    `absolute` [True, False].
    - Setup: float32, gk21, `atol=1e-12`, `rtol=0`,
      `f = lambda t: torch.exp(theta * t)` with `theta` requiring grad,
      `mesh=MESH4`.
    - Assert the precondition: some subinterval has
      `atol <= |e| < 50 eps |s|`. The review checked it in all 8 cases.
    - Assert `converged is False`, `len(out.h) == 4`, and a warning
      containing "rounding floor" and "float64".
  - `test_float64_reachable_tolerance_unchanged`: float64 `exp`,
    `atol=1e-15`, `MESH4`, gives `converged is True`.
  - `test_zero_tolerance_is_not_converged_and_finite`: float64, gk21,
    `atol=rtol=0`, `torch.exp` on `MESH4`. Assert `converged is False` and a
    warning with "rounding floor" but not "non-finite error ratio (a NaN/Inf
    error estimate or tolerance): " followed by a nonzero count. Match on
    "error ratio (a NaN/Inf error estimate or tolerance): 0".
  - `test_zero_component_failure_fraction_converges`: float64,
    `error_norm="failure_fraction"`, `atol=0`, `rtol=1e-8`,
    `f = [exp(t), 0 * t]`, fresh mesh, seed 0. Assert `converged is True`
    and no warning. It fails on `main`.
  - `test_atol_zero_integral_near_zero_names_atol`: float64,
    `f = sin(2π t)`, `atol=0`, `rtol=1e-8`, gk21, seed 0. Assert
    `converged is False`, and a warning containing "atol to at least" and
    not "rtol to at least".
  - `test_floor_limited_and_nonfinite_both_named`: float32,
    `error_norm="failure_fraction"`, `use_absolute_error_ratio=False`,
    `runtime_checks=False`, `atol=1e-12`, `rtol=0`,
    `f = torch.cat([exp(t), where(t > 0.9, nan, exp(t))], -1)`, `MESH4`.
    Assert `converged is False`, "rounding floor" in the message and
    "refining cannot remove it" in the message (the non-finite remedy).
  - `test_corner_float32_floor_limited_seeds`: float32,
    `f = abs(100π cos(πt + 0.7))`, `atol=1e-6`, `rtol=0`, seeds 0–9.
    - Collect the seeds whose result has a floor-limited subinterval.
    - Assert there is at least one; the review measured 7 of 10.
    - Assert each of them is `converged is False`.
- [ ] **Step 2: Run them.** Expect FAIL, except
  `test_float64_reachable_tolerance_unchanged`.
- [ ] **Step 3: Implement** the interfaces above and rules 1 and 2 in the
  final check:

```python
# integrate(), final check; reduced_errors is popped only after this block
_, fails_floor, _ = self._record_error_check(record, None, I)
final_ratios, fails_req, nonfinite = self._record_error_check(record, None, I, use_floor=False)
final_fails = fails_req | nonfinite
floor_limited = fails_req & ~fails_floor & ~nonfinite
```

  - `_warn_not_converged` computes `narrow`, `capped` and `refinable` from
    `fails_floor & ~nonfinite` (today's `finite_fails`). Pass `fails_floor`
    in, or pass `floor_limited` and use `finite_fails & ~floor_limited`; both
    give the same set.
  - Add the remedy for `floor_limited.any()`, worded as: "for the {n}
    failing subintervals whose error estimate is below {dtype}'s rounding
    floor (50·eps·|contribution|) but above the tolerance, PadaQuad stops
    refining at that floor and calling again from the state does not help:
    loosen atol to at least {floor_needed:.3g}". Then:
    - add " or rtol to at least {floor_needed / R(|I|):.3g}" only in absolute
      mode, and only when that number is below 1 (else rtol cannot help);
    - add ", or integrate in float64" in float32.
  - Detach the integral at the start of `_warn_not_converged` (review
    critique 11).
  - Update the docstrings:
    - `_record_error_check`: the one definition, with and without the floor;
    - `_round_floor`: a stopping rule, which `converged` does not use;
    - `_error_ratios_norm`: the floor paragraph;
    - `_compute_error_ratios`: the `None` branch.
- [ ] **Step 4: Run the new tests;** expect PASS. Then run
  `test_split_statistics.py`, `test_bug_regressions.py`,
  `test_error_masks.py`, `test_recheck_accepted_panels.py` and
  `test_error_computation.py`.
  - Expected to change, by the review's run:
    - the zero-tolerance tests of `test_split_statistics.py`
      (`test_warning_names_subintervals_too_narrow_to_halve`,
      `test_warning_lists_both_kinds`);
    - `test_bug_regressions.py::test_subinterval_too_narrow_to_halve_ends_the_call`,
      8 cases. These should now pass unchanged under rule 2; any whose
      message assertion still fails is fixed only in the counts it matches,
      not in what it checks.
  - Any other failure: stop and report it to the user before editing it.
- [ ] **Step 5: Commit.** Message: "Judge converged against the requested
  tolerance, not the rounding floor".

### Task 2: Rule 3, a tolerance below the integral's resolution

**Files:** the final check and `_warn_not_converged` (new keyword
`below_resolution: bool`, and the numbers it prints);
`tests/test_split_statistics.py`.

- [ ] **Step 1: Failing tests**
  - `test_tolerance_below_resolution_is_not_converged`: float32,
    `f = abs(100π cos(πt + 0.7))`, gk21, `atol=1e-6`, `rtol=0`, `MESH4`.
    Assert `converged is False`. Assert the message names the resolution and
    contains "atol to at least". Assert it contains no "nan" and no
    "0 of".
  - `test_float32_rtol_above_unit_roundoff_converges`: float32 `exp`,
    `atol=0`, `rtol=1e-7`, `MESH4`. Assert `converged is True` (error
    4.8e-8 relative; rtol is above u = 6.0e-8).
  - `test_float32_rtol_below_unit_roundoff_is_not_converged`: the same with
    `rtol=5e-8`. Assert `converged is False`.
  - `test_failure_fraction_resolution_respects_mesh_failure_tolerance`:
    float32, `"failure_fraction"`, `mesh_failure_tolerance=0.5`,
    `f = [1e3 + 0*t, exp(t)]`, `atol=1e-5`, `rtol=0`, `MESH4`.
    - Component 0 is below resolution ($10^{-5} < u \cdot 1000 = 6\times10^{-5}$)
      and component 1 is not: half the components, which is not above 0.5.
    - Assert `converged is True`. With `mesh_failure_tolerance=0`, assert
      `converged is False`.
- [ ] **Step 2: Run them;** expect FAIL, except the first converges test.
- [ ] **Step 3: Implement** rule 3 in the final check, inside the same
  `.tolist()`.
  - The warning:
    - With `below_resolution` and no failing subinterval, a message of its
      own: "The integral did not converge: the requested tolerance
      (atol=…, rtol=…) is below the resolution of {dtype} for |integral| =
      {R(|I|):.6g} (unit roundoff × |integral| = {R(u|I|):.3g}). Loosen
      atol to at least {R(u|I|):.3g}" + (" or rtol to at least {u:.3g}") +
      (", or integrate in float64" in float32) + ".".
    - With both, that sentence followed by today's message.
    - For `"failure_fraction"`, print the largest component's numbers.
- [ ] **Step 4: Run** the new tests and the Task 1, Step 4 files. Handle any
  new failure the same way.
- [ ] **Step 5: Commit.**

### Task 3: Documentation

- [ ] **Step 1: `docs/user_guide/error_control.md`.**
  - Lines 23–33: replace "rounding alone makes an error of about this size"
    with what section 1.2 shows. The floor is QUADPACK's fixed 50 ε
    {cite:p}`quadpack_netlib`, a rule for when to stop refining, not a
    measurement. It can be far above an integrand's real rounding error, or
    far below it.
  - Say that `converged` judges the requested tolerance without the floor,
    and that it also requires the tolerance to be at least the unit roundoff
    times |integral|.
  - Lines 216–220: add the rounding floor to what stops refinement.
- [ ] **Step 2: `docs/glossary.md:77-80`.** Make the "rounding floor" entry
  say the same.
- [ ] **Step 3: `docs/user_guide/troubleshooting.md`** (`ug-convergence`).
  Add two causes:
  - "The tolerance is below the rounding level of the dtype" (floor-limited
    subintervals);
  - "The tolerance is below the resolution of the integral" (rule 3).

  For each, give the remedies and say that calling again with `state=` does
  not help. Add that with `atol=0` and an integral near 0, only `atol` helps.
  Add that `converged` is about error estimates, and that an exact result
  can still be not converged.
- [ ] **Step 4: Results and README.** In `padaquad/results.py`, the
  `converged` field means "meets the requested tolerance", with a link to
  `ug-convergence`. In `README.md:330-336`, add the rounding floor to what
  stops refinement.
- [ ] **Step 5: `docs/issues/accuracy-accidental-acceptance.md`.** Add
  "Corners (2026-11-27)" with the synthetic numbers of section 1.1, and
  option 6, which points to the rescaling plan.
- [ ] **Step 6: `CHANGELOG.md`.** Add "Changed: `converged` …" with
  section 2.3's list, and "Fixed: `failure_fraction` with an identically
  zero output component and `atol=0` reported non-finite subintervals".
  Then `docs/release_notes.md` if it mirrors the changelog.
- [ ] **Step 7: `CLAUDE.md`.** Update:
  - Core algorithm, step 3 (the final check);
  - "Error computation modes", the floor sentence and "so in absolute mode
    the three cannot disagree", which now needs "with the floor";
  - the `test_split_statistics.py` row.
- [ ] **Step 8: Check.** Run Sphinx `-W`, `tests/test_docs_vocabulary.py`,
  `numpydoc lint` and `mypy padaquad/`. Commit.

### Task 4: Verification

- [ ] **Step 1: Bit identity.** Write `$SCRATCH/padaquad_floor/bitgrid.py`,
  run from the baseline directory and from the branch. Import order:
  running from `$SCRATCH/padaquad_floor/baseline` imports the baseline;
  `PYTHONPATH` does not override the editable install.
  - The grid is the cross product of:
    - methods gk21, cc17, dopri5, and `interpolatory3_variable`;
    - float32 and float64;
    - absolute and cumulative mode;
    - `error_norm` "2" and "failure_fraction";
    - `take_gradient` both;
    - `atol` 0, 1e-12 and 1e-6;
    - integrands `exp`, `kink` and `sin(2πt)`;
    - seeds 0–1.
  - Compare, bit for bit: integral, `mesh_quadratures`,
    `mesh_quadrature_errors`, `error_ratios`, `h`, `state.mesh`, the count of
    points `f` was called with, and gradients.
  - List every cell whose `converged` changed.
  - Expected: no tensor differs. `converged` changes only in cells with a
    floor-limited subinterval or below resolution.
- [ ] **Step 2: Full suite** on a compute node (`salloc`, 30 minutes,
  `$SCRATCH` paths; project memory). Run CPU and GPU, branch and baseline.
  Expected: the only differences from the baseline are the tests named in
  Task 1, Step 4 and Task 2, Step 4.
- [ ] **Step 3: The popcornn reproducer** (brief section 5).
  - Expected: the same integrals as before.
  - float32 at `loss_atol=1e-6` and at `1e-10`: the loss solver is not
    converged, with the rounding-floor remedy and the resolution sentence.
  - float64: unchanged.
- [ ] **Step 4: Tell the user what changes for popcornn.** Its float32 runs
  at `loss_atol=1e-6` will now warn. Its options are a feasible tolerance
  (relative ≥ 50 ε ≈ 6e-6 in float32), a float64 loss solver, or `mesh=`
  points at turning points.

## 4. Out of scope

- Mechanism 2 (the rescaling plan) and mechanism 3 (popcornn #104).
- The test per subinterval: the total error can reach the number of
  subintervals × `atol`. Example: float64 `chirp` at `atol=1e-5`, 522
  subintervals, error 2.4e-3 (*measured*). This is documented in
  `docs/performance.md` and `error_control.md`.
- Changing the floor's multiplier (decision 4).

## 5. Confidence

- **Sure (measured or read):**
  - the brief's numbers reproduce on 2.1.0;
  - the floor accepted the popcornn panel;
  - removing it, or rescaling, fixes mesh 3;
  - section 1.2's noise numbers;
  - the review's prototype results: the zero-tolerance hole, the u
    threshold, the test preconditions, and the float64 `atol=0` changes.
- **Unsure:**
  - whether the 8 `test_subinterval_too_narrow_to_halve_ends_the_call`
    cases pass unchanged under rule 2 (Task 1, Step 4 finds out);
  - QUADPACK's `dqage.f` details, which are not cited until they are
    opened (Global constraints).
- **My reasoning, not from a source:**
  - reporting rather than refining;
  - the u threshold of rule 3;
  - classifying failing subintervals by the loop's own reason.

## 6. Scratch scripts

In this session's scratchpad (deleted with the session):

- mine: `repro_popcornn.py`, `sweep_popcornn.py`, `synthetic_corner.py`,
  `classify.py`, `variants.py`, `smooth_cost.py`, `noise.py` and
  `testcases.py`;
- the reviewer's: `patch.py`, `plan_tests.py`, `nan_test.py`, `narrow.py`,
  `f64.py` and `zero.py`.

## 7. Changes from the review (2026-11-28)

| Critique | Change |
|---|---|
| 1. A zero tolerance gave `converged=True` (blocking) | Rule 1: a floor of `tiny`, not 0; non-finite only for real NaN/Inf. Tests for a zero tolerance and a zero component |
| 2. ε flagged float32 exp at rtol 1e-7 (blocking) | Rule 3 uses u = ε/2; tests on both sides of u |
| 3. Wrong set of tests expected to break | Task 1, Step 4 names them; the oracle at lines 280–320 is updated |
| 4. Narrow and floor-limited overlapped; the remedy's number; no message when nothing fails | Rule 2 classifies by the loop's reason; `floor_needed` defined; rtol offered only when it can help; rule 3's own message |
| 5. float64 changes understated | Section 2.3, a `sin(2πt)` test, CHANGELOG, troubleshooting |
| 6. The NaN test failed in absolute mode and had `...` | Cumulative mode, full body |
| 7. Rule 3 ignored `mesh_failure_tolerance` | The fraction of components is compared with it; test |
| 8. Resolution under a callable norm, sign changes, `y0` | `R(u|I|)`; section 2.4 |
| 9. Flag threaded through four signatures | Only `_record_error_check` takes `use_floor`; the floor tensor goes to the two helpers |
| 10. Glossary, README, `error_control.md:216`, CLAUDE.md, SciPy version | Task 3, Steps 1, 2, 4 and 7; section 1.3 cites the bib's version |
| 11. Warning on a tensor that requires grad | Detach in `_warn_not_converged` |
| 12. The corner test could pass vacuously | Assert at least one floor-limited seed |
