# Keep the tracked variables with `record_evaluations=False` — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `integrate(record_evaluations=False)` drops only the integrand values
`y`; the tracked variables are kept whenever `f` returns them, so popcornn can
keep its energies and dE/dt without the Jacobian rows it integrates.

**Architecture:**
- **Today:** one variable, `values_device`, says both *where* a pass's values
  and tracked variables go and *whether* they are kept (`None` drops both).
- **New:** replace it with `record_device: torch.device`, never `None`. It is
  the device of the values and tracked variables that an evaluation of a pass
  returns, and of those in every result `loss_fxn` receives:
  - `result_device` with `trade_speed_for_memory=True` (they move as soon as
    they are integrated);
  - otherwise the solver's device, where they wait for the accept-or-split
    decision before `_record_results` moves them to `result_device`.
- **What is recorded:** `record_device` does not decide it. `record_evaluations`
  (bool) alone decides whether `y` is recorded, and every tracked variable `f`
  returns is always recorded.
- **Code that already works:** the record, the merge and the result handle a
  `y` of `None` next to tracked variables (`_record_fields`, `_merge_inputs`,
  `IntegrationResult`). `_adaptively_increase_mesh` filters `y` and the tracked
  variables independently.

**Tech Stack:** PyTorch, pytest. Code level: **research-grade** (kept and shipped).

**Branch:** `select_recording` (from `main` at `aa4c728`, v2.1.0), the user's
choice. `floor_convergence` (10 commits ahead of `main`, unmerged) will need a
rebase over this or this over it.

## Decisions (made by the user, 2026-11-30)

1. **Form:** `record_evaluations` is the only switch, and it decides whether
   `y` is recorded. Every tracked variable `f` returns is always recorded; a
   caller who does not want one removes it from `f`. There is no new option and
   no new value. Declined: a third value `"tracked_variables"`, a second bool,
   two renamed bools.
2. **One device:** a single `record_device`. It never decides what is recorded
   (no `None` meaning "drop"), and there is no second device for the tracked
   variables.
3. **Scope:** tracked variables versus `y` only. Keeping a subset of `y`'s
   columns is out of scope.
4. **Behavior change:** a caller that passes `False` and returns tracked
   variables now gets them back. That costs more memory, usually a small amount.
   It goes in the CHANGELOG under "Changed"; the user decides the version and
   releases.
5. **`result_device` defaults to `None`** (the solver's device), not `"cpu"`.
   - A default that names a device is misleading when the integration device
     can be a GPU or a CPU.
   - The name `result_device` stays; this changes behavior. A GPU call that
     does not pass `result_device` now returns its per-subinterval arrays on
     the GPU. It goes in the CHANGELOG under "Changed".
   - Private methods take the device with **no default**, so that callers pass
     the one value `integrate` resolved (one source of truth). This covers
     `record_device`, and also `_record_results(result_device=None)`, whose
     default is removed.
6. **Execution:** native (in the main session). A review agent checked this
   plan first, and its findings are folded in.

## Why (from the popcornn session that wrote the request)

- With `integrate_gradient=True`, popcornn's integrand returns
  `(jac [N, n_theta], (energies [N, E], dE/dt [N]))`
  (`popcornn/tools/integrator.py:448-467`, branch `ts_region_loss`, worktree
  `/global/u2/k/khegazy/projects/chemistry/popcornn-ts`).
- Its TS search reads only `result.nodes` and `result.tracked_variables`
  (lines 633-660).
- It passes `record_evaluations = self.record_evaluations or self.track_ts`
  (line 489). So with `track_ts` on it records the Jacobian, which takes
  `P * n_theta * b` bytes, against `P * (E + 1) * b` for the tracked variables
  (P recorded nodes, b bytes per number). This has not been measured for
  popcornn.

## Global Constraints

- **Nothing in the integration changes.** The calls of `f`, the mesh, the
  integral, the error, the split counts and the state's mesh are bit for bit
  the same as today for every `trade_speed_for_memory`, `evaluation_buffer`,
  `max_batch`, `take_gradient` and device.
- **With `record_evaluations=False`:**
  - `result.y` is `None`, in the final result and in every result `loss_fxn`
    receives.
  - `result.tracked_variables` equals the `True` result's bit for bit: same
    device (`result_device`), order and shape.
  - Every result `loss_fxn` receives (per batch, and from
    `_remove_failed_record_panels`) holds the same tracked variables, on the
    same device, as with `True`.
- **The `in_place` choice stays as today in every setting**, so the memory held
  during a pass does not change, and the values are dropped as early as today.
- **No field is copied back and forth** between the solver's device and
  `result_device` (Task 1, Step 3.5).
- **Host waits on CUDA:** with `False` and `result_device` off the solver's
  device, recording reads the device once per tracked variable per batch. That
  is the same as `True` minus the read for `y`.
- **Docs vocabulary:** subinterval, never panel or step
  (`tests/test_docs_vocabulary.py`). Prose spells "PadaQuad".
- **Typing and linting:** mypy-clean with every function annotated,
  ruff-clean, and `numpydoc lint` clean on the changed files.
- **Where tests run:** on a compute node (`salloc` 30 min on m4790), in the
  `popcornn` conda env, with absolute test paths. Never on a login node or in a
  batch job's node.

## Review Focus

1. **`trade_speed_for_memory=True`, no buffer, `result_device=None`, `False`.**
   The `in_place` rule must not hold a whole pass. Results are bit-identical
   either way, so only the peak test can catch this (`test_no_record_tracked_peak`).
2. **A call of `f` that ends inside a subinterval** (the `leftover_tracked`
   path) with `y` dropped. Covered by `test_features_unchanged[tracked-*]` at
   `max_batch` 5, 6, 23 and 100. 14 is a multiple of C = 7, so it leaves no
   rows over.
3. **One block covering the whole pass** with trade on and `False` (the
   `n_block == len(step_idxs)` shortcut, now applied to each field on its own).
   Covered by `test_features_unchanged[tracked-trade_no_record-*]`.
4. **Re-check removals** with tracked variables kept and `y` dropped. The new
   `test_no_record_removal_keeps_tracked` checks them by value.
5. **The state's mesh** with `False` and tracked variables, on CUDA with
   `result_device="cpu"`, where a wrong sorting device would show
   (`test_no_record_state_mesh_is_power_law`).

---

### Task 1: One `record_device`; `record_evaluations` decides only `y`

**Files:**
- Modify: `padaquad/quadrature/base.py`:
  - `integrate`:
    - lines 956-965 (the docstring of `record_evaluations`);
    - 1056-1063 (the destination and its comment);
    - 1342, 1533 and 1683 (the calls);
    - 1717-1720 and 1787-1793 (comments).
  - `_evaluate_f_on_mesh`: line 2578 (signature), its docstring (2616-2632),
    2646-2651.
  - `_evaluate_f_on_split_nodes`:
    - line 2853 (signature);
    - the docstring, including the paragraph at 2878-2890 that restates the
      `in_place` rule;
    - the comments at 2942 and 2994-2997;
    - 3001-3004, 3096-3118 and 3135.
  - `_remove_failed_record_panels`: line 4809 (signature, docstring), 4884-4896.
  - `_sort_record`: 4714 (docstring, the `device` parameter), 4807.
- Modify: `padaquad/results.py:108-140` (the class docstring and the `y` and
  `tracked_variables` attributes).
- Modify (callers of the changed signatures):
  - `tests/test_evaluate_f_on_mesh.py`:
    - docstrings at lines 14 and 261;
    - `values_device=CPU` at lines 288, 318, 357, 402, 446, 488, 531, 574, 612
      and 642, and the dict at 706;
    - the positional calls at 745-753 and 791-799;
    - `args[-2]` at line 687 becomes `args[-3]`.
  - `tests/test_base_solver.py:485-487` (positional call).
  - `tests/test_oom_recovery.py:138`.
- Test:
  - `tests/test_trade_speed_for_memory.py`;
  - `tests/test_base_solver.py` (the host waits);
  - `tests/test_record_and_sort.py`.

**Interfaces:**
- Produces:
  - `values_device` is removed everywhere.
  - `_evaluate_f_on_mesh(self, f, f_args, mesh, step_idxs, take_gradient,
    record_device: torch.device, record_evaluations: bool, buffer_bytes: float)`.
  - `_evaluate_f_on_split_nodes(..., max_batch, record_device: torch.device,
    record_evaluations: bool, buffer_bytes: float)`.
  - `_remove_failed_record_panels(..., mesh_final, record_device: torch.device)`.
    It needs no bool, because `y` is in the removed rows only when it was
    recorded.
  - `_sort_record(record, chunks, mesh, device)`: `device` is now the device of
    the chunk fields other than `y` and the tracked variables (`nodes`, `h`,
    `error_ratios`). `y` and the tracked variables stay on the device
    `_record_results` put them on.
  - Return types are unchanged. The values slot is `None` exactly when
    `record_evaluations` is False. The tracked slot is `None` exactly when `f`
    returns no tracked variables.

- [ ] **Step 1: Write the tests of the new behavior**

  **In `tests/test_trade_speed_for_memory.py`:**
  - **`_assert_same_refinement(default, other, values=True)`.** Rename the
    parameter to `y=True`; it now gates only the `"y"` field. Always compare
    `tracked_variables` bit for bit: either both are `None`, or they have the
    same length and each pair is `torch.equal`. Update its four callers (lines
    105, 143, 637 and 665).
  - **`_compare`.** When the setting has `record_evaluations=False`, assert
    `other.y is None` and pass `y=False`. Remove
    `assert other.tracked_variables is None`.
  - **`test_value_devices`.**
    - Parametrize as `(trade, record, y_device, tracked_device)` with the rows
      `(True, True, "cpu", "cpu")`, `(False, True, "cuda", "cuda")`,
      `(False, False, None, "cuda")` and the new row
      `(True, False, None, "cpu")`.
    - Assert `seen == {(y_device, tracked_device, "cuda", "cuda", "cuda")}`.
    - Assert `result.tracked_variables[0].device.type == "cpu"`.
  - **`test_no_record_loss_receives_no_values`.** Rename it
    `test_no_record_loss_receives_tracked_without_values`. Run `_tracked` with
    `record_evaluations` True and False, collecting `(r.y,
    r.tracked_variables)` from each `loss_fxn` call. Assert:
    - every `y` of the False run is `None`;
    - the two runs made the same number of calls;
    - their tracked tuples are pairwise `torch.equal`.
  - **New `test_no_record_removal_keeps_tracked`.**
    - Integrand: `f = lambda t, *a: (_peak(t), (2 * t,))`, with bosh3,
      `atol=1e-9`, `rtol=1e-6` and `max_batch=50` (the `"recheck"` feature).
    - Run with True and with False. Spy on `solver._remove_failed_record_panels`
      as `_value_devices` does, and collect the `IntegrationResult` each
      `loss_fxn` call receives.
    - Assert that a removal happened.
    - Assert that the tracked tuples of the two runs are pairwise
      `torch.equal`, call for call, removal results included.
  - **`test_no_record_with_take_gradient`.** Use `f = lambda t, *a:
    (torch.sin(theta * t), (t**2,))`. Assert that the tracked variables of the
    two runs are equal and that `results[False][0].y is None`.
  - **`test_no_record_state_mesh_is_power_law`.**
    - Parametrize over `DEVICES`. On CUDA, pass `result_device="cpu"`.
    - Add a third run: `f = lambda t, *a: (_peak(t), (t,))` with
      `record_evaluations=False`.
    - Assert that its `state.mesh` equals `no_record_state.mesh` bit for bit,
      and that its `tracked_variables[0]` equals its `nodes`.
  - **New `test_no_record_tracked_peak` (`@needs_cuda`).**
    - Use the integrand, mesh, `max_batch=230`, tolerances and
      `max_adaptive_splits=1` of `test_default_holds_a_pass_once`, with
      `trade_speed_for_memory=True`, no `evaluation_buffer`,
      `result_device=None`, `record_evaluations=False`, and `f` returning
      `(values, (t,))`.
    - Measure the peak above the base the same way that test does, and let
      `pass_bytes = 1000 * 21 * 4096 * 8` (the first pass's values).
    - Assert `peak < 0.2 * pass_bytes`: values are held per call of 230 points
      plus the tracked arrays and the per-subinterval contributions. A wrong
      `in_place` rule holds a whole pass, at least `pass_bytes`.
    - Measure first, then set the bound with a factor of 2 of margin over the
      measured peak, kept below `0.5 * pass_bytes`.
    - Assert `result.y is None` and
      `result.tracked_variables[0].shape == result.nodes.shape`.
  - **Leave unchanged:** `SETTINGS`, `FEATURES` (it already has `"tracked"`)
    and the warnings tests.

  **In `tests/test_base_solver.py`,
  `test_loop_reads_once_per_pass_and_record_only_values`:**
  - Parametrize also over `record_evaluations` in `[True, False]`.
  - The expected number of reads in `_record_results` becomes
    `0 if result_device is None else (1 + record_evaluations) * calls["records"]`:
    one for the tracked variable, plus one for `y` when it is recorded.
  - With `result_device="cpu"` and `record_evaluations=False`, also assert
    `_host_waits(run, _lines(AdaptiveQuadrature._sort_record)) == 2`. This pins
    that the sort does not move the tracked variable back to the GPU.

  **In `tests/test_record_and_sort.py`:**
  - In `test_every_record_path_returns_mesh_order`, add the case
    `{"f": _tracked_peak, "record_evaluations": False}` (id
    `"tracked_no_record"`). In its body, when `f` is `_tracked_peak`, assert
    `torch.equal(result.tracked_variables[0], 2 * result.nodes)`.
  - New unit test `test_sort_record_leaves_values_in_place` (`@needs_cuda`):
    - Build `chunks` with `nodes` and `h` on CUDA and `tracked_variables_0` on
      the CPU, two chunks each, in reversed mesh order.
    - Call `_sort_record(..., device=cuda)`.
    - Assert that `tracked_variables_0` is on the CPU and in mesh order, and
      that `nodes` is on CUDA.
  - Parametrize `test_result_shares_no_storage_with_f` also over
    `record_evaluations` in `[True, False]`. Skip the `y` checks when it is
    False.

- [ ] **Step 2: Run the tests to see them fail**
  Run (GPU node):
  `python -m pytest /global/u2/k/khegazy/projects/diffeq/padaquad/tests/test_trade_speed_for_memory.py /global/u2/k/khegazy/projects/diffeq/padaquad/tests/test_base_solver.py /global/u2/k/khegazy/projects/diffeq/padaquad/tests/test_record_and_sort.py -q`
  Expected: these fail because `tracked_variables` is `None`:
  - the tracked comparisons through `_compare`;
  - the False rows of `test_value_devices`;
  - the `loss_fxn`, removal, `take_gradient` and state-mesh tests;
  - the `False` host-wait case;
  - `tracked_no_record`.

  `test_sort_record_leaves_values_in_place` fails because the field is moved.
  `test_no_record_tracked_peak` may pass already; it is a guard.

- [ ] **Step 3: Implement**
  1. **`integrate`, lines 1056-1063.**
     - Replace `values_device` with
       `record_device = result_device if trade_speed_for_memory else self.device`.
     - Rewrite the comment above it with the Architecture's definition.
     - At the two evaluation call sites pass `record_device,
       record_evaluations`; at the removal call pass `record_device`.
  2. **`_evaluate_f_on_mesh`, line 2647.** Return `nodes, None, tracked, ...`
     when `not record_evaluations` (keep `tracked`). With `take_gradient=True`,
     `trade_speed_for_memory` is refused, so `tracked` is already on
     `record_device`, the solver's device.
  3. **`_evaluate_f_on_split_nodes`.**
     - **The `in_place` rule (lines 3001-3004)** becomes
       `not whole.requires_grad and record_device == self.device and
       (record_evaluations or buffer_bytes == math.inf)`. This is today's rule
       rewritten, not changed (checked by the review in all four combinations
       of trade × record).
       - `record_device == self.device` alone would hold a whole pass with
         trade on, `result_device=None` and `False` (Review Focus 1).
       - In every `in_place` case, `record_device` is the solver's device, so
         `tracked_out` needs no change there.
     - **The send-on branch (3096-3118).** The two fields are handled
       independently, each with today's two cases:
       - `f_evals`: only when `record_evaluations`. A block covering the whole
         pass is moved with `.to(record_device)`. Otherwise the pass array is
         allocated on `record_device` (only then) and the block is written
         into it.
       - `tracked_out`: whenever `block_tracked` is not `None`, with the same
         two cases on `record_device`.
       - The `n_block == len(step_idxs)` test applies to each field on its own.
     - **Line 3135.** `if not record_evaluations: f_evals = None`; keep
       `tracked_out`.
     - **Docstring and comments** (2878-2890, 2906-2911, 2924, 2942,
       2994-2997): replace `values_device` with `record_device` and
       `record_evaluations` in the Architecture's terms.
  4. **`_remove_failed_record_panels`, lines 4884-4896.** Move `y` (when
     present) and the tracked variables to `record_device`.
  5. **`_sort_record`, line 4807.** Move to `device` only the chunk fields that
     are not `y` and do not start with `self._TRACKED_KEY_PREFIX`.
     - Why: `_record_results` has already put `y` and the tracked variables on
       `result_device` (lines 4707-4708).
     - For `y` this changes nothing: the sort device is `result_device`
       whenever `y` is recorded.
     - For the tracked variables with `False`, it removes a copy to the
       solver's device and back.
     - Leave the sort-device rule at line 1719 as it is (`result_device if
       record_evaluations else self.device`). The state's mesh is built where
       the nodes are (line 1802), so it is built on the same device as today.
     - Update the `device` parameter's docstring and the comments at 1717 and
       1787-1793.
  6. **Docstrings.**
     - `integrate`'s `record_evaluations` entry: False drops the values only.
       The tracked variables are kept, on `result_device` as with True; to keep
       none, return none from `f`. The remaining sentences (nodes on the
       solver's device until the end, `"power_law"`) stay.
     - `results.py`: with `record_evaluations=False`, `y` is `None` in both
       results, and `tracked_variables` is as with True.

- [ ] **Step 4: Run the tests, then the suite**
  1. Rerun the Step 2 command. Expected: all pass. Set the peak test's bound
     from its measurement (Step 1).
  2. Run `grep -rn values_device padaquad tests docs CLAUDE.md examples`.
     Expected: no match outside this plan.
  3. Run the whole suite on a GPU node, and on the same node run the same suite
     on `main` (`git archive` into `$SCRATCH`), then diff the two sets of
     failures. Expected: no new failure. `tests/test_snapshots.py` passes
     without `TPD_REGENERATE_SNAPSHOTS`.
  4. Run `mypy padaquad/`, `ruff check padaquad/ tests/` and
     `numpydoc lint padaquad/quadrature/base.py padaquad/results.py`.
     Expected: no issues.

- [ ] **Step 5: Commit**
  ```bash
  git add padaquad/quadrature/base.py padaquad/results.py tests/test_trade_speed_for_memory.py tests/test_base_solver.py tests/test_record_and_sort.py tests/test_evaluate_f_on_mesh.py tests/test_oom_recovery.py
  git commit -m "Keep the tracked variables with record_evaluations=False"
  ```

### Task 2: `result_device` defaults to the solver's device

**Files:**
- Modify: `padaquad/quadrature/base.py`:
  - line 790: the default becomes `None`;
  - lines 966-969: the docstring says that the default, None, keeps the arrays
    on the solver's device;
  - `_record_results` (line 4622): `result_device: torch.device` with no
    default. Update its callers in `tests/` that omit it.
- Modify: `examples/speed_test/trade_speed_for_memory.py`, `DEFAULTS["result_device"]`:
  `"cpu"` becomes the string the JSON holds for `None`. Read how `_settings`
  values are written to the JSON first. This changes only the bold marks and
  the row order of the rendered memory tables, not the measurements.
- Test: `tests/test_base_solver.py` or `tests/test_trade_speed_for_memory.py`
  (next to the device tests), plus every test the suite run shows relied on
  the old default.

- [ ] **Step 1: Write the failing test** `test_result_device_defaults_to_solver_device`,
  parametrized over `DEVICES`:
  - Integrate `torch.sin` on [0, 1] without `result_device`.
  - Assert that `result.nodes`, `result.h`, `result.y` and
    `result.mesh_quadratures` are on the solver's device (`device.type ==
    device`).
- [ ] **Step 2: Run it.** Expected: the CUDA case FAILS (the arrays are on the
  CPU); the CPU case passes.
- [ ] **Step 3: Implement** the changes listed under Files.
- [ ] **Step 4: Run the whole suite on a GPU node.**
  - Every new failure must be a test that assumed the old default. Fix such a
    test by passing `result_device="cpu"` where the test's subject is the
    host, or by changing the expected device where the subject is the
    default.
  - Also run `tests/test_docs_performance_table.py`.
  - Expected: no failure that is not on `main`.
- [ ] **Step 5: Commit**
  ```bash
  git add -u padaquad tests examples
  git commit -m "Default result_device to the solver's device"
  ```

### Task 3: Documentation, CHANGELOG and CLAUDE.md

**Files and what changes in each:**
- **`docs/user_guide/devices_memory.md`:**
  - Line 456 (the definition of R): with False, R is the tracked variables
    only.
  - Line 483 (`record_evaluations=False` peak): the tracked variables are kept.
  - The table row `False` at line 521, all three cells:
    - Speed: the tracked variables are copied, if any.
    - The `y` and `tracked_variables` sentence: `result.y` is `None`, and
      `result.tracked_variables` is kept.
    - Memory: holds no values, only the tracked variables.
  - "The gradient as extra outputs": one sentence saying that tracked
    variables, such as an energy, are kept with `record_evaluations=False`.
  - Lines 412 and 508 stay as they are.
- **`docs/user_guide/repeated_calls.md:107-115`** (`ug-tracked-variables`): they
  are kept with `record_evaluations=False`, which drops only `result.y`.
- **`docs/user_guide/troubleshooting.md`:** where it suggests
  `record_evaluations=False`, change the sentence only if it says the tracked
  variables are dropped.
- **`result_device`'s default** is now `None`; update the text that says
  `"cpu"` is the default: `docs/user_guide/devices_memory.md` lines 7, 27, 439
  onwards, 489 and 497-498. Read each sentence, since some describe a GPU
  solver with `result_device="cpu"` passed explicitly.
- **`CHANGELOG.md`:** a new `## [Unreleased]` section above `[2.1.0]`, with two
  `### Changed` entries. The second says that `result_device` defaults to the
  solver's device, so pass `result_device="cpu"` to keep the old behavior.
  The first states:
  - `record_evaluations=False` now keeps the tracked variables;
  - callers that pass False and return tracked variables now get them;
  - the use case: keep small tracked outputs, such as energies, without large
    values, such as a gradient integrated as outputs.
- **`CLAUDE.md`:**
  - Core algorithm step 2: the `values_device` sentence.
  - The "A pass's values are held once" paragraph (`values_device`, about
    line 685).
  - The test-table rows of `test_trade_speed_for_memory.py`,
    `test_record_and_sort.py` and `test_base_solver.py`, for the new tests.
  - The `_sort_record` description in Post-convergence ("the chunk fields end
    on the record's device"): `y` and the tracked variables stay on
    `result_device`.
- **Check, and change only if the text says the tracked variables are
  dropped:** `docs/development/docstrings.md:49` and
  `examples/speed_test/trade_speed_for_memory.py`. Do not edit
  `docs/performance/memory_options.json`; it is generated, and no benchmark
  integrand returns tracked variables.

- [ ] **Step 1: Edit the files above**
- [ ] **Step 2: Build the docs and run the docs tests**
  Run: `sphinx-build -W --keep-going -b html docs docs/_build/html` and
  `python -m pytest /global/u2/k/khegazy/projects/diffeq/padaquad/tests/test_docs_vocabulary.py /global/u2/k/khegazy/projects/diffeq/padaquad/tests/test_docs_performance_table.py /global/u2/k/khegazy/projects/diffeq/padaquad/tests/test_examples_run.py -q`.
  Expected: no warnings and all pass.
- [ ] **Step 3: Commit**
  ```bash
  git add docs CHANGELOG.md CLAUDE.md
  git commit -m "Document that record_evaluations=False keeps the tracked variables"
  ```

## After the branch (not part of this plan)

- **popcornn**, after a padaquad release with this change:
  - Pass the user's `record_evaluations` unchanged at
    `popcornn/tools/integrator.py:489` (drop `or self.track_ts`).
  - Raise the padaquad lower bound in `pyproject.toml:41`.
  - Rewrite the sentences saying recording is forced on with `track_ts`:
    `docs/configuration.md` lines 27 and 89, `docs/memory-and-oom.md` lines
    137-146, and the `PathIntegrator` docstring at lines 206-211.
  - Keep `tests/test_integrator_samples.py:296-320` passing.
  - Measure the host's peak with True and False on one MLP path with
    `integrate_gradient=True`.
- **Delete this plan** once merged (the repository's habit: plans live in the
  commit that finished them).

## Confidence

- **Sure (read from the code on `main`, and confirmed by the review):**
  - The line numbers.
  - The `in_place` rewrite equals today's rule (`buffer_bytes == math.inf`
    exactly when `trade_speed_for_memory` is False, base.py:1067).
  - `_record_results` moves `y` and the tracked variables to `result_device`
    after every batch (4707-4708).
  - Every downstream function accepts `y = None` with tracked variables.
  - The callers of the changed signatures.
- **Unsure:**
  - The peak test's bound. It is to be set from a measurement on a GPU node.
  - That the `_sort_record` change is the only one needed for the host waits.
    The host-wait test checks it.
