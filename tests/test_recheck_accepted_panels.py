"""Tests for the accepted-panel re-check against the drifting tolerance.

In the default *absolute* error mode the accept/reject tolerance is
``atol + rtol * |reference_integral|`` with ``reference_integral`` the running
integral. The running integral drifts as more panels are evaluated, so a panel
accepted early -- against one denominator -- can later violate the *current*
tolerance once the denominator shrinks. The re-check re-examines the recorded
(already-accepted) panels every iteration and splits any that no longer pass.

The re-check follows ``enforce_convergence``, whose default is
``not take_gradient`` (with per-batch backward a re-split panel's gradient would
be counted twice, so ``enforce_convergence=True`` with ``take_gradient=True``
raises). ``take_gradient=True``, or ``enforce_convergence=False``, therefore
serves as the "re-check disabled" baseline. With a fixed
``error_integral_reference`` the re-check is off until every panel is accepted;
the reference is then dropped (section E).

A strongly *cancelling* integrand drives the effect: the total is ~0, so the
absolute denominator collapses toward ``atol`` once the cancellation is
resolved. With ``take_gradient=False`` every pass judges all its subintervals
against the running integral of the whole interval, so the drift must come
from one pass to the next: ``_cancelling_peak`` hides its cancelling part in a
narrow peak that the first, coarse passes miss, so their running integral (about
1) sets a loose tolerance that the final integral (0) no longer allows.
``take_gradient=True`` judges one small batch at a time (``max_batch``), so
there the running integral also drifts within a pass.
"""

from __future__ import annotations

import collections
import logging
import math
import re

import pytest
import torch
from _helpers import REMOVE_CUT, make_solver_for_unit_test, needs_cuda
from scipy.integrate import quad

from padaquad import adaptive_quadrature, steps
from padaquad.results import IntegrationResult

ATOL = 1e-9
RTOL = 1e-6
# bosh3 has C=4 points/panel, so 16 evals ~ 4 panels per batch: small enough
# that the running integral accumulates over several batches.
MAX_BATCH = 16
METHOD = "bosh3"

T_INIT = torch.tensor([0.0], dtype=torch.float64)
T_FINAL = torch.tensor([1.0], dtype=torch.float64)


def _solver(device="cpu", **kwargs):
    return adaptive_quadrature(
        sampling_type=steps.ADAPTIVE_UNIFORM,
        method=METHOD,
        atol=ATOL,
        rtol=RTOL,
        remove_cut=REMOVE_CUT,
        device=device,
        dtype=torch.float64,
        **kwargs,
    )


def _cancelling(t, *args):
    """f(t) = sin(2*pi*t): total integral 0, partial integral peaks at t=0.5.

    The absolute denominator (atol + rtol*|running integral|) is large mid-run
    and shrinks toward atol as the second half cancels the first.
    """
    return torch.sin(2.0 * math.pi * t)


def _cancelling_peak(t, *args):
    """f(t) = 1 + 0.5 sin(4 pi t) minus a Gaussian of unit area at t = 0.37.

    The Gaussian, sqrt(a/pi) exp(-a (t - 0.37)^2) with a = 1e4 (width about
    0.007), cancels the smooth part: the integral over [0, 1] is 0 (to rounding).
    The coarse first passes do not resolve the peak, so their running integral
    is about 1 and their tolerance rtol * 1; once the peak is resolved the
    tolerance falls to atol, and subintervals accepted early fail it.
    """
    a = 1e4
    return (
        1.0
        + 0.5 * torch.sin(4.0 * math.pi * t)
        - math.sqrt(a / math.pi) * torch.exp(-a * (t - 0.37) ** 2)
    )


def _run(
    solver,
    f,
    take_gradient,
    mesh_final=T_FINAL,
    trade_speed_for_memory=False,
    max_batch=MAX_BATCH,
    **kwargs,
):
    return solver.integrate(
        f=f,
        mesh_init=T_INIT,
        mesh_final=mesh_final,
        take_gradient=take_gradient,
        max_batch=max_batch,
        trade_speed_for_memory=trade_speed_for_memory,
        **kwargs,
    )


def test_recheck_enforces_final_tolerance_on_all_panels():
    """With the re-check on, every recorded panel satisfies the final tolerance.

    This is the feature's contract: at convergence no accepted panel may violate
    the tolerance computed against the final integral, which is what
    ``result.converged`` reports.
    """
    solver = _solver()
    torch.manual_seed(0)
    result, _ = _run(solver, _cancelling, take_gradient=False)
    assert result.converged is True


def test_without_recheck_some_panel_violates_final_tolerance():
    """take_gradient=True disables the re-check, so the bug is still present.

    With the denominator drifting down as the integral cancels, at least one
    early-accepted panel violates the tolerance computed against the final
    integral -- the situation the re-check exists to fix -- and the result
    reports it with ``converged=False``.
    """
    solver = _solver()
    torch.manual_seed(0)
    result, _ = _run(solver, _cancelling, take_gradient=True)
    assert result.converged is False


def test_integral_consistency_and_accuracy():
    """integral == sum(mesh_quadratures) exactly; value is correct and finite."""
    solver = _solver()
    torch.manual_seed(0)
    result, _ = _run(solver, _cancelling, take_gradient=False)
    rebuilt = result.mesh_quadratures.sum(0)
    assert torch.allclose(result.integral, rebuilt, atol=1e-12, rtol=0.0), (
        f"integral {result.integral} != sum(mesh_quadratures) {rebuilt}"
    )
    # Analytic integral of sin(2*pi*t) over [0, 1] is 0.
    assert abs(float(result.integral.reshape(-1)[0])) < 1e-5
    assert torch.isfinite(result.integral_error).all()


def test_termination_near_cancellation_with_split_cap():
    """sin over [0, 2*pi] integrates to 0 (denominator collapses to atol).

    The re-check repeatedly re-splits as the denominator shrinks; with a finite
    max_adaptive_splits the solve must still terminate and stay finite/accurate.
    """
    solver = _solver(max_adaptive_splits=15)
    torch.manual_seed(0)
    result, _ = _run(
        solver,
        lambda t, *a: torch.sin(t),
        take_gradient=False,
        mesh_final=torch.tensor([2.0 * math.pi], dtype=torch.float64),
        max_adaptive_splits=15,
    )
    assert torch.isfinite(result.integral).all()
    assert abs(float(result.integral.reshape(-1)[0])) < 1e-3


def test_small_fixed_reference_needs_no_switch():
    """A fixed error_integral_reference no larger than |integral| needs no switch.

    The loop judges every panel against the fixed tolerance, which is at least
    as strict as the final integral's, so when the reference is dropped (every
    panel accepted) no recorded panel fails and the result is bit-identical to
    the run without enforcement.
    """
    torch.manual_seed(0)
    a, _ = _run(
        _solver(), _cancelling, take_gradient=False, error_integral_reference=0.0
    )
    torch.manual_seed(0)
    b, _ = _run(
        _solver(),
        _cancelling,
        take_gradient=False,
        error_integral_reference=0.0,
        enforce_convergence=False,
    )
    assert a.converged is True
    assert torch.isfinite(a.integral).all()
    assert abs(float(a.integral.reshape(-1)[0])) < 1e-5
    assert torch.equal(a.integral, b.integral)
    assert torch.equal(a.h, b.h)


# ---------------------------------------------------------------------------
# A. Output dimensionality & error-norm schemes
# ---------------------------------------------------------------------------


def _vector_cancelling(t, *args):
    """[N, 2] cancelling integrand. Component 0: sin(2πt) (∫=0 over [0,1]).
    Component 1: exp(2t)·sin(6πt) (nonzero ∫, oscillating with growth). Both
    make the absolute denominator drift, exercising the re-check per component.
    """
    c0 = torch.sin(2.0 * math.pi * t)
    c1 = torch.exp(2.0 * t) * torch.sin(6.0 * math.pi * t)
    return torch.cat([c0, c1], dim=-1)


def _vector_truth():
    """Reference ∫ of _vector_cancelling over [0, 1] (scipy for component 1)."""
    i1, _ = quad(lambda t: math.exp(2.0 * t) * math.sin(6.0 * math.pi * t), 0.0, 1.0)
    return torch.tensor([0.0, i1], dtype=torch.float64)


def test_recheck_vector_integrand():
    """D>1 with the default L2 norm: shape, per-panel contract, accuracy."""
    solver = _solver()
    torch.manual_seed(0)
    result, _ = _run(solver, _vector_cancelling, take_gradient=False)
    assert result.integral.shape == (2,)
    assert torch.all(torch.isfinite(result.integral))
    assert result.converged is True
    assert torch.allclose(result.integral.cpu(), _vector_truth(), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("mesh_failure_tolerance", [0.0, 0.5])
def test_recheck_failure_fraction_mode(mesh_failure_tolerance):
    """failure_fraction scheme (per-component accept) with the re-check.

    Terminates, integral is finite/accurate, and every recorded panel passes
    the per-component criterion against the final integral.
    """
    solver = _solver(
        error_norm="failure_fraction",
        mesh_failure_tolerance=mesh_failure_tolerance,
    )
    torch.manual_seed(0)
    result, _ = _run(solver, _vector_cancelling, take_gradient=False)
    assert result.integral.shape == (2,)
    assert torch.all(torch.isfinite(result.integral))
    assert result.converged is True
    # Loose accuracy: with a 50% failure tolerance a component may be coarser.
    assert torch.allclose(result.integral.cpu(), _vector_truth(), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("error_norm", ["max", "rms"])
def test_recheck_error_norm_max_rms(error_norm):
    """The re-check reuses _reduce_norm, so it must work for every norm."""
    solver = _solver(error_norm=error_norm)
    torch.manual_seed(0)
    result, _ = _run(solver, _vector_cancelling, take_gradient=False)
    assert torch.all(torch.isfinite(result.integral))
    assert result.converged is True
    assert torch.allclose(result.integral.cpu(), _vector_truth(), atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("error_norm", ["2", "max", "rms", "failure_fraction"], ids=str)
@pytest.mark.parametrize("absolute", [True, False], ids=["absolute", "cumulative"])
def test_recorded_subintervals_keep_their_reduced_errors(error_norm, absolute):
    """For the norm family every judgement of the record (each re-check and
    the final check) receives each subinterval's reduced error and rounding
    floor as its batch computed them, in the record's row order (equal here
    to a recomputation from the record's arrays: D = 2, whose reductions do
    not depend on the other rows), and reduces only its tolerance, not the
    record's errors again; "failure_fraction" records none and reduces
    nothing. Only cumulative mode builds running sums (merges the batch into
    the record's order). The returned result carries no such field."""
    solver = _solver(error_norm=error_norm, use_absolute_error_ratio=absolute)
    check, reduce, merge = (
        solver._record_error_check,
        solver._reduce_norm,
        solver._merge_positions,
    )
    seen, reductions, calls = [], [], {"reduce": 0, "merge": 0}

    def count(name, method):
        def counted(*args, **kwargs):
            calls[name] += 1
            return method(*args, **kwargs)

        return counted

    def spy(record, *args, **kwargs):
        kept = record.get("reduced_errors")
        seen.append(
            kept is None
            or torch.equal(
                kept,
                solver._reduced_errors(
                    record["mesh_quadrature_errors"], record["mesh_quadratures"]
                ),
            )
        )
        assert (kept is None) == (error_norm == "failure_fraction")
        before = calls["reduce"]
        out = check(record, *args, **kwargs)
        reductions.append(calls["reduce"] - before)
        return out

    solver._record_error_check = spy
    solver._reduce_norm = count("reduce", reduce)
    solver._merge_positions = count("merge", merge)
    torch.manual_seed(0)
    result, _ = _run(solver, _vector_cancelling, take_gradient=False)
    assert len(seen) > 2 and all(seen)
    assert set(reductions) == {0 if error_norm == "failure_fraction" else 1}
    assert (calls["merge"] > 0) == (not absolute)
    assert not hasattr(result, "reduced_errors")


# ---------------------------------------------------------------------------
# B. Gradient correctness through the re-check
# ---------------------------------------------------------------------------


def _grad_integrand(t):
    """g(t) = exp(2t)·sin(6πt): oscillating with growth (drives the re-check),
    nonzero integral (so the gradient check is non-trivial)."""
    return torch.exp(2.0 * t) * torch.sin(6.0 * math.pi * t)


def test_recheck_preserves_gradient():
    """∇θ ∫ θ·g dt (through the re-check) equals ∫ g dt (autodiff consistency).

    Verifies the ``record["integral"] -= removed`` subtraction keeps the
    autograd graph correct after panels are removed and their children
    re-evaluated.
    """
    theta = torch.tensor([1.7], dtype=torch.float64, requires_grad=True)

    solver_a = _solver()
    torch.manual_seed(0)
    res_a, _ = _run(
        solver_a, lambda t, *a: theta * _grad_integrand(t), take_gradient=False
    )
    res_a.integral.sum().backward()
    grad = float(theta.grad.reshape(-1)[0])

    solver_b = _solver()
    torch.manual_seed(0)
    res_b, _ = _run(solver_b, lambda t, *a: _grad_integrand(t), take_gradient=False)
    integral_g = float(res_b.integral.reshape(-1)[0])

    assert abs(grad - integral_g) < 1e-5, (
        f"d/dtheta of integral(theta*g) = {grad}, but integral(g) = {integral_g}"
    )


# ---------------------------------------------------------------------------
# C. Auxiliary outputs survive panel removal
# ---------------------------------------------------------------------------


def test_recheck_filters_tracked_variables():
    """Tracked variables stay aligned with nodes after panels are removed."""

    def f_tracked(t, *args):
        return torch.sin(2.0 * math.pi * t), (t**2,)

    solver = _solver()
    torch.manual_seed(0)
    result, _ = _run(solver, f_tracked, take_gradient=False)
    assert result.tracked_variables is not None
    assert len(result.tracked_variables) == 1
    tv = result.tracked_variables[0]
    assert tv.shape[0] == result.nodes.shape[0]
    assert torch.allclose(tv, result.nodes**2)


def test_recheck_with_y0_and_f_args():
    """y0 offset and f_args forwarding remain correct with the re-check active."""

    def f(t, scale, shift):
        return scale * torch.sin(2.0 * math.pi * t) + shift

    y0 = torch.tensor([3.0], dtype=torch.float64)
    solver = _solver()
    torch.manual_seed(0)
    result, _ = _run(solver, f, take_gradient=False, f_args=(2.0, 0.0), y0=y0)
    # ∫ 2 sin(2πt) dt over [0, 1] = 0, so integral == y0.
    assert abs(float(result.integral.reshape(-1)[0]) - 3.0) < 1e-5
    assert torch.allclose(result.y0.cpu(), y0)


# ---------------------------------------------------------------------------
# D. Mode / control-flow edges
# ---------------------------------------------------------------------------


def test_recheck_cumulative_mode():
    """Cumulative-mode re-check: terminates, accurate, all panels within the
    final cumulative tolerance."""
    solver = _solver(use_absolute_error_ratio=False)
    torch.manual_seed(0)
    result, _ = _run(solver, _cancelling, take_gradient=False)
    assert torch.all(torch.isfinite(result.integral))
    assert abs(float(result.integral.reshape(-1)[0])) < 1e-4
    assert result.converged is True


def test_recheck_respects_split_cap():
    """Heavy cancellation with a small split cap still terminates with a finite,
    accurate integral and a finite optimal mesh."""
    solver = _solver(max_adaptive_splits=8)
    torch.manual_seed(0)
    result, state = _run(
        solver,
        lambda t, *a: torch.sin(t),
        take_gradient=False,
        mesh_final=torch.tensor([2.0 * math.pi], dtype=torch.float64),
        max_adaptive_splits=8,
    )
    assert torch.all(torch.isfinite(result.integral))
    assert abs(float(result.integral.reshape(-1)[0])) < 1e-2
    assert torch.all(torch.isfinite(state.mesh))


def test_recheck_actually_resplits_accepted_panels():
    """Directly prove the re-check removes & re-splits ALREADY-ACCEPTED panels.

    The other tests assert the end state (all panels within the final
    tolerance); this one instruments the live solver to confirm the *mechanism*
    engages. ``_remove_failed_record_panels`` is invoked only to drop recorded
    (already-accepted) panels, and ``(~record_keep_mask).sum()`` counts how many
    are removed (and thus fed to the splitter) each iteration.
    """
    solver = _solver()
    removed_total = 0
    orig_remove = solver._remove_failed_record_panels

    def counting_remove(record, record_keep_mask, *args):
        nonlocal removed_total
        removed_total += int((~record_keep_mask).sum())
        return orig_remove(record, record_keep_mask, *args)

    solver._remove_failed_record_panels = counting_remove
    torch.manual_seed(0)
    result, _ = _run(solver, _cancelling_peak, take_gradient=False)

    assert removed_total > 0, (
        "the re-check never removed/re-split an accepted panel; the feature did "
        "not engage on the cancelling integrand"
    )
    # The mechanism fired AND the end state is still within tolerance.
    assert result.converged is True


@pytest.mark.parametrize("max_batch", [MAX_BATCH, 7])
def test_recheck_with_four_way_splits(max_batch):
    """With ``split_rule="accelerate"`` the recorded subintervals that fail
    the re-check are halved in the same mesh update as the batch's four-way
    splits: the call converges in fewer passes than halving, every subinterval
    is evaluated once, and every point of f belongs to one of them."""
    passes = {}
    for split_rule in ("halve", "accelerate"):
        solver = _solver(split_rule=split_rule)
        removed = []
        orig_remove = solver._remove_failed_record_panels

        def counting_remove(record, record_keep_mask, *args, removed=removed):
            removed.append(int((~record_keep_mask).sum()))
            return orig_remove(record, record_keep_mask, *args)

        solver._remove_failed_record_panels = counting_remove
        seen = _spy_evaluated(solver)
        evaluate = solver._evaluate_f_on_mesh
        passes[split_rule] = 0

        def count_passes(*args, rule=split_rule, **kwargs):
            passes[rule] += 1
            return evaluate(*args, **kwargs)

        solver._evaluate_f_on_mesh = count_passes
        n_points = [0]

        def f(t, *args, n_points=n_points):
            n_points[0] += t.shape[0]
            return _cancelling_peak(t)

        torch.manual_seed(0)
        result, _ = _run(solver, f, take_gradient=False, max_batch=max_batch)
        assert sum(removed) > 0
        assert max(seen.values()) == 1
        assert n_points[0] == solver.C * len(seen)
        assert result.converged is True
    assert passes["accelerate"] < passes["halve"]


def test_recheck_determinism():
    """Same seed => identical integral and panel count."""
    s1 = _solver()
    torch.manual_seed(0)
    r1, _ = _run(s1, _cancelling, take_gradient=False)
    s2 = _solver()
    torch.manual_seed(0)
    r2, _ = _run(s2, _cancelling, take_gradient=False)
    assert torch.equal(r1.integral, r2.integral)
    assert r1.h.shape[0] == r2.h.shape[0]


# ---------------------------------------------------------------------------
# E. Unit tests of _remove_failed_record_panels (record-emptying regression)
# ---------------------------------------------------------------------------


def _make_record(solver, n_panels=4, result_device=None, order=None):
    """Build a record (via _record_results) with known per-step
    quadratures/errors and integral == sum(quadratures); its rows, one batch
    each, are recorded in ``order`` (mesh positions; default ascending), with
    their values on ``result_device`` (None: the solver's device)."""
    result_device = result_device or solver.device
    order = list(range(n_panels)) if order is None else order
    boundaries = torch.linspace(0.0, 1.0, n_panels + 1, dtype=torch.float64)
    t_left, t_right = boundaries[:-1], boundaries[1:]
    C = 4
    c = torch.linspace(0, 1, C, dtype=torch.float64)
    nodes = t_left[:, None, None] + c[None, :, None] * (t_right - t_left)[:, None, None]
    h = (t_right - t_left).unsqueeze(-1)
    quad_vals = torch.arange(1, n_panels + 1, dtype=torch.float64).unsqueeze(-1) * 0.1
    err_vals = torch.arange(1, n_panels + 1, dtype=torch.float64).unsqueeze(-1) * 0.01
    record, chunks = {}, {}
    for i in order:
        rows = slice(i, i + 1)
        results = IntegrationResult(
            integral=quad_vals[rows].sum(0),
            integral_error=err_vals[rows].sum(0),
            nodes=nodes[rows],
            h=h[rows],
            y=torch.ones(1, C, 1, dtype=torch.float64),
            mesh_quadratures=quad_vals[rows],
            mesh_quadrature_errors=err_vals[rows],
            error_ratios=torch.full((1,), 0.5, dtype=torch.float64),
            loss=quad_vals[rows].sum(0),
            mesh_init=torch.tensor([0.0], dtype=torch.float64),
            mesh_final=torch.tensor([1.0], dtype=torch.float64),
            gradient_taken=False,
            y0=torch.zeros(1, dtype=torch.float64),
        )
        record = solver._record_results(
            record, chunks, False, results, torch.tensor([i]), result_device
        )
    return record, chunks, quad_vals, err_vals, nodes


def test_remove_failed_record_panels_subset():
    """Subset removal from a record not in mesh order: exact integral rebuild,
    signed-error subtraction, loss, per-step filtering in the record's row
    order, and loss_fxn receives the removed subintervals in mesh order."""
    solver = make_solver_for_unit_test()
    order = [3, 0, 2, 1]
    record, chunks, quad_vals, err_vals, nodes = _make_record(solver, order=order)
    orig_err_total = record["integral_error"].clone()
    keep = torch.tensor([False, True, True, False])  # removes mesh positions 3, 1
    seen = []

    def loss_fxn(result):
        seen.append(result.nodes[:, 0, 0])
        return result.integral

    record = solver._remove_failed_record_panels(
        record, keep, chunks, loss_fxn, T_INIT, T_FINAL, solver.device
    )

    assert torch.equal(seen[0], nodes[[1, 3], 0, 0])
    assert record["mesh_index"].tolist() == [0, 2]
    assert torch.allclose(record["integral"], quad_vals[[0, 2]].sum(0))
    # integral_error subtracts the removed panels' signed errors.
    assert torch.allclose(
        record["integral_error"], orig_err_total - err_vals[[1, 3]].sum(0)
    )
    # The default-like loss loses the removed panels' integral, so it tracks
    # the rebuilt integral.
    assert torch.allclose(record["loss"], record["integral"])
    assert len(chunks["nodes"]) == 1
    assert torch.equal(chunks["nodes"][0], nodes[[0, 2]])
    assert chunks["error_ratios"][0].shape[0] == 2


@pytest.mark.parametrize(
    "result_device", [None, pytest.param(torch.device("cuda"), marks=needs_cuda)]
)
def test_remove_all_then_record_does_not_crash(result_device):
    """Removing every recorded panel empties the per-step fields; the next
    _record_results must still append a fresh batch without crashing (the
    record-emptying regression), including when the record's loss lives on a
    result_device other than the solver's (the cross-device loss regression)."""
    solver = make_solver_for_unit_test()
    record, chunks, _, _, _ = _make_record(solver, result_device=result_device)
    keep = torch.zeros(4, dtype=torch.bool)

    record = solver._remove_failed_record_panels(
        record, keep, chunks, solver._integral_loss, T_INIT, T_FINAL, solver.device
    )
    assert record["mesh_quadratures"].shape[0] == 0
    assert torch.cat(chunks["nodes"]).shape[0] == 0
    assert torch.allclose(record["integral"], torch.zeros_like(record["integral"]))

    # Fresh single-panel batch spanning [0, 1].
    C = 4
    c = torch.linspace(0, 1, C, dtype=torch.float64)
    fresh_nodes = (c.reshape(1, C, 1)).to(torch.float64)
    fresh = IntegrationResult(
        integral=torch.tensor([0.5], dtype=torch.float64),
        integral_error=torch.tensor([0.01], dtype=torch.float64),
        nodes=fresh_nodes,
        h=torch.tensor([[1.0]], dtype=torch.float64),
        y=torch.ones(1, C, 1, dtype=torch.float64),
        mesh_quadratures=torch.tensor([[0.5]], dtype=torch.float64),
        mesh_quadrature_errors=torch.tensor([[0.01]], dtype=torch.float64),
        error_ratios=torch.tensor([0.5], dtype=torch.float64),
        loss=torch.tensor([0.5], dtype=torch.float64),
        mesh_init=torch.tensor([0.0], dtype=torch.float64),
        mesh_final=torch.tensor([1.0], dtype=torch.float64),
        gradient_taken=False,
        y0=torch.zeros(1, dtype=torch.float64),
    )
    record = solver._record_results(
        record, chunks, False, fresh, torch.tensor([0]), result_device or solver.device
    )
    assert torch.cat(chunks["nodes"]).shape[0] == 1
    assert torch.allclose(record["mesh_quadratures"], fresh.mesh_quadratures)


# ---------------------------------------------------------------------------
# D. The enforce_convergence argument
# ---------------------------------------------------------------------------


def test_enforce_convergence_false_turns_the_recheck_off():
    """enforce_convergence=False turns the re-check off with take_gradient=False."""
    torch.manual_seed(0)
    result, _ = _run(
        _solver(), _cancelling_peak, take_gradient=False, enforce_convergence=False
    )
    assert result.converged is False


def test_enforce_convergence_none_and_true_agree():
    """None resolves to True with take_gradient=False: the runs are identical."""
    torch.manual_seed(0)
    a, _ = _run(_solver(), _cancelling, take_gradient=False)
    torch.manual_seed(0)
    b, _ = _run(_solver(), _cancelling, take_gradient=False, enforce_convergence=True)
    assert torch.equal(a.integral, b.integral)
    assert torch.equal(a.h, b.h)


def test_enforce_convergence_with_take_gradient_raises():
    """True with take_gradient=True raises before any call of f."""
    calls = []

    def f(t, *args):
        calls.append(1)
        return _cancelling(t)

    with pytest.raises(ValueError, match=r"take_gradient=True.*twice"):
        _run(_solver(), f, take_gradient=True, enforce_convergence=True)
    assert calls == []


@pytest.mark.parametrize("value", [1, "yes"])
def test_enforce_convergence_rejects_non_bool(value):
    """A value that is neither None nor a bool raises TypeError."""
    with pytest.raises(TypeError, match="enforce_convergence must be True or False"):
        _run(_solver(), _cancelling, take_gradient=False, enforce_convergence=value)


def test_warning_suggests_enforce_convergence(caplog):
    """With the re-check turned off, the warning names the argument."""
    torch.manual_seed(0)
    with caplog.at_level(logging.WARNING, logger="padaquad"):
        _run(
            _solver(),
            _cancelling_peak,
            take_gradient=False,
            enforce_convergence=False,
        )
    assert "enforce_convergence=True" in caplog.text


# ---------------------------------------------------------------------------
# E. A fixed error_integral_reference is dropped once every panel is accepted
# ---------------------------------------------------------------------------
# With reference 1.0 and the total integral 0, the loop's tolerance
# rtol * 1.0 is far looser than the final one (atol), so panels accepted against
# the reference fail against the final integral.


def _spy_evaluated(solver):
    """Count each evaluated subinterval, keyed by its first and last node."""
    seen = collections.Counter()
    evaluate = solver._evaluate_f_on_mesh

    def spy(*args, **kwargs):
        out = evaluate(*args, **kwargs)
        nodes = out[0].detach()
        seen.update(zip(nodes[:, 0, 0].tolist(), nodes[:, -1, 0].tolist(), strict=True))
        return out

    solver._evaluate_f_on_mesh = spy
    return seen


@pytest.mark.parametrize("max_batch", [MAX_BATCH, 7, 3])
@pytest.mark.parametrize("trade_speed_for_memory", [True, False])
@pytest.mark.parametrize("max_adaptive_splits", [None, 4])
def test_switch_never_evaluates_a_subinterval_twice(
    trade_speed_for_memory, max_adaptive_splits, max_batch
):
    """The panels that fail when the reference is dropped are split from their
    stored errors, never evaluated again (f can be expensive).

    Batch sizes that are not multiples of C (7) or below it (3) make a call of
    f end inside a panel and the next call finish it; counting the points
    passed to f checks that no partly evaluated panel is evaluated again
    either, with the values on or off the solver's device.
    """
    solver = _solver()
    seen = _spy_evaluated(solver)
    n_points = [0]

    def f(t, *args):
        n_points[0] += t.shape[0]
        return _cancelling(t)

    torch.manual_seed(0)
    _run(
        solver,
        f,
        take_gradient=False,
        trade_speed_for_memory=trade_speed_for_memory,
        max_batch=max_batch,
        error_integral_reference=1.0,
        max_adaptive_splits=max_adaptive_splits,
    )
    assert len(seen) > 0
    assert max(seen.values()) == 1
    # C points per panel, and no other call of f.
    assert n_points[0] == solver.C * len(seen)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=needs_cuda)])
@pytest.mark.parametrize("trade_speed_for_memory", [True, False])
def test_too_large_fixed_reference_converges(device, trade_speed_for_memory):
    """Once the reference is dropped, the failing panels are refined until
    every panel meets the final integral's tolerance. On CUDA the record's
    nodes stay on the CPU (result_device) while the masks and the mesh are on
    the GPU. Each device is compared with its own run without enforcement:
    the random starting mesh differs between devices for the same seed."""
    runs = []
    for enforce in (False, None):
        torch.manual_seed(0)
        result, _ = _run(
            _solver(device),
            _cancelling,
            take_gradient=False,
            trade_speed_for_memory=trade_speed_for_memory,
            error_integral_reference=1.0,
            enforce_convergence=enforce,
        )
        runs.append(result)
    off, on = runs
    assert off.converged is False  # today's behavior, kept by False
    assert on.converged is True
    assert abs(float(on.integral.reshape(-1)[0])) < 1e-5
    assert on.h.numel() > off.h.numel()


def test_switch_respects_split_cap(caplog):
    """A failing panel at max_adaptive_splits is not split when the reference
    is dropped; the warning then names the cap, not the dropped reference."""
    torch.manual_seed(0)
    off, _ = _run(
        _solver(),
        _cancelling,
        take_gradient=False,
        error_integral_reference=1.0,
        max_adaptive_splits=4,
        enforce_convergence=False,
    )
    torch.manual_seed(0)
    with caplog.at_level(logging.WARNING, logger="padaquad"):
        on, _ = _run(
            _solver(),
            _cancelling,
            take_gradient=False,
            error_integral_reference=1.0,
            max_adaptive_splits=4,
        )
    assert on.converged is False
    assert on.h.numel() > off.h.numel()  # the switch-over split something
    last = caplog.records[-1].getMessage()  # the enforced run's warning
    assert "max_adaptive_splits" in last
    assert "error_integral_reference" not in last


def test_switch_vector_failure_fraction():
    """Each output component is judged against its own final integral: the
    run fails without enforcement and converges with it."""
    runs = []
    for enforce in (False, None):
        torch.manual_seed(0)
        result, _ = _run(
            _solver(error_norm="failure_fraction"),
            _vector_cancelling,
            take_gradient=False,
            error_integral_reference=torch.tensor([1.0, 1.0], dtype=torch.float64),
            enforce_convergence=enforce,
        )
        runs.append(result)
    off, on = runs
    assert off.converged is False
    assert on.converged is True  # |integral of component 1| = 0.335 < 1
    assert torch.allclose(on.integral, _vector_truth(), atol=1e-5)


def test_switch_with_nonfinite_terminates():
    """A NaN integral makes every tolerance non-finite; such panels are
    accepted, never split, so dropping the reference splits nothing."""

    def f(t, *args):
        return torch.where(t > 0.9, torch.nan, _cancelling(t))

    solver = _solver(runtime_checks=False)
    n_split = []  # one entry per call: how many recorded panels it splits
    find = solver._failed_record_positions

    def spy(*args, **kwargs):
        out = find(*args, **kwargs)
        n_split.append(out[0].numel())
        return out

    solver._failed_record_positions = spy
    torch.manual_seed(0)
    result, _ = _run(solver, f, take_gradient=False, error_integral_reference=1.0)
    assert result.converged is False
    # The reference was dropped exactly once (Step 4b stays off while it is
    # fixed), and nothing was split.
    assert n_split == [0]


def _switch_log(caplog, reference, max_adaptive_splits=None):
    """The 'reference dropped' log lines of one run with the given reference."""
    caplog.clear()
    torch.manual_seed(0)
    with caplog.at_level(logging.INFO, logger="padaquad"):
        _run(
            _solver(),
            _cancelling,
            take_gradient=False,
            error_integral_reference=reference,
            max_adaptive_splits=max_adaptive_splits,
        )
    return [
        r.getMessage()
        for r in caplog.records
        if "error_integral_reference dropped" in r.getMessage()
    ]


_SWITCH_COUNTS = re.compile(
    r"(\d+) of (\d+) accepted steps fail against the integral; (\d+) of them"
)


@pytest.mark.parametrize("max_adaptive_splits", [None, 4, 0])
def test_switch_logs_the_split(caplog, max_adaptive_splits):
    """Dropping the reference logs how many accepted panels fail and how many
    of them are split (those below the cap), so the extra calls of f are
    explained; it is logged even when the cap leaves nothing to split. With
    reference 1.0 and the integral 0 every recorded panel fails."""
    (message,) = _switch_log(caplog, 1.0, max_adaptive_splits)
    n_fail, n_accepted, n_split = map(int, _SWITCH_COUNTS.search(message).groups())
    assert n_fail == n_accepted > 0
    if max_adaptive_splits is None:
        assert n_split == n_fail
    elif max_adaptive_splits == 0:
        assert n_split == 0
    else:
        assert 0 < n_split < n_fail


def test_switch_logs_nothing_when_none_fails(caplog):
    """A reference no larger than the integral leaves nothing to split."""
    assert _switch_log(caplog, 0.0) == []


@pytest.mark.parametrize("enforce_convergence", [None, False])
def test_warning_with_take_gradient_names_both_settings(caplog, enforce_convergence):
    """With take_gradient=True the remedy must also say to leave
    enforce_convergence on: take_gradient=False alone does nothing for a call
    that passed enforce_convergence=False."""
    torch.manual_seed(0)
    with caplog.at_level(logging.WARNING, logger="padaquad"):
        _run(
            _solver(),
            _cancelling,
            take_gradient=True,
            enforce_convergence=enforce_convergence,
        )
    assert (
        "pass take_gradient=False with enforce_convergence None or True" in caplog.text
    )


# ---------------------------------------------------------------------------
# F. Result fields stay exact when accepted panels are removed
# ---------------------------------------------------------------------------


def _signed_error_sum(solver, result, f):
    """Sum of the returned panels' signed error estimates, recomputed by
    evaluating f at each panel's nodes (from the widths h; the returned nodes
    share panel endpoints, so they cannot be split back into panels)."""
    h = result.h.to(solver.device)
    left = T_INIT.to(solver.device) + torch.cumsum(h, 0) - h
    c = solver.method.tableau.c.to(solver.device)
    nodes = left[:, None, :] + c[None, :, None] * h[:, None, :]
    y = f(nodes.reshape(-1, 1)).reshape(nodes.shape[0], nodes.shape[1], -1)
    zero = torch.zeros(1, dtype=torch.float64, device=solver.device)
    return solver._calculate_integral(nodes, y, left, left + h, y0=zero).integral_error


@pytest.mark.parametrize("reference", [None, 1.0])
def test_integral_error_exact_after_removals(reference):
    """integral_error is the signed sum over the returned panels, also after
    the re-check (no reference) or the dropped reference (1.0) removed
    accepted panels (subtracting |e| of a removed panel was off by up to 2|e|).
    """
    solver = _solver()
    n_removed = []
    remove = solver._remove_failed_record_panels

    def spy(record, keep, *args, **kwargs):
        n_removed.append(int((~keep).sum()))
        return remove(record, keep, *args, **kwargs)

    solver._remove_failed_record_panels = spy
    torch.manual_seed(0)
    result, _ = _run(
        solver,
        _cancelling_peak,
        take_gradient=False,
        error_integral_reference=reference,
    )
    assert sum(n_removed) > 0
    expected = _signed_error_sum(solver, result, _cancelling_peak)
    scale = float(result.mesh_quadrature_errors.abs().sum())
    assert abs(float(result.integral_error[0]) - float(expected[0])) < 1e-9 * scale


@pytest.mark.parametrize("reference", [None, 1.0])
def test_custom_loss_exact_after_removals(reference):
    """A custom loss linear in the integral, and its gradient, equal the loss of
    the returned integral after accepted panels were removed: the removed
    panels' loss is subtracted, as their integral is.

    f = theta sin(2 pi t) + 0.3 theta^2 t integrates to 0.15 theta^2 over
    [0, 1]; with loss = 2 * integral and theta = 1: loss 0.3, gradient 0.6.
    """
    theta = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)

    def f(t, *args):
        return theta * _cancelling(t) + 0.3 * theta**2 * t

    torch.manual_seed(0)
    result, _ = _run(
        _solver(),
        f,
        take_gradient=False,
        error_integral_reference=reference,
        loss_fxn=lambda r: 2.0 * r.integral.sum(),
    )
    assert result.converged is True
    assert abs(float(result.loss) - 2.0 * float(result.integral.sum())) < 1e-12
    assert abs(float(result.loss) - 0.3) < 1e-6
    result.loss.backward()
    assert abs(float(theta.grad[0]) - 0.6) < 1e-6


def test_nonfinite_warning_names_runtime_checks(caplog):
    """When NaN/Inf values make the run fail, calling again cannot help: the
    warning points at the integrand (runtime_checks=True) instead."""

    def f(t, *args):
        return torch.where(t > 0.9, torch.nan, _cancelling(t))

    torch.manual_seed(0)
    with caplog.at_level(logging.WARNING, logger="padaquad"):
        _run(_solver(runtime_checks=False), f, take_gradient=False)
    assert "runtime_checks=True" in caplog.text
    assert "call again" not in caplog.text


@pytest.mark.parametrize(
    "reference",
    [
        torch.tensor([1.0, 1.0], dtype=torch.float64),
        torch.tensor([[1.0]], dtype=torch.float64),
    ],
    ids=["two-values-for-D=1", "2-d"],
)
@pytest.mark.parametrize("take_gradient", [False, True])
def test_reference_shape_is_validated(reference, take_gradient):
    """A reference must be a number, or a tensor of shape [] , [1] or [D];
    another shape used to broadcast silently and change the mesh. D is known
    once f has run, so the error comes in the first batch, before any
    subinterval is judged or a gradient is written, and f is called on no
    other batch."""
    w = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    sizes = []

    def f(t, *args):
        sizes.append(len(t))
        return w * _cancelling(t)

    solver = _solver()
    with pytest.raises(ValueError, match=r"error_integral_reference.*\[D\] = \[1\]"):
        _run(
            solver,
            f,
            take_gradient=take_gradient,
            error_integral_reference=reference,
        )
    assert sum(sizes) <= 11 * solver.C  # at most the first pass, 11 subintervals
    assert w.grad is None
