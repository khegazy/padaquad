"""Unit tests for the vector-error machinery, exercised on float32 and float64.

These target the pieces added with the ``error_norm`` schemes:

  - ``_reduce_norm``           (scipy-style norm reductions over the D axis)
  - ``_round_floor``           (machine-precision tolerance floor)
  - ``_compute_error_ratios``  (norm vs failure_fraction families, both modes)
  - ``_accept_reject_masks``   (keep/split decision)

The focus is subtle, dtype-sensitive behavior that a coarse end-to-end test
would miss:

  - each norm reduces correctly *and preserves the input dtype*;
  - the rounding floor scales with ``finfo(dtype).eps`` -- so the
    floor-as-tolerance crossover happens at a far larger tolerance in float32
    than float64, which can flip a panel's accept/reject decision;
  - the norm family's strict ``error_ratio < 1`` threshold (exactly 1 splits);
  - the failure-fraction boundary relies on a dtype-scaled epsilon, without
    which the float32 representation of e.g. ``1/3`` would spuriously fail an
    equal tolerance;
  - non-finite (NaN/Inf) panels are always accepted in both families.
"""

from __future__ import annotations

import math

import pytest
import torch
from _helpers import make_solver_for_unit_test, needs_cuda

from padaquad import adaptive_quadrature

DTYPES = [torch.float32, torch.float64]
DTYPE_IDS = ["f32", "f64"]


def _solver(
    dtype,
    error_norm="2",
    mesh_failure_tolerance=0.0,
    atol=1e-3,
    rtol=1e-3,
    use_absolute_error_ratio=True,
):
    return make_solver_for_unit_test(
        atol=atol,
        rtol=rtol,
        dtype=dtype,
        error_norm=error_norm,
        mesh_failure_tolerance=mesh_failure_tolerance,
        use_absolute_error_ratio=use_absolute_error_ratio,
    )


def _close(dtype):
    """allclose tolerance appropriate for the dtype."""
    return 1e-5 if dtype == torch.float32 else 1e-12


# ---------------------------------------------------------------------------
# _reduce_norm
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
class TestReduceNormDtype:
    def test_each_norm_value(self, dtype):
        s = _solver(dtype)
        x = torch.tensor([[3.0, 4.0]], dtype=dtype)  # [1, 2]
        atol = _close(dtype)
        assert torch.allclose(
            s._reduce_norm(x, "2"), torch.tensor([5.0], dtype=dtype), atol=atol
        )
        assert torch.allclose(
            s._reduce_norm(x, "max"), torch.tensor([4.0], dtype=dtype), atol=atol
        )
        assert torch.allclose(
            s._reduce_norm(x, "rms"),
            torch.sqrt(torch.tensor([12.5], dtype=dtype)),
            atol=atol,
        )

    def test_dtype_preserved(self, dtype):
        s = _solver(dtype)
        x = torch.tensor([[3.0, 4.0], [1.0, 2.0]], dtype=dtype)
        for norm in ("2", "max", "rms"):
            assert s._reduce_norm(x, norm).dtype == dtype
        assert s._reduce_norm(x, lambda z: z.sum(dim=-1)).dtype == dtype

    def test_reduces_only_last_axis(self, dtype):
        s = _solver(dtype)
        x = torch.zeros(2, 4, 3, dtype=dtype)
        for norm in ("2", "max", "rms"):
            assert s._reduce_norm(x, norm).shape == (2, 4)

    def test_max_uses_abs(self, dtype):
        s = _solver(dtype)
        x = torch.tensor([[-7.0, 4.0]], dtype=dtype)
        assert torch.allclose(
            s._reduce_norm(x, "max"), torch.tensor([7.0], dtype=dtype)
        )

    def test_1d_equivalent_to_abs(self, dtype):
        s = _solver(dtype)
        x = torch.tensor([[3.0], [-4.0]], dtype=dtype)
        expected = torch.tensor([3.0, 4.0], dtype=dtype)
        for norm in ("2", "max", "rms"):
            assert torch.allclose(s._reduce_norm(x, norm), expected)

    def test_reads_self_error_norm_when_none(self, dtype):
        s = _solver(dtype, error_norm="max")
        x = torch.tensor([[-7.0, 4.0]], dtype=dtype)
        assert torch.allclose(s._reduce_norm(x), torch.tensor([7.0], dtype=dtype))

    def test_unknown_norm_raises(self, dtype):
        s = _solver(dtype)
        with pytest.raises(ValueError, match="error_norm"):
            s._reduce_norm(torch.zeros(1, 2, dtype=dtype), "bogus")

    @pytest.mark.parametrize(
        ("norm", "got"),
        [
            (lambda z: z.norm(dim=-1, keepdim=True), r"tensor of shape \[3, 1\]"),
            (lambda z: z.norm(), r"tensor of shape \[\]"),
            (lambda z: z.norm(dim=-1).tolist(), "list"),
            (lambda z: z.norm(dim=-1).to("meta"), "on meta"),
        ],
        ids=["keepdim", "all-rows", "list", "device"],
    )
    def test_callable_output_checked(self, dtype, norm, got):
        """A callable that does not return one number per row on the input's
        device raises ValueError naming error_norm, the shape
        expected and what it returned (an [N, 1] output failed later with
        "Index has to be a vector/scalar")."""
        s = _solver(dtype)
        with pytest.raises(
            ValueError, match=rf"error_norm.*\[3\]; it returned a .*{got}"
        ):
            s._reduce_norm(torch.ones(3, 2, dtype=dtype), norm)

    def test_callable_output_checked_on_the_integral(self, dtype):
        """The integral [D] reduces to one number, shape []: a callable that
        keeps the axis raises there too."""
        s = _solver(dtype)
        with pytest.raises(ValueError, match=r"one of shape \[\]"):
            s._reduce_norm(
                torch.ones(2, dtype=dtype), lambda z: z.norm(dim=-1, keepdim=True)
            )

    def test_callable_integer_output_accepted(self, dtype):
        """A callable may return integers (here the number of components above
        1e-12, which worked before the output was checked): the ratios divide
        them by a floating-point tolerance, so the integral, the error ratios
        and the state's mesh equal those of the same norm cast to the dtype,
        bit for bit."""
        outputs = []
        for cast in (False, True):
            s = _solver(
                dtype,
                error_norm=lambda z, cast=cast: (
                    (z.abs() > 1e-12).sum(-1).to(z.dtype if cast else torch.long)
                ),
            )
            torch.manual_seed(0)
            result, state = s.integrate(
                lambda t: torch.cat([torch.sin(3 * t), torch.cos(5 * t)], -1),
                mesh_init=torch.tensor([0.0], dtype=dtype),
                mesh_final=torch.tensor([1.0], dtype=dtype),
                take_gradient=False,
            )
            outputs.append((result.integral, result.error_ratios, state.mesh))
        for integer, cast in zip(*outputs, strict=True):
            assert torch.equal(integer, cast)

    def test_callable_output_checked_in_integrate(self, dtype):
        """Through integrate, the first callable output with the wrong shape
        raises ValueError, before any subinterval is judged."""
        s = _solver(dtype, error_norm=lambda z: z.norm(dim=-1, keepdim=True))
        with pytest.raises(ValueError, match="A callable error_norm must reduce"):
            s.integrate(
                lambda t: torch.cat([torch.sin(t), torch.cos(t)], -1),
                mesh_init=torch.tensor([0.0], dtype=dtype),
                mesh_final=torch.tensor([1.0], dtype=dtype),
                take_gradient=False,
            )


# ---------------------------------------------------------------------------
# _round_floor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
class TestRoundFloorDtype:
    def test_value_and_dtype(self, dtype):
        s = _solver(dtype)
        mq = torch.tensor([[2.0], [-4.0]], dtype=dtype)
        eps = torch.finfo(dtype).eps
        expected = 50.0 * eps * torch.tensor([[2.0], [4.0]], dtype=dtype)
        floor = s._round_floor(mq)
        assert floor.dtype == dtype
        assert torch.allclose(floor, expected)


def test_float32_floor_exceeds_float64_floor():
    """The rounding floor is dtype-sensitive: float32's eps is ~9 orders of
    magnitude larger, so for the same |s_k| the float32 floor dominates a much
    larger tolerance band."""
    mq32 = torch.tensor([[1.0]], dtype=torch.float32)
    mq64 = torch.tensor([[1.0]], dtype=torch.float64)
    floor32 = _solver(torch.float32)._round_floor(mq32).item()
    floor64 = _solver(torch.float64)._round_floor(mq64).item()
    assert floor32 > floor64
    assert floor32 > 1e-7  # ~5.96e-6
    assert floor64 < 1e-12  # ~1.11e-14


# ---------------------------------------------------------------------------
# _compute_error_ratios: norm family
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
class TestErrorRatiosNormDtype:
    def test_uses_same_norm_for_error_and_integral(self, dtype):
        """tol is built from the *same* norm as the error: e=[1,0], I=[3,4]
        gives 1/5 under '2' but 1/4 under 'max'."""
        e = torch.tensor([[1.0, 0.0]], dtype=dtype)
        integral = torch.tensor([3.0, 4.0], dtype=dtype)
        atol = _close(dtype)

        s2 = _solver(dtype, error_norm="2", atol=0.0, rtol=1.0)
        r2, _, per_dim2 = s2._compute_error_ratios(
            mesh_quadrature_errors=e, integral=integral
        )
        assert per_dim2 is None
        assert math.isclose(r2[0].item(), 1.0 / 5.0, rel_tol=10 * atol)

        smax = _solver(dtype, error_norm="max", atol=0.0, rtol=1.0)
        rmax, _, _ = smax._compute_error_ratios(
            mesh_quadrature_errors=e, integral=integral
        )
        assert math.isclose(rmax[0].item(), 1.0 / 4.0, rel_tol=10 * atol)

    def test_dtype_preserved(self, dtype):
        s = _solver(dtype)
        e = torch.tensor([[1e-3, 2e-3], [3e-3, 4e-3]], dtype=dtype)
        integral = torch.tensor([1.0, 1.0], dtype=dtype)
        r, r2, _ = s._compute_error_ratios(
            mesh_quadrature_errors=e,
            integral=integral,
            pair_errors=e[:-1].abs() + e[1:].abs(),
        )
        assert r.dtype == dtype
        assert r2.dtype == dtype

    def test_floor_crossover_flips_decision_by_dtype(self, dtype):
        """With a tolerance below the float32 floor but above the float64 floor,
        the *same* inputs are accepted in float32 (floor caps the tolerance) but
        rejected in float64 (the real tolerance bites)."""
        s = _solver(dtype, error_norm="2", atol=1e-10, rtol=1e-10)
        e = torch.tensor([[1e-8]], dtype=dtype)
        mq = torch.tensor([[1.0]], dtype=dtype)
        integral = torch.tensor([1.0], dtype=dtype)
        r, _, _ = s._compute_error_ratios(
            mesh_quadrature_errors=e, mesh_quadratures=mq, integral=integral
        )
        eps = torch.finfo(dtype).eps
        floor = 50.0 * eps * 1.0
        tol = max(1e-10, 1e-10 * 1.0)
        effective_tol = max(tol, floor)
        assert math.isclose(r[0].item(), 1e-8 / effective_tol, rel_tol=1e-4)
        if dtype == torch.float32:
            assert r[0].item() < 1.0  # floor caps tol -> accepted
        else:
            assert r[0].item() > 1.0  # real tol bites -> rejected

    def test_no_floor_without_mesh_quadratures(self, dtype):
        """Omitting mesh_quadratures disables the floor (ratio = err/tol)."""
        s = _solver(dtype, error_norm="2", atol=1e-10, rtol=1e-10)
        e = torch.tensor([[1e-8]], dtype=dtype)
        integral = torch.tensor([1.0], dtype=dtype)
        r, _, _ = s._compute_error_ratios(mesh_quadrature_errors=e, integral=integral)
        assert math.isclose(r[0].item(), 1e-8 / max(1e-10, 1e-10 * 1.0), rel_tol=1e-4)


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
class TestErrorRatiosCumulativeDtype:
    def test_cumulative_denominator_grows(self, dtype):
        """Cumulative mode: constant per-step error gives monotonically
        decreasing ratios as the running integral grows."""
        s = _solver(
            dtype, error_norm="2", atol=1e-8, rtol=1e-8, use_absolute_error_ratio=False
        )
        n = 6
        e = torch.full((n, 1), 1e-9, dtype=dtype)
        mq = torch.full((n, 1), 0.1, dtype=dtype)
        r, r2, _ = s._compute_error_ratios(
            mesh_quadrature_errors=e, mesh_quadratures=mq, pair_errors=2 * e[1:]
        )
        assert r.dtype == dtype
        assert torch.all(r[1:] <= r[:-1] + _close(dtype))
        assert r2.shape == (n - 1,)

    def test_missing_quadratures_raises(self, dtype):
        s = _solver(dtype, use_absolute_error_ratio=False)
        with pytest.raises(ValueError, match="Must give"):
            s._compute_error_ratios(
                mesh_quadrature_errors=torch.tensor([[1e-3]], dtype=dtype)
            )


# ---------------------------------------------------------------------------
# _compute_error_ratios: failure_fraction family
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
class TestFailureFractionRatiosDtype:
    def test_fraction_and_per_dim(self, dtype):
        s = _solver(dtype, error_norm="failure_fraction", atol=0.0, rtol=1.0)
        # tol = |I_d| per element; ratios [2, 0.5, 0.5] -> one failure -> 1/3.
        e = torch.tensor([[2.0, 0.5, 0.5], [0.5, 0.5, 0.5]], dtype=dtype)
        integral = torch.tensor([1.0, 1.0, 1.0], dtype=dtype)
        frac, two_step, per_dim = s._compute_error_ratios(
            mesh_quadrature_errors=e, integral=integral, pair_errors=e[:-1] + e[1:]
        )
        assert frac.dtype == dtype
        assert per_dim.shape == (2, 3)
        assert torch.allclose(
            frac, torch.tensor([1.0 / 3.0, 0.0], dtype=dtype), atol=_close(dtype)
        )
        assert two_step.shape == (1,)

    def test_rounding_limited_element_not_a_failure(self, dtype):
        """An element whose error is at/below its rounding floor must not count
        as a failure even when the requested tolerance is far below it."""
        s = _solver(dtype, error_norm="failure_fraction", atol=1e-30, rtol=1e-30)
        # Element 0 error (1e-16) is below its floor 50*eps*|s_k| for both
        # dtypes (~1.1e-14 f64, ~6e-6 f32) -> rounding-limited -> not a failure.
        # Element 1 genuinely fails (large error vs tiny tol & tiny floor).
        e = torch.tensor([[1e-16, 10.0]], dtype=dtype)
        mq = torch.tensor([[1.0, 1e-12]], dtype=dtype)
        integral = torch.tensor([1.0, 1.0], dtype=dtype)
        frac, _, _ = s._compute_error_ratios(
            mesh_quadrature_errors=e, mesh_quadratures=mq, integral=integral
        )
        # Only element 1 fails -> fraction 1/2.
        assert math.isclose(frac[0].item(), 0.5, rel_tol=_close(dtype))


# ---------------------------------------------------------------------------
# _accept_reject_masks: norm family
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
class TestAcceptRejectMasksNorm:
    def test_strict_threshold(self, dtype):
        """error_ratio < 1 keeps; exactly 1.0 splits."""
        s = _solver(dtype, error_norm="2")
        ratios = torch.tensor([0.999, 1.0, 1.001], dtype=dtype)
        keep, remove, _ = s._accept_reject_masks(ratios, None)
        assert keep.tolist() == [True, False, False]
        assert remove.tolist() == [False, True, True]

    def test_nonfinite_kept(self, dtype):
        s = _solver(dtype, error_norm="2")
        ratios = torch.tensor(
            [float("inf"), float("-inf"), float("nan"), 0.5], dtype=dtype
        )
        keep, _, _ = s._accept_reject_masks(ratios, None)
        assert keep.tolist() == [True, True, True, True]

    def test_masks_are_bool_and_complementary(self, dtype):
        s = _solver(dtype, error_norm="max")
        ratios = torch.tensor([0.5, 2.0, float("nan")], dtype=dtype)
        keep, remove, _ = s._accept_reject_masks(ratios, None)
        assert keep.dtype == torch.bool
        assert remove.dtype == torch.bool
        assert torch.equal(remove, ~keep)
        assert not torch.any(keep & remove)
        assert torch.all(keep | remove)

    def test_callable_error_norm_uses_norm_branch(self, dtype):
        """A callable error_norm must route through the norm branch (ratio < 1),
        never the failure-fraction branch (which would dereference per_dim)."""
        s = _solver(dtype, error_norm=lambda x: torch.sqrt((x**2).sum(dim=-1)))
        ratios = torch.tensor([0.5, 1.5], dtype=dtype)
        keep, _, _ = s._accept_reject_masks(ratios, None)  # per_dim None must be ok
        assert keep.tolist() == [True, False]


# ---------------------------------------------------------------------------
# _accept_reject_masks: failure_fraction family
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
class TestAcceptRejectMasksFailure:
    def _make(self, dtype, mft):
        return _solver(
            dtype,
            error_norm="failure_fraction",
            mesh_failure_tolerance=mft,
            atol=0.0,
            rtol=1.0,
        )

    def test_tol_zero_any_failure_splits(self, dtype):
        s = self._make(dtype, mft=0.0)
        # fractions 0, 1/3, 1 over D=3.
        e = torch.tensor(
            [[0.5, 0.5, 0.5], [2.0, 0.5, 0.5], [2.0, 2.0, 2.0]], dtype=dtype
        )
        integral = torch.tensor([1.0, 1.0, 1.0], dtype=dtype)
        frac, _, per_dim = s._compute_error_ratios(
            mesh_quadrature_errors=e, integral=integral
        )
        keep, remove, _ = s._accept_reject_masks(frac, per_dim)
        assert keep.tolist() == [True, False, False]
        assert remove.tolist() == [False, True, True]

    def test_third_boundary_relies_on_dtype_epsilon(self, dtype):
        """fraction == mesh_failure_tolerance must be ACCEPTED. With D=3 and one
        failure the fraction is 1/3, whose float32 value rounds slightly above
        1/3; only the dtype-scaled epsilon in the mask keeps it accepted."""
        s = self._make(dtype, mft=1.0 / 3.0)
        e = torch.tensor([[2.0, 0.5, 0.5]], dtype=dtype)
        integral = torch.tensor([1.0, 1.0, 1.0], dtype=dtype)
        frac, _, per_dim = s._compute_error_ratios(
            mesh_quadrature_errors=e, integral=integral
        )
        keep, _, _ = s._accept_reject_masks(frac, per_dim)
        assert keep.tolist() == [True]

    def test_half_tolerance_D2(self, dtype):
        s = self._make(dtype, mft=0.5)
        # D=2: fractions 0, 0.5, 1.
        e = torch.tensor([[0.5, 0.5], [2.0, 0.5], [2.0, 2.0]], dtype=dtype)
        integral = torch.tensor([1.0, 1.0], dtype=dtype)
        frac, _, per_dim = s._compute_error_ratios(
            mesh_quadrature_errors=e, integral=integral
        )
        keep, _, _ = s._accept_reject_masks(frac, per_dim)
        assert keep.tolist() == [True, True, False]

    def test_nonfinite_panel_always_kept(self, dtype):
        """A panel with any NaN/Inf element is kept even if its finite elements
        would otherwise push the failure fraction past the tolerance."""
        s = self._make(dtype, mft=0.0)
        e = torch.tensor([[float("nan"), 2.0, 2.0]], dtype=dtype)
        integral = torch.tensor([1.0, 1.0, 1.0], dtype=dtype)
        frac, _, per_dim = s._compute_error_ratios(
            mesh_quadrature_errors=e, integral=integral
        )
        # Two finite elements fail -> fraction 2/3 > mft, but the NaN forces keep.
        keep, _, _ = s._accept_reject_masks(frac, per_dim)
        assert keep.tolist() == [True]

    def test_masks_complementary(self, dtype):
        s = self._make(dtype, mft=0.5)
        e = torch.tensor([[0.5, 0.5], [2.0, 2.0]], dtype=dtype)
        integral = torch.tensor([1.0, 1.0], dtype=dtype)
        frac, _, per_dim = s._compute_error_ratios(
            mesh_quadrature_errors=e, integral=integral
        )
        keep, remove, _ = s._accept_reject_masks(frac, per_dim)
        assert keep.dtype == torch.bool
        assert torch.equal(remove, ~keep)


# ---------------------------------------------------------------------------
# _compute_error_ratios: merge_prediction (added to the pair ratio's numerator)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("error_norm", ["2", "max", "failure_fraction"])
@pytest.mark.parametrize("absolute", [True, False], ids=["absolute", "cumulative"])
def test_pair_errors_set_only_the_pair_ratio(dtype, error_norm, absolute):
    """The pair errors are the numerator of the pair ratio of both error-norm
    families, in absolute and cumulative mode, and change nothing else: the
    per-subinterval ratios and the pair tolerance (including its rounding
    floor) are the same with any pair errors and without them (then no pair
    ratio is computed), bit for bit. A merge prediction of twice the summed
    errors, added as _get_optimal_mesh adds it, triples the pair ratio (every
    norm here scales with its argument)."""
    s = _solver(
        dtype,
        error_norm=error_norm,
        atol=1e-12,
        rtol=1e-6,
        use_absolute_error_ratio=absolute,
    )
    # D = 2; contributions with opposite signs and one tiny one, so that the
    # rounding floor and the cumulative tolerance both vary along the mesh.
    q = torch.tensor([[1.0, 2.0], [-0.999, -1.998], [1e-14, 0.5]], dtype=dtype)
    e = torch.tensor([[1e-8, 3e-8], [2e-8, 1e-8], [5e-9, 4e-9]], dtype=dtype)
    kwargs = {
        "mesh_quadrature_errors": e,
        "mesh_quadratures": q,
        "integral": q.sum(0) if absolute else None,
    }
    summed = e[:-1].abs() + e[1:].abs()
    ratio, pair, per_dim = s._compute_error_ratios(**kwargs, pair_errors=0 + summed)
    ratio3, pair3, per_dim3 = s._compute_error_ratios(
        **kwargs, pair_errors=2 * summed + e[:-1].abs() + e[1:].abs()
    )
    ratio0, pair0, per_dim0 = s._compute_error_ratios(**kwargs)
    assert pair0 is None
    for r in (ratio3, ratio0):
        assert torch.equal(r, ratio)
    for d in (per_dim3, per_dim0):
        assert (d is None) == (per_dim is None)
        if per_dim is not None:
            assert torch.equal(d, per_dim)
    assert torch.allclose(pair3, 3 * pair, rtol=_close(dtype), atol=0)


def _cubic_norm(x):
    """A callable error_norm: the 3-norm of each row."""
    return x.abs().pow(3).sum(-1).pow(1.0 / 3.0)


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize(
    ("error_norm", "mesh_failure_tolerance"),
    [
        ("2", 0.0),
        ("max", 0.0),
        ("rms", 0.0),
        (_cubic_norm, 0.0),
        ("failure_fraction", 0.0),
        ("failure_fraction", 0.4),
    ],
    ids=["2", "max", "rms", "callable", "ff", "ff0.4"],
)
@pytest.mark.parametrize("absolute", [True, False], ids=["absolute", "cumulative"])
def test_record_is_judged_by_the_numbers_it_was_accepted_with(
    dtype, error_norm, mesh_failure_tolerance, absolute
):
    """The re-check and the final check (_record_error_check) judge a recorded
    subinterval with the reduced error and rounding floor the batch computed
    (_reduced_errors, kept as the record's reduced_errors), so against the
    same reference they give the batch's error ratios and masks bit for bit,
    in every error_norm, both modes, both dtypes, with a NaN row and with
    rows near and far below the rounding floor. "failure_fraction" keeps no
    reduced values: its tolerance is per component, so it is judged from the
    arrays, and given values are ignored. A record without them is judged
    from its arrays, here with the same result."""
    s = _solver(
        dtype,
        error_norm=error_norm,
        mesh_failure_tolerance=mesh_failure_tolerance,
        atol=1e-9,
        rtol=1e-6,
        use_absolute_error_ratio=absolute,
    )
    q = torch.tensor(
        [[1.0, 2.0, -0.5], [-0.999, -1.998, 0.3], [1e-14, 0.5, 2.0], [0.1, 0.2, 0.3]],
        dtype=dtype,
    )
    e = torch.tensor(
        [[1e-8, 3e-6, 2e-7], [2e-8, 1e-8, 5e-6], [5e-9, float("nan"), 1e-9], [0.0] * 3],
        dtype=dtype,
    )
    integral = q.sum(0)
    cum = None if absolute else torch.cumsum(q, 0)
    reduced = (
        None if s._is_failure_fraction else s._reduced_errors(e, s._round_floor(q))
    )
    batch = s._compute_error_ratios(e, q, cum, integral, reduced_errors=reduced)
    batch_masks = s._accept_reject_masks(batch[0], batch[2])
    record = {"mesh_quadratures": q, "mesh_quadrature_errors": e}
    for kept in ({"reduced_errors": reduced} if reduced is not None else {}, {}):
        ratios, reject, nonfinite = s._record_error_check(record | kept, cum, integral)
        assert torch.equal(ratios.isnan(), batch[0].isnan())
        assert torch.equal(ratios.nan_to_num(7.0), batch[0].nan_to_num(7.0))
        assert torch.equal(reject, batch_masks[1])
        assert torch.equal(nonfinite, batch_masks[2])
    assert batch_masks[2].tolist() == [False, False, True, False]
    # Given values are the computed ones, bit for bit; "failure_fraction"
    # ignores them (any values).
    given = s._compute_error_ratios(
        e,
        q,
        cum,
        integral,
        reduced_errors=torch.zeros(4, 2, dtype=dtype) if reduced is None else reduced,
    )
    plain = s._compute_error_ratios(e, q, cum, integral)
    assert torch.equal(given[0].nan_to_num(7.0), plain[0].nan_to_num(7.0))


# ---------------------------------------------------------------------------
# atol and rtol: Python floats rounded to the dtype of the values they meet
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=needs_cuda)], ids=["cpu", "cuda"]
)
@pytest.mark.parametrize(
    ("solver_dtype", "dtype"),
    [
        (torch.float32, torch.float32),
        (torch.float64, torch.float64),
        (torch.float32, torch.float64),
    ],
    ids=["f32", "f64", "f32-solver-f64-values"],
)
@pytest.mark.parametrize("error_norm", ["2", "max", "failure_fraction"])
@pytest.mark.parametrize("absolute", [True, False], ids=["absolute", "cumulative"])
def test_tolerances_act_as_tensors_of_the_values_dtype(
    device, solver_dtype, dtype, error_norm, absolute
):
    """``solver.atol`` and ``solver.rtol`` are Python floats; in the error
    ratios they act as 0-d tensors of the dtype of the values they meet (an
    integrand that returns float64 to a float32 solver makes float64 values).
    The ratios equal, bit for bit, the formulas evaluated with such tensors
    and torch.maximum, for tolerances that are 0, subnormal in float32 (1e-40)
    or 0 in float32 (1e-300), and values with NaN, +-Inf, 0 and subnormals."""
    g = torch.Generator().manual_seed(0)
    scale = 10.0 ** torch.randint(-30, 5, (8, 3), generator=g)
    q = (torch.randn(8, 3, generator=g, dtype=torch.float64) * scale).to(dtype)
    q[0, 0], q[1, 1], q[2, 2] = float("nan"), float("inf"), 0.0
    q[3, 0] = torch.finfo(dtype).tiny / 4
    e = (torch.rand(8, 3, generator=g, dtype=torch.float64) * scale * 1e-6).to(dtype)
    e[4, 2], e[5, 1] = float("inf"), 0.0
    q, e = q.to(device), e.to(device)
    for atol, rtol in [(0.0, 1e-6), (1e-12, 0.0), (1e-40, 1e-5), (1e-300, 3.3e-7)]:
        s = adaptive_quadrature(
            "uniform",
            "bosh3",
            atol=atol,
            rtol=rtol,
            dtype=solver_dtype,
            device=device,
            error_norm=error_norm,
            use_absolute_error_ratio=absolute,
        )
        assert (type(s.atol), type(s.rtol)) == (float, float)
        ratio, _, per_dim = s._compute_error_ratios(
            mesh_quadrature_errors=e,
            mesh_quadratures=q,
            integral=q.sum(0) if absolute else None,
        )
        a, r = (torch.tensor(x, dtype=dtype, device=device) for x in (atol, rtol))
        # The whole integral (absolute mode) or the running one (cumulative).
        reference = q.sum(0) if absolute else torch.cumsum(q, dim=0).abs()
        floor = s._round_floor(q)
        if error_norm == "failure_fraction":
            tol = a + r * torch.abs(reference)
            expected = e / torch.maximum(tol * torch.ones_like(floor), floor)
            got = per_dim
        else:
            norm = s._reduce_norm
            tol = torch.maximum(a, r * norm(reference))
            expected = norm(e) / torch.maximum(tol, norm(floor))
            got = ratio
        assert got.dtype == expected.dtype == dtype
        assert torch.equal(got.isnan(), expected.isnan())
        assert torch.equal(got.nan_to_num(7.0), expected.nan_to_num(7.0))
