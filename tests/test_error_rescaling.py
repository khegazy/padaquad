"""QUADPACK's rescaling of the error estimate, inflate-only (``rescale_error``).

The estimate of a subinterval is raised to QUADPACK's rescaled one where that
is larger (Piessens et al. 1983, ``dqk21.f``; Gonnet 2012, Eq. (26)); the
plan is ``docs/issues/2026-11-28-quadpack-error-rescaling-plan.md``.
"""

from __future__ import annotations

import math

import pytest
import torch

import padaquad.quadrature.base as qbase
from padaquad import UNIFORM_METHODS, VARIABLE_METHODS, UniformAdaptiveQuadrature
from padaquad.quadrature.base import _rescale_error, _RK_integral

#: The methods that support rescaling (the user's decision B, 2026-11-29).
RESCALED = ("gk7", "gk15", "gk21", "gk31", "cc17", "cc33")


def _corner(t: torch.Tensor) -> torch.Tensor:
    """|100 pi cos(pi t + 0.7)|: a corner at t = (pi/2 - 0.7)/pi in [0, 1]."""
    return torch.abs(100 * math.pi * torch.cos(math.pi * t + 0.7))


def _solver(method: str = "gk21", **options: object) -> UniformAdaptiveQuadrature:
    return UniformAdaptiveQuadrature(method=method, device="cpu", **options)


# ---------------------------------------------------------------------------
# The formula
# ---------------------------------------------------------------------------


def test_rescale_error_formula():
    """E2 = max(|e|, R min(1, (200 |e| / R)^1.5)) with the sign of e."""
    R = torch.ones(5, 1, dtype=torch.float64)
    e = torch.tensor([[1e-9], [1e-5], [1e-2], [0.0], [-1e-5]], dtype=torch.float64)
    out = _rescale_error(e, R)
    assert out[0, 0] == 1e-9  # shrinking regime: unchanged (inflate-only)
    assert out[1, 0] == pytest.approx((200 * 1e-5) ** 1.5, rel=1e-15)  # raised
    assert out[2, 0] == 1.0  # saturated at R
    assert out[3, 0] == 0.0  # K = G exactly: unchanged
    assert out[4, 0] == -out[1, 0]  # the sign of K - G is kept
    # R = 0 (exactly constant values): unchanged, no division by zero
    zero_R = _rescale_error(e, torch.zeros_like(R))
    assert torch.equal(zero_R, e)
    # NaN propagates; a non-finite R leaves a finite estimate unchanged
    nan = _rescale_error(torch.tensor([[math.nan]]), torch.ones(1, 1))
    assert torch.isnan(nan).all()
    inf_R = _rescale_error(e, torch.full_like(R, math.inf))
    assert torch.equal(inf_R, e)


def test_rk_integral_deviation_rows(monkeypatch):
    """The deviation sum h sum_j |b_j| |y_j - sum_i b_i y_i|, in blocks."""
    g = torch.Generator().manual_seed(0)
    N, C, D = 37, 5, 3
    h = torch.rand(N, 1, generator=g, dtype=torch.float64)
    h[3] = 0.0  # a zero-width row: deviation 0, never NaN
    y = torch.randn(N, C, D, generator=g, dtype=torch.float64)
    b = torch.randn(N, C, 1, generator=g, dtype=torch.float64)
    y0 = torch.zeros(D, dtype=torch.float64)
    expected = h * (b.abs() * (y - (b * y).sum(1, keepdim=True)).abs()).sum(1)

    plain = _RK_integral(h, y, b, y0)
    with_dev = _RK_integral(h, y, b, y0, deviation=True)
    assert plain[2] is None
    assert torch.equal(plain[0], with_dev[0])
    assert torch.equal(plain[1], with_dev[1])
    torch.testing.assert_close(with_dev[2], expected, rtol=2e-16, atol=0)
    assert with_dev[2][3].eq(0).all()

    monkeypatch.setattr(qbase, "_BLOCK_BYTES", 3 * C * D * y.element_size())
    blocks = _RK_integral(h, y, b, y0, deviation=True)
    for x, z in zip(with_dev, blocks, strict=True):
        assert torch.equal(x, z)
    for n in (0, 1):
        out = _RK_integral(h[:n], y[:n], b[:n], y0, deviation=True)
        assert out[2].shape == (n, D)


def test_gk21_error_matches_scipy():
    """R equals SciPy's dabs and the estimate max(|K - G|, SciPy's err).

    SciPy's ``quad_vec`` applies QUADPACK's rescaling (scipy 1.17.1,
    ``scipy/integrate/_quad_vec.py``, lines 537-546); PadaQuad's inflate-only
    estimate is the larger of it and |K - G|. Cases in each regime of
    rho = |K - G| / R: shrinking (E2 keeps |K - G|), raised, saturated.
    """
    quad_vec = pytest.importorskip("scipy.integrate._quad_vec")
    gk21 = getattr(quad_vec, "_quadrature_gk21", None)
    if gk21 is None:
        pytest.skip("scipy's private _quadrature_gk21 is gone")
    method = UNIFORM_METHODS["gk21"]
    c = method.node_fractions()
    lefts = torch.linspace(-1, 1, 21, dtype=torch.float64)
    widths = torch.logspace(-3, 0, 16, dtype=torch.float64)
    a = lefts.repeat_interleave(len(widths))[:, None]
    w = widths.repeat(len(lefts))[:, None]
    nodes = (a + w * c)[..., None]  # [N, C, 1]
    regimes = {"shrinking": 0, "raised": 0, "saturated": 0}
    # (torch version for PadaQuad's nodes, float version for SciPy's)
    for f_torch, f_float in (
        (lambda t: 1.0 / (1.0 + 25.0 * t * t), lambda t: 1.0 / (1.0 + 25.0 * t * t)),
        (
            lambda t: torch.abs(torch.cos(math.pi * t + 0.7)),
            lambda t: abs(math.cos(math.pi * t + 0.7)),
        ),
    ):
        y = f_torch(nodes)
        b, b_err = method.weights(nodes)
        y0 = torch.zeros(1, dtype=torch.float64)
        _, K, R = _RK_integral(w, y, b, y0, deviation=True)
        e = _RK_integral(w, y, b_err, y0)[1]
        ours = _rescale_error(e, R).abs()
        for i in range(len(a)):
            lo, hi = float(a[i, 0]), float(a[i, 0] + w[i, 0])
            # SciPy's norm is called on |K - G| h first, then on R (dabs)
            normed: list[float] = []

            def record(x, normed=normed):
                normed.append(abs(x))
                return abs(x)

            _, err, round_err = gk21(lo, hi, f_float, record)
            plain, dabs = normed[0], normed[1]
            assert float(R[i, 0]) == pytest.approx(dabs, rel=1e-12)
            if plain == 0 or dabs == 0:  # left unchanged by both
                continue
            assert float(e[i, 0].abs()) == pytest.approx(
                plain, rel=1e-12 + 10 * 2.2e-16 * abs(float(K[i, 0])) / plain
            )
            rho = plain / dabs
            if 1e-9 <= rho <= 1e-7:
                regimes["shrinking"] += 1
            elif 1e-6 <= rho <= 1e-3:
                regimes["raised"] += 1
            elif rho >= 1 / 200:
                regimes["saturated"] += 1
            if err > round_err:
                tol = 1e-12 + 10 * 2.2e-16 * abs(float(K[i, 0])) / plain
                assert float(ours[i, 0]) == pytest.approx(max(plain, err), rel=tol)
    for regime, count in regimes.items():
        assert count >= 5, f"too few {regime} cases ({count}): the test is vacuous"


# ---------------------------------------------------------------------------
# The methods and the option
# ---------------------------------------------------------------------------


def test_supports_rescaling_flags():
    """The six methods of decision B, and no other registered method."""
    for name, method in UNIFORM_METHODS.items():
        assert method.supports_rescaling is (name in RESCALED), name
    for name, method in VARIABLE_METHODS.items():
        assert method.supports_rescaling is False, name
    # The flag survives the conversion every solver uses
    converted = UNIFORM_METHODS["gk21"].to("cpu", torch.float32)
    assert converted.supports_rescaling is True


@pytest.mark.parametrize(
    ("method", "option", "dtype", "expected"),
    [
        ("gk21", None, torch.float64, True),
        ("gk21", None, torch.float32, False),
        ("dopri5", None, torch.float64, False),
        ("cc33", None, torch.float64, True),
        ("gk21", True, torch.float32, True),
        ("gk21", False, torch.float64, False),
    ],
)
def test_rescale_error_option(method, option, dtype, expected):
    """None follows the solver's dtype; True and False force it."""
    assert _solver(method, rescale_error=option, dtype=dtype)._rescales is expected


def test_rescale_error_follows_the_call_dtype():
    """The dtype a call sets (``set_dtype_by_input``) decides None."""
    solver = _solver(max_batch=10_000)
    assert solver._rescales is True
    bounds32 = {
        "mesh_init": torch.tensor([0.0], dtype=torch.float32),
        "mesh_final": torch.tensor([1.0], dtype=torch.float32),
    }
    solver.integrate(torch.sin, take_gradient=False, **bounds32)
    assert solver.dtype == torch.float32
    assert solver._rescales is False


def test_rescale_error_validation():
    """True needs a method that supports it; the value must be a bool or None."""
    with pytest.raises(ValueError, match="gk21"):
        _solver("dopri5", rescale_error=True)
    for bad in ("yes", 1, torch.tensor(True)):
        with pytest.raises(TypeError, match="rescale_error"):
            _solver(rescale_error=bad)


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------

_MESH = torch.linspace(0, 1, 9, dtype=torch.float64)[:, None]


def _one_pass(rescale_error: bool, **options: object):
    """One pass over a fixed mesh: nothing is split, only the estimates differ."""
    result, _ = _solver(
        rescale_error=rescale_error,
        max_batch=10_000,
        max_adaptive_splits=0,
        atol=1e-8,
        rtol=0.0,
    ).integrate(_corner, mesh=_MESH.clone(), **options)
    return result


def test_rescale_error_on_changes_only_estimates():
    """On a given mesh the integral is bit for bit the same; the estimates rise."""
    on = _one_pass(True, take_gradient=False)
    off = _one_pass(False, take_gradient=False)
    assert torch.equal(on.h, off.h)
    assert torch.equal(on.integral, off.integral)
    assert torch.equal(on.mesh_quadratures, off.mesh_quadratures)
    assert (on.mesh_quadrature_errors.abs() >= off.mesh_quadrature_errors.abs()).all()
    assert (on.mesh_quadrature_errors.abs() > off.mesh_quadrature_errors.abs()).any()


def test_gradient_unchanged_by_rescaling():
    """The parameter gradient does not depend on the estimate (same mesh)."""
    grads, hs = [], []
    for flag in (True, False):
        theta = torch.tensor(1.3, dtype=torch.float64, requires_grad=True)
        result, _ = _solver(
            rescale_error=flag,
            max_batch=10_000,
            max_adaptive_splits=0,
            atol=1e-8,
            rtol=0.0,
        ).integrate(
            lambda t, theta=theta: theta * _corner(t),
            mesh=_MESH.clone(),
            take_gradient=True,
        )
        grads.append(theta.grad.clone())
        hs.append(result.h)
    assert torch.equal(hs[0], hs[1])
    assert torch.equal(grads[0], grads[1])


def test_float32_default_is_today():
    """float32 with the default None gives the result of rescale_error=False."""
    bounds = {
        "mesh_init": torch.tensor([0.0], dtype=torch.float32),
        "mesh_final": torch.tensor([1.0], dtype=torch.float32),
    }
    results = []
    for flag in (None, False):
        torch.manual_seed(0)
        result, _ = _solver(
            rescale_error=flag,
            dtype=torch.float32,
            max_batch=10_000,
            atol=1e-4,
            rtol=0.0,
        ).integrate(_corner, take_gradient=False, **bounds)
        results.append(result)
    for field in ("integral", "h", "mesh_quadrature_errors"):
        assert torch.equal(getattr(results[0], field), getattr(results[1], field))
