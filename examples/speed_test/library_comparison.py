"""
Benchmark PadaQuad against torchdiffeq, diffrax, scipy and quadax.

Every library integrates the same integrands over [0, 1], each with a known
integral; most of them need hundreds to thousands of subintervals (the case
PadaQuad is built for), and three need only a few, for contrast. All run at
one tolerance: ``atol = 1e-8`` and ``rtol = 0`` (the
Performance page explains the choice), with the error of a vector-valued
integrand measured by the largest component (the max norm) everywhere.

- torchdiffeq ``dopri5`` and diffrax ``Dopri5`` compute the integral by
  solving the ODE dy/dt = f(t), y(0) = 0, one step after another.
- scipy ``quad`` (QUADPACK; ``quad_vec`` for a vector-valued integrand) and
  quadax ``quadgk`` (21 nodes) split [0, 1] adaptively, one subinterval at a
  time.
- PadaQuad (``PADAQUAD_SOLVERS``: ``dopri5`` and ``gk21`` with their defaults,
  and ``gk21`` with four-way splits and no mesh built for a later call)
  evaluates the nodes of many subintervals in one call of the integrand.

scipy evaluates NumPy versions of the integrands, always on the CPU; diffrax
and quadax evaluate JAX versions; torchdiffeq and PadaQuad evaluate torch
versions. All come from one definition per integrand (``padaquad.examples``,
whose integrands take the array module ``xp``).

For every (integrand, solver) the script records the median wall time of
``--repeats`` runs after one untimed warm-up run (which also compiles the JAX
solvers), fewer when the warm-up run took long (``TIME_BUDGET_S``), the
smallest and largest time and every run's time (``times_s``), the number of
points at which the integrand was evaluated, whether the solver reported
success, and the error against the exact answer. Python's garbage is collected
before each case. PadaQuad runs with a fixed ``max_batch`` (``MAX_BATCH``,
measured before any timing), so no batch-size search is timed. PadaQuad and
torchdiffeq use ``--torch-threads`` CPU threads (default ``TORCH_THREADS``);
JAX and scipy choose their own.

Run on an otherwise idle compute node through ``run_benchmark.sh`` (it sets
the JAX environment and writes ``docs/performance/results_<device>.json``)::

    examples/speed_test/run_benchmark.sh

``render_markdown(results)`` turns a results file into the tables of the
Performance page; ``docs/_ext/performance_table.py`` calls it at every
documentation build, so this module imports JAX, diffrax, quadax and
torchdiffeq only inside the functions that run them.
"""

# The optional libraries (the bench extra) are imported where they are used,
# because the documentation build imports this file without them.
# ruff: noqa: PLC0415

from __future__ import annotations

import argparse
import datetime as dt
import functools
import gc
import itertools
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import scipy
import scipy.integrate
import torch

import padaquad
from padaquad import hard_integrand_dict, integrand_dict

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

ATOL = 1e-8
RTOL = 0.0
# The benchmark table's rows, in order: library -> the solver it runs.
LIBRARIES = {
    "torchdiffeq": "torchdiffeq dopri5",
    "diffrax": "diffrax Dopri5",
    "scipy": "scipy quad",
    "quadax": "quadax quadgk",
}
# PadaQuad's rows: label -> (method, options of padaquad.integrate besides the
# common ones). The defaults for dopri5 and gk21, and gk21 as one would call it
# for a single integral that needs many subintervals: four-way splits
# (split_rule="accelerate") and no mesh built for a later call
# (build_state_mesh=False; the other libraries build none either).
PADAQUAD_SOLVERS: dict[str, tuple[str, dict[str, Any]]] = {
    "dopri5": ("dopri5", {}),
    "gk21": ("gk21", {}),
    "gk21 accelerate": (
        "gk21",
        {"split_rule": "accelerate", "build_state_mesh": False},
    ),
}
# torch's CPU threads for PadaQuad and torchdiffeq (--torch-threads). Many small
# operations make a large count slower; 8 was within 8 % of the fastest count
# for PadaQuad in every case the 2.0.0 speed-up work measured (user guide,
# "CPU threads").
TORCH_THREADS = 8
# The integrands, in the order of the tables: first those that need many
# subintervals, then three that need few (a smooth one, one sharp peak, and an
# expensive smooth network). Analytic ones come from hard_integrand_dict or
# integrand_dict; the networks are built in cases().
MANY_SUBINTERVALS = (
    "chirp",
    "spectrum",
    "oscillatory",
    "many_outputs",
    "feature_network",
    "feature_network_wide",
)
FEW_SUBINTERVALS = ("damped_sine", "sharp_peak", "neural_network_wide")
# The networks: layer widths after the input, and whether the input is
# sine and cosine features of t (frequencies FEATURE_FREQUENCIES) or 4 t.
NETWORKS = {
    "feature_network": ([256, 256, 1], True),
    "feature_network_wide": ([1024, 1024, 1024, 1], True),
    "neural_network_wide": ([512, 512, 512, 512, 1], False),
}
FEATURE_FREQUENCIES = 2.0 ** np.arange(10)  # 1, 2, 4, ..., 512 periods on [0, 1]
# The timed runs of one (integrand, solver) stop at about this many seconds:
# after a warm-up run of w seconds, min(--repeats, max(1, TIME_BUDGET_S // w))
# runs, so a slow solver (torchdiffeq on thousands of steps) is timed fewer
# times, once when w is above half the budget. For the JAX solvers w includes
# the compilation.
TIME_BUDGET_S = 60.0
# PadaQuad's max_batch per device and integrand: what PadaQuad's memory
# benchmark (solver.get_max_batch(f=...)) measured on MAX_BATCH_HARDWARE, run
# once with --measure-max-batch and never during a timed run. 1_000_000_000 is
# that benchmark's ceiling (memory never limits those integrands). A timed run
# never reaches these values: no case needs more than about 80,000
# evaluations in all. On other hardware, measure again and replace the table.
MAX_BATCH_HARDWARE = {
    "cuda": "NVIDIA A100-SXM4-80GB",
    "cpu": "AMD EPYC 7763 64-Core Processor",
}
MAX_BATCH = {
    "cuda": {
        "chirp": 1_000_000_000,
        "spectrum": 11_864_291,
        "oscillatory": 1_000_000_000,
        "many_outputs": 3_500_541,
        "feature_network": 3_501_169,
        "feature_network_wide": 2_310_296,
        "damped_sine": 1_000_000_000,
        "sharp_peak": 1_000_000_000,
        "neural_network_wide": 2_881_586,
    },
    "cpu": {
        "chirp": 1_000_000_000,
        "spectrum": 70_385_316,
        "oscillatory": 1_000_000_000,
        "many_outputs": 21_625_649,
        "feature_network": 45_675_584,
        "feature_network_wide": 3_360_534,
        "damped_sine": 1_000_000_000,
        "sharp_peak": 1_000_000_000,
        "neural_network_wide": 28_182_003,
    },
}
# Budgets large enough that no case stops on them: scipy's subintervals
# (QUADPACK allocates them but does no work for those it does not use) and
# diffrax's steps (its default, 4096, is below what dopri5 needs for the
# oscillatory integrand at atol = 1e-8).
SCIPY_LIMIT = 10_000
DIFFRAX_MAX_STEPS = 100_000
# quadax's subinterval budget per integrand. Its loop has a fixed length of
# max_ninter + 1 iterations (no-ops after convergence), so a large budget
# costs time on every call: each value is the smallest power of 2 at least
# twice the number of subintervals quadax needed here (the "ninter" of a run).
QUADAX_MAX_NINTER = {
    "chirp": 2048,
    "spectrum": 4096,
    "oscillatory": 128,
    "many_outputs": 256,
    "feature_network": 2048,
    "feature_network_wide": 2048,
    "damped_sine": 4,
    "sharp_peak": 32,
    "neural_network_wide": 8,
}
QUADAX_DEFAULT_MAX_NINTER = 1024  # for an integrand not listed above


class Case(NamedTuple):
    """One integrand: how to build it for an array module, and its integral."""

    build: Callable[[ModuleType, str], Callable[[Any], Any]]
    exact: np.ndarray


def network_weights(
    widths: list[int], seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Draw the weights of a tanh network with the given layer widths.

    Parameters
    ----------
    widths : list of int
        Layer widths, input to output (1).
    seed : int
        Seed of the NumPy generator.

    Returns
    -------
    list of tuple
        ``(W, b)`` per layer, float64, ``W`` scaled by 1/sqrt(fan-in).
    """
    rng = np.random.default_rng(seed)
    return [
        (rng.standard_normal((n_out, n_in)) / n_in**0.5, rng.standard_normal(n_out))
        for n_in, n_out in itertools.pairwise(widths)
    ]


def build_network(
    weights: list[tuple[np.ndarray, np.ndarray]],
    frequencies: np.ndarray | None,
    xp: ModuleType,
    device: str,
) -> Callable[[Any], Any]:
    """
    Return the network as an integrand of the array module xp.

    Parameters
    ----------
    weights : list of tuple
        From ``network_weights``.
    frequencies : numpy.ndarray or None
        If given, the network's input is ``sin(2 pi k t)`` and
        ``cos(2 pi k t)`` for each frequency k (the first layer then has
        ``2 * len(frequencies)`` inputs); if None, it is ``4 t``.
    xp : module
        ``torch``, ``numpy`` or ``jax.numpy``.
    device : str
        The torch device of the weights (ignored for NumPy and JAX).

    Returns
    -------
    Callable
        ``f(t)``: points [N, 1] to values [N, 1].
    """
    if xp is torch:
        layers = [
            (torch.as_tensor(w, device=device), torch.as_tensor(b, device=device))
            for w, b in weights
        ]
        k = None if frequencies is None else torch.as_tensor(frequencies, device=device)
    else:
        layers = [(xp.asarray(w), xp.asarray(b)) for w, b in weights]
        k = None if frequencies is None else xp.asarray(frequencies)

    def f(t: Any) -> Any:
        """
        Evaluate the network at the points t.

        Parameters
        ----------
        t : array
            Points [N, 1].

        Returns
        -------
        array
            Values [N, 1].
        """
        if k is None:
            x = 4 * t  # stretch [0, 1] so that the network varies over it
        else:
            phase = 2 * np.pi * t * k
            x = xp.concatenate([xp.sin(phase), xp.cos(phase)], axis=-1)
        for i, (w, b) in enumerate(layers):
            x = x @ w.T + b
            if i < len(layers) - 1:
                x = xp.tanh(x)
        return x

    return f


def cases() -> dict[str, Case]:
    """
    Return every integrand of the benchmark, by name, in the order of the tables.

    Returns
    -------
    dict
        Name -> ``Case`` for the names in ``MANY_SUBINTERVALS`` and
        ``FEW_SUBINTERVALS``: the analytic integrands (exact integrals from
        their solution functions) and the tanh networks of ``NETWORKS``
        (reference integrals from ``scipy.integrate.quad`` at a tolerance of
        1e-14).

    Raises
    ------
    RuntimeError
        If a network's reference integral is not accurate to 1e-12.
    """
    lo = torch.tensor([0.0], dtype=torch.float64)
    hi = torch.tensor([1.0], dtype=torch.float64)
    analytic = {**integrand_dict, **hard_integrand_dict}
    out = {}
    for name in (*MANY_SUBINTERVALS, *FEW_SUBINTERVALS):
        if name in analytic:
            f, solution, _ = analytic[name]
            exact = solution(lo, hi).reshape(-1).numpy()
            out[name] = Case(
                lambda xp, _device, f=f: functools.partial(f, xp=xp),
                exact,
            )
            continue
        widths, features = NETWORKS[name]
        frequencies = FEATURE_FREQUENCIES if features else None
        inputs = 1 if frequencies is None else 2 * len(frequencies)
        weights = network_weights([inputs, *widths], seed=0)
        f_np = build_network(weights, frequencies, np, "cpu")
        reference, ref_error = scipy.integrate.quad(
            lambda s, f_np=f_np: float(f_np(np.array([[s]]))[0, 0]),
            0.0,
            1.0,
            epsabs=1e-14,
            epsrel=1e-14,
            limit=SCIPY_LIMIT,
        )
        if ref_error > 1e-12:
            raise RuntimeError(f"{name}: reference integral error {ref_error:.1e}")
        out[name] = Case(
            functools.partial(build_network, weights, frequencies),
            np.array([reference]),
        )
    return out


class Outcome(NamedTuple):
    """What one solve returns: the integral, evaluations, success, extras."""

    value: np.ndarray
    evaluations: int
    converged: bool
    extra: dict[str, Any]


def max_norm(error: torch.Tensor) -> torch.Tensor:
    """
    Return the largest absolute component (torchdiffeq's error norm here).

    Parameters
    ----------
    error : torch.Tensor
        The scaled error of one step.

    Returns
    -------
    torch.Tensor
        Its max norm.
    """
    return error.abs().max()


def make_solver(
    library: str, case: Case, device: str, max_batch: int, max_ninter: int
) -> Callable[[], Outcome]:
    """
    Build one solve of the integral over [0, 1], ready to be called and timed.

    Everything that needs to happen once (building the integrand, compiling a
    JAX solver, counting diffrax's evaluations) happens here or in the
    untimed warm-up call.

    Parameters
    ----------
    library : str
        A key of ``LIBRARIES``, or ``"padaquad <label>"`` for a label of
        ``PADAQUAD_SOLVERS``.
    case : Case
        The integrand.
    device : str
        ``"cpu"`` or ``"cuda"`` (scipy always runs on the CPU).
    max_batch : int
        PadaQuad's fixed batch size.
    max_ninter : int
        quadax's subinterval budget.

    Returns
    -------
    Callable
        A function of no arguments that solves once and returns an ``Outcome``.
    """
    outputs = len(case.exact)
    if library == "scipy":
        f_np = case.build(np, "cpu")
        if outputs == 1:

            def solve() -> Outcome:
                """Integrate with scipy.integrate.quad."""
                result = scipy.integrate.quad(
                    lambda s: float(f_np(np.array([[s]]))[0, 0]),
                    0.0,
                    1.0,
                    epsabs=ATOL,
                    epsrel=RTOL,
                    limit=SCIPY_LIMIT,
                    full_output=1,
                )
                # A failure appends a message to the 3-tuple of a success.
                return Outcome(
                    np.array([result[0]]), result[2]["neval"], len(result) == 3, {}
                )

        else:

            def solve() -> Outcome:
                """Integrate with scipy.integrate.quad_vec."""
                value, _, info = scipy.integrate.quad_vec(
                    lambda s: f_np(np.array([[s]]))[0],
                    0.0,
                    1.0,
                    epsabs=ATOL,
                    epsrel=RTOL,
                    norm="max",
                    limit=SCIPY_LIMIT,
                    full_output=True,
                )
                return Outcome(np.asarray(value), info.neval, info.status == 0, {})

        return solve

    if library == "torchdiffeq":
        import torchdiffeq

        counted = CountingIntegrand(case.build(torch, device))
        y0 = torch.zeros(outputs, dtype=torch.float64, device=device)
        span = torch.tensor([0.0, 1.0], dtype=torch.float64, device=device)

        def solve() -> Outcome:
            """Integrate by solving dy/dt = f(t) with torchdiffeq."""
            counted.points = 0
            y = torchdiffeq.odeint(
                lambda t, _y: counted(t.reshape(1, 1)).reshape(outputs),
                y0,
                span,
                method="dopri5",
                atol=ATOL,
                rtol=RTOL,
                options={"norm": max_norm},
            )
            return Outcome(y[-1].cpu().numpy(), counted.points, True, {})

        return solve

    if library.startswith("padaquad"):
        method, options = PADAQUAD_SOLVERS[library.removeprefix("padaquad ")]
        counted = CountingIntegrand(case.build(torch, device))
        lo = torch.tensor([0.0], dtype=torch.float64, device=device)
        hi = torch.tensor([1.0], dtype=torch.float64, device=device)

        def solve() -> Outcome:
            """Integrate with PadaQuad at a fixed batch size."""
            counted.points = 0
            torch.manual_seed(0)  # PadaQuad's random starting mesh
            result, _ = padaquad.integrate(
                counted,
                method,
                atol=ATOL,
                rtol=RTOL,
                error_norm="max",
                mesh_init=lo,
                mesh_final=hi,
                device=device,
                max_batch=max_batch,
                take_gradient=False,
                # The published results were measured with the record on the
                # host, PadaQuad's former default.
                result_device="cpu",
                **options,
            )
            value = result.integral.reshape(-1).cpu().numpy()
            return Outcome(value, counted.points, bool(result.converged), {})

        return solve

    import jax
    import jax.numpy as jnp

    f_jax = case.build(jnp, device)
    if library == "diffrax":
        import diffrax
        import optimistix as optx

        def run(count: bool) -> tuple[Any, Any, Any]:
            """Solve dy/dt = f(t); with count, count f's calls at run time."""
            calls = []

            def vector_field(t: Any, _y: Any, _args: Any) -> Any:
                """Return f(t) for the ODE solver."""
                if count:
                    jax.debug.callback(lambda: calls.append(1))
                return f_jax(jnp.reshape(t, (1, 1))).reshape(outputs)

            solution = diffrax.diffeqsolve(
                diffrax.ODETerm(vector_field),
                diffrax.Dopri5(),
                t0=0.0,
                t1=1.0,
                dt0=None,
                y0=jnp.zeros(outputs),
                stepsize_controller=diffrax.PIDController(
                    rtol=RTOL, atol=ATOL, norm=optx.max_norm
                ),
                max_steps=DIFFRAX_MAX_STEPS,
                throw=False,
            )
            okay = diffrax.is_successful(solution.result)
            if count:
                jax.block_until_ready(solution.ys)
                return solution.ys[-1], len(calls), okay
            return solution.ys[-1], solution.stats["num_steps"], okay

        # The evaluations, counted once at run time (untimed): a Python
        # counter inside f would count JAX traces, not calls.
        _, evaluations, _ = run(count=True)
        jitted = jax.jit(functools.partial(run, False))

        def solve() -> Outcome:
            """Integrate by solving dy/dt = f(t) with diffrax."""
            value, steps, okay = jax.block_until_ready(jitted())
            return Outcome(
                np.asarray(value), evaluations, bool(okay), {"steps": int(steps)}
            )

        return solve

    if library == "quadax":
        import quadax

        @jax.jit
        def run() -> tuple[Any, Any, Any, Any]:
            """Integrate with quadax.quadgk."""
            value, info = quadax.quadgk(
                lambda x: f_jax(jnp.reshape(x, (1, 1))).reshape(outputs),
                jnp.array([0.0, 1.0]),
                epsabs=ATOL,
                epsrel=RTOL,
                max_ninter=max_ninter,
                order=21,
                norm=jnp.inf,
                full_output=True,
            )
            return value, info.neval, info.status, info.info["ninter"]

        def solve() -> Outcome:
            """Integrate with quadax at its per-integrand budget."""
            value, neval, status, ninter = jax.block_until_ready(run())
            return Outcome(
                np.asarray(value).reshape(-1),
                int(neval),
                int(status) == 0,
                {"max_ninter": max_ninter, "ninter": int(ninter)},
            )

        return solve

    raise ValueError(f"unknown library {library!r}")


class CountingIntegrand:
    """Wrap an integrand f(t) -> [N, D] and count the points it is evaluated at."""

    def __init__(self, f: Callable[[torch.Tensor], torch.Tensor]) -> None:
        self.f = f
        self.points = 0

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        """Evaluate f at t and add the number of points to the count."""
        self.points += t.shape[0]
        return self.f(t)


def synchronize(device: str) -> None:
    """Wait for queued GPU work on ``device``, so a timer measures it."""
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def measure(
    solve: Callable[[], Outcome], exact: np.ndarray, device: str, repeats: int
) -> dict[str, Any]:
    """
    Time one solver on one integrand: one untimed warm-up, then the timed runs.

    The timed runs are ``repeats``, or fewer when the warm-up run took more
    than ``TIME_BUDGET_S / repeats`` seconds (at least one).

    Parameters
    ----------
    solve : Callable
        From ``make_solver``.
    exact : numpy.ndarray
        The exact integral, shape [D].
    device : str
        The device to synchronize around each run.
    repeats : int
        Largest number of timed runs.

    Returns
    -------
    dict
        Median, smallest and largest time (s), every run's time, number of
        timed runs, evaluations, absolute and relative error (max norm over the
        outputs),
        convergence, extras.
    """
    gc.collect()  # every case starts with the garbage of the previous ones collected
    synchronize(device)
    start = time.perf_counter()
    solve()  # warm-up, not timed
    synchronize(device)
    warm_up = time.perf_counter() - start
    runs = min(repeats, max(1, int(TIME_BUDGET_S // warm_up)))
    times, outcome = [], None
    for _ in range(runs):
        synchronize(device)
        start = time.perf_counter()
        outcome = solve()
        synchronize(device)
        times.append(time.perf_counter() - start)
    assert outcome is not None
    abs_error = float(np.max(np.abs(outcome.value - exact)))
    return {
        "time_median_s": statistics.median(times),
        "time_min_s": min(times),
        "time_max_s": max(times),
        "times_s": times,
        "repeats": runs,
        "evaluations": int(outcome.evaluations),
        "abs_error": abs_error,
        "rel_error": abs_error / float(np.max(np.abs(exact))),
        "converged": bool(outcome.converged),
        "error": None,
        **outcome.extra,
    }


def padaquad_max_batch(case: Case, device: str) -> int:
    """
    Measure PadaQuad's batch size for an integrand (``--measure-max-batch``).

    Parameters
    ----------
    case : Case
        The integrand.
    device : str
        The torch device.

    Returns
    -------
    int
        The batch size PadaQuad's memory benchmark gives
        (``get_max_batch(f=...)``), for ``MAX_BATCH``.
    """
    solver = padaquad.adaptive_quadrature(
        method="gk21", atol=ATOL, rtol=RTOL, device=device
    )
    measured = solver.get_max_batch(
        f=case.build(torch, device),
        t=torch.tensor([0.0], dtype=torch.float64),
        take_gradient=False,
    )
    assert measured is not None
    return measured


def cpu_model() -> str:
    """Return the CPU model (macOS sysctl or Linux /proc/cpuinfo), else the architecture."""
    if platform.system() == "Darwin":
        out = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if out:
            return out
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.machine()


def metadata(device: str, repeats: int) -> dict[str, Any]:
    """
    Hardware, library versions, settings, git commit and date of the run.

    Parameters
    ----------
    device : str
        ``"cpu"`` or ``"cuda"``.
    repeats : int
        Timed runs per case.

    Returns
    -------
    dict
        The metadata recorded with the results.
    """
    import diffrax
    import jax
    import jaxlib
    import optimistix
    import quadax
    import torchdiffeq

    root = Path(__file__).resolve().parents[2]

    def git(*args: str) -> str:
        """Run git in the repository and return its output."""
        return subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    return {
        "date_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "HEAD"),
        # Uncommitted changes to tracked files, except the results files this
        # script writes (one device's run must not mark the next as dirty).
        "git_dirty": bool(
            git(
                "status",
                "--porcelain",
                "--untracked-files=no",
                "--",
                ".",
                ":!docs/performance",
            )
        ),
        "device": device,
        "device_name": torch.cuda.get_device_name(device)
        if device.startswith("cuda")
        else cpu_model(),
        "cpu_model": cpu_model(),
        "cpu_count": os.cpu_count(),
        # The CPUs the process may run on (Linux) and the torch thread count
        # main sets: the thread count changes the times (user guide, "CPU
        # threads"); the thread variables are in env.
        "affinity_cpus": (
            len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        ),
        "torch_threads": torch.get_num_threads(),
        "jax_devices": [str(d) for d in jax.devices()],
        # JAX's settings, and the OpenMP variables that change thread behaviour.
        "env": {
            k: v
            for k, v in os.environ.items()
            if k in ("JAX_PLATFORMS", "XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_FLAGS")
            or k.startswith(("OMP_", "GOMP_", "KMP_"))
        },
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {
            "padaquad": padaquad.__version__
            if hasattr(padaquad, "__version__")
            else "source",
            "torch": torch.__version__,
            "torchdiffeq": torchdiffeq.__version__,
            "jax": jax.__version__,
            "jaxlib": jaxlib.__version__,
            "diffrax": diffrax.__version__,
            "optimistix": optimistix.__version__,
            "quadax": quadax.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "atol": ATOL,
        "rtol": RTOL,
        "repeats": repeats,
        "time_budget_s": TIME_BUDGET_S,
        "max_batch_hardware": MAX_BATCH_HARDWARE[device],
        "scipy_limit": SCIPY_LIMIT,
        "diffrax_max_steps": DIFFRAX_MAX_STEPS,
        "quadax_max_ninter": QUADAX_MAX_NINTER,
    }


def _ms(seconds: float) -> str:
    """Format seconds as milliseconds with three significant digits."""
    return f"{1e3 * seconds:.3g}"


def render_markdown(results: dict[str, Any]) -> str:
    """
    Render a results file as the Performance page's tables for one device.

    For every integrand: a heading with its integral and the number of
    subintervals quadax needed, a table of the four libraries, then a table of
    PadaQuad's rows (``PADAQUAD_SOLVERS``) with one speedup column per library (the library's
    median time over PadaQuad's). A range from fewer timed runs than the
    others says how many. A solver that did not report success is
    marked "†" (and so is every speedup against it); one that raised has no
    time, and every speedup against it is "—".

    Parameters
    ----------
    results : dict
        A results file written by ``main``.

    Returns
    -------
    str
        Markdown.
    """
    meta = results["metadata"]
    versions = ", ".join(f"{k} {v}" for k, v in meta["versions"].items())
    caption = (
        f"Measured on {meta['device_name']} ({meta['device']}; CPU {meta['cpu_model']}, "
        f"{meta['torch_threads']} torch threads), {meta['date_utc']}, PadaQuad commit "
        f"`{meta['git_commit'][:7]}`{' (uncommitted changes)' if meta['git_dirty'] else ''}. "
        f"atol = {meta['atol']:g}, rtol = {meta['rtol']:g}. Times are medians of "
        f"{meta['repeats']} runs after one untimed warm-up run, or of fewer runs "
        f"(at least one) when the warm-up run took more than "
        f"{meta['time_budget_s'] / meta['repeats']:.3g} s. Versions: {versions}."
    )
    lines = [caption, ""]
    rows = results["rows"]
    for name, info in results["integrands"].items():
        mine = {r["solver"]: r for r in rows if r["integrand"] == name}
        if info["outputs"] == 1:
            what = f"integral {info['largest_abs']:.6g}"
        else:
            what = (
                f"{info['outputs']} outputs, largest integral {info['largest_abs']:.3g}"
            )
        quadax = mine.get(LIBRARIES["quadax"])
        if quadax is not None and quadax["error"] is None:
            what += f"; quadax needed {quadax['ninter']:,} subintervals"
        lines += [f"#### `{name}` ({what})", ""]
        lines += [
            "| Library | Device | Median time (ms) | Range (ms) | Evaluations | Abs. error | Rel. error |",
            "|---|---|---|---|---|---|---|",
        ]
        for solver in LIBRARIES.values():
            r = mine.get(solver)
            if r is None:
                continue
            if r["error"] is not None:
                lines.append(
                    f"| {solver} | {r['device']} | failed: {r['error']} | | | | |"
                )
                continue
            mark = "" if r["converged"] else " †"
            n = r["repeats"]
            runs = "" if n == meta["repeats"] else f" ({n} run{'s' * (n > 1)})"
            lines.append(
                f"| {solver}{mark} | {r['device']} | {_ms(r['time_median_s'])} | "
                f"{_ms(r['time_min_s'])}-{_ms(r['time_max_s'])}{runs} | "
                f"{r['evaluations']} | {r['abs_error']:.1e} | {r['rel_error']:.1e} |"
            )
        header = (
            "| PadaQuad | max_batch | Median time (ms) | Range (ms) | Evaluations "
            "| Abs. error | Rel. error | "
        )
        header += " | ".join(f"vs {library}" for library in LIBRARIES) + " |"
        lines += ["", header, "|" + "---|" * (7 + len(LIBRARIES))]
        for label in PADAQUAD_SOLVERS:
            r = mine.get(f"padaquad {label}")
            if r is None:
                continue
            if r["error"] is not None:
                lines.append(
                    f"| {label} | {r['max_batch']} | failed: {r['error']} |"
                    + " |" * (4 + len(LIBRARIES))
                )
                continue
            mark = "" if r["converged"] else " †"
            n = r["repeats"]
            runs = "" if n == meta["repeats"] else f" ({n} run{'s' * (n > 1)})"
            cells = [
                f"{label}{mark}",
                str(r["max_batch"]),
                _ms(r["time_median_s"]),
                f"{_ms(r['time_min_s'])}-{_ms(r['time_max_s'])}{runs}",
                str(r["evaluations"]),
                f"{r['abs_error']:.1e}",
                f"{r['rel_error']:.1e}",
            ]
            for solver in LIBRARIES.values():
                base = mine.get(solver)
                if base is None or base["error"] is not None:
                    cells.append("—")
                else:
                    ratio = base["time_median_s"] / r["time_median_s"]
                    # Two significant digits, so 0.004x is not shown as 0.0x.
                    text = f"{ratio:.2g}" if ratio < 100 else f"{ratio:.0f}"
                    cells.append(f"{text}x" + ("" if base["converged"] else " †"))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines) + "\n" + _summary(results)


def _summary(results: dict[str, Any]) -> str:
    """
    Summarize the tables in sentences, from the same numbers.

    Parameters
    ----------
    results : dict
        A results file written by ``main``.

    Returns
    -------
    str
        One bullet per PadaQuad row (``PADAQUAD_SOLVERS``) and library.
    """
    rows = results["rows"]
    atol = results["metadata"]["atol"]
    by_key = {(r["integrand"], r["solver"]): r for r in rows}
    lines = []
    for label in PADAQUAD_SOLVERS:
        for library, solver in LIBRARIES.items():
            # Integrands where PadaQuad's error is larger than the library's,
            # split by whether it still meets the tolerance (a larger error at
            # rounding level, such as 5e-15 against 2e-15, is no failure).
            speedups, within, beyond = [], [], []
            for name in results["integrands"]:
                mine, base = (
                    by_key.get((name, f"padaquad {label}")),
                    by_key.get((name, solver)),
                )
                if mine is None or base is None or mine["error"] or base["error"]:
                    continue
                speedups.append(base["time_median_s"] / mine["time_median_s"])
                if mine["abs_error"] > base["abs_error"]:
                    (within if mine["abs_error"] <= atol else beyond).append(name)
            if not speedups:
                continue
            parts = []
            if within:
                parts.append(
                    "its error is larger than that library's but within atol on "
                    + ", ".join(f"`{n}`" for n in within)
                )
            if beyond:
                parts.append(
                    "its error is larger than that library's and above atol on "
                    + ", ".join(f"`{n}`" for n in beyond)
                )
            accuracy = (
                "; ".join(parts)
                or "its error is at or below that library's on every integrand"
            )
            lines.append(
                f"- **PadaQuad {label} vs {library}:** speedup from "
                f"{min(speedups):.2g}x to {max(speedups):.2g}x (below 1x, PadaQuad "
                f"is slower); {accuracy}."
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run every case, write the JSON results and print the tables."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--out", type=Path, required=True, help="output JSON file")
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=TORCH_THREADS,
        help="torch's CPU threads for PadaQuad and torchdiffeq",
    )
    parser.add_argument(
        "--measure-max-batch",
        action="store_true",
        help="measure PadaQuad's max_batch per integrand (for MAX_BATCH) and "
        "write it to --out instead of running the benchmark",
    )
    args = parser.parse_args()
    if args.repeats < 1 or args.torch_threads < 1:
        parser.error("--repeats and --torch-threads must be at least 1")
    torch.set_num_threads(args.torch_threads)

    import jax

    jax.config.update("jax_enable_x64", True)
    platform_name = jax.devices()[0].platform
    if args.device == "cuda":
        # JAX's CUDA start-up leaves torch's current GPU at the last visible one
        # (cuda:3 of four, measured on the A100 node), while PadaQuad's
        # index-less "cuda" and JAX's first device are GPU 0: put torch back on
        # GPU 0, so the integrands' tensors and every library share one GPU.
        torch.cuda.set_device(0)
    if (platform_name == "gpu") != (args.device == "cuda"):
        raise RuntimeError(
            f"JAX runs on {platform_name} but --device is {args.device}: set "
            "JAX_PLATFORMS (run_benchmark.sh does)."
        )

    if args.measure_max_batch:
        measured = {
            name: padaquad_max_batch(c, args.device) for name, c in cases().items()
        }
        args.out.write_text(json.dumps({args.device: measured}, indent=1) + "\n")
        print(measured)
        return
    hardware = torch.cuda.get_device_name(0) if args.device == "cuda" else cpu_model()
    if hardware != MAX_BATCH_HARDWARE[args.device]:
        raise RuntimeError(
            f"MAX_BATCH was measured on {MAX_BATCH_HARDWARE[args.device]}, this is "
            f"{hardware}: run with --measure-max-batch here and replace the table."
        )

    rows, integrands = [], {}
    for name, case in cases().items():
        integrands[name] = {
            "outputs": len(case.exact),
            "largest_abs": float(np.max(np.abs(case.exact))),
        }
        max_batch = MAX_BATCH[args.device][name]
        solvers = [*LIBRARIES, *(f"padaquad {label}" for label in PADAQUAD_SOLVERS)]
        for library in solvers:
            solver_name = LIBRARIES.get(library, library)
            row: dict[str, Any] = {
                "integrand": name,
                "solver": solver_name,
                "device": "cpu" if library == "scipy" else args.device,
            }
            budget = QUADAX_MAX_NINTER.get(name, QUADAX_DEFAULT_MAX_NINTER)
            try:
                solve = make_solver(library, case, args.device, max_batch, budget)
                row.update(measure(solve, case.exact, args.device, args.repeats))
            except Exception as e:
                # One line without "|", so the message fits in a table cell.
                message = " ".join(f"{type(e).__name__}: {e}".split()).replace("|", "/")
                row.update(error=message[:200], converged=False)
            if library.startswith("padaquad"):
                row["max_batch"] = max_batch
            rows.append(row)
            if row["error"] is None:
                print(
                    f"{name:20s} {solver_name:24s} {1e3 * row['time_median_s']:10.2f} ms "
                    f"{row['evaluations']:9d} evals  error {row['abs_error']:.1e}"
                    f"{'' if row['converged'] else '  (not converged)'}"
                    + (f"  ninter {row['ninter']}" if "ninter" in row else ""),
                    flush=True,
                )
            else:
                print(f"{name:20s} {solver_name:24s} FAILED {row['error']}", flush=True)
    results = {
        "metadata": metadata(args.device, args.repeats),
        "integrands": integrands,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    print(render_markdown(results))


if __name__ == "__main__":
    main()
