"""Unit tests for _record_results, _sort_record and _flatten_output."""

from __future__ import annotations

import math

import pytest
import torch
from _helpers import (
    TAKE_GRADIENT_IDS,
    TAKE_GRADIENT_VALUES,
    make_solver_for_unit_test,
    needs_cuda,
)

from padaquad import adaptive_quadrature
from padaquad.methods import UniformMethodClass, _Tableau
from padaquad.results import IntegrationResult


def _batch(mesh_index, C=4, D=1, T=1):
    """An IntegrationResult of one batch whose subinterval with left mesh index
    i holds the value i in every per-subinterval field (nodes, h, y,
    contributions, errors, ratios), so an order can be read off any field."""
    tag = torch.as_tensor(mesh_index, dtype=torch.float64)
    N = len(tag)
    return IntegrationResult(
        integral=torch.tensor([0.5], dtype=torch.float64),
        integral_error=torch.tensor([0.01], dtype=torch.float64),
        nodes=tag.view(N, 1, 1).expand(N, C, T).clone(),
        h=tag.view(N, 1).expand(N, T).clone(),
        y=tag.view(N, 1, 1).expand(N, C, D).clone(),
        mesh_quadratures=tag.view(N, 1).expand(N, D).clone(),
        mesh_quadrature_errors=tag.view(N, 1).expand(N, D).clone(),
        error_ratios=tag.clone(),
        loss=torch.tensor([1.0], dtype=torch.float64),
        mesh_init=torch.zeros(T, dtype=torch.float64),
        mesh_final=torch.ones(T, dtype=torch.float64),
        gradient_taken=False,
        y0=torch.zeros(D, dtype=torch.float64),
    )


def _mesh(n, T=1, device="cpu"):
    """A mesh of n subintervals whose width at index i is i, the h of _batch."""
    widths = torch.arange(n, dtype=torch.float64, device=device)
    mesh = torch.cat([widths.new_zeros(1), torch.cumsum(widths, 0)])
    return mesh[:, None].expand(n + 1, T)


def _record(solver, *mesh_indices, take_gradient=False, **kwargs):
    """Record one batch per list of left mesh indices, in the given order."""
    record, chunks = {}, {}
    for mesh_index in mesh_indices:
        record = solver._record_results(
            record,
            chunks,
            take_gradient,
            _batch(mesh_index, **kwargs),
            torch.tensor(mesh_index),
            result_device=solver.device,
        )
    return record, chunks


# ---------------------------------------------------------------------------
# _record_results
# ---------------------------------------------------------------------------


class TestRecordResults:
    """Tests for _record_results: append batches in the order they are accepted."""

    def setup_method(self):
        self.solver = make_solver_for_unit_test()

    def test_first_batch_initializes(self):
        """The first batch creates the sums, the loop's fields with the mesh
        indices, and one chunk per other field."""
        record, chunks = _record(self.solver, [0, 1])
        assert set(record) == {
            "integral",
            "integral_error",
            "loss",
            "mesh_index",
            "mesh_quadratures",
            "mesh_quadrature_errors",
        }
        assert set(chunks) == {"nodes", "h", "y", "error_ratios"}
        assert all(len(parts) == 1 for parts in chunks.values())
        assert record["mesh_index"].tolist() == [0, 1]
        assert torch.equal(record["integral"], torch.tensor([0.5], dtype=torch.float64))

    def test_take_gradient_detaches(self):
        """With take_gradient=True every recorded tensor is detached."""
        results = _batch([0])
        results.integral = results.integral.clone().requires_grad_(True)
        results.loss = results.loss.clone().requires_grad_(True)
        results.y = results.y.clone().requires_grad_(True)
        record, chunks = {}, {}
        record = self.solver._record_results(
            record,
            chunks,
            True,
            results,
            torch.tensor([0]),
            result_device=self.solver.device,
        )
        assert not record["integral"].requires_grad
        assert not record["loss"].requires_grad
        assert not chunks["y"][0].requires_grad

    def test_later_batches_are_appended(self):
        """Rows stay in the order they were accepted: the loop's fields are
        one tensor, the other fields one chunk per batch, nothing merged."""
        record, chunks = _record(self.solver, [2, 0], [3, 1])
        assert record["mesh_index"].tolist() == [2, 0, 3, 1]
        assert record["mesh_quadratures"][:, 0].tolist() == [2.0, 0.0, 3.0, 1.0]
        assert [part[:, 0, 0].tolist() for part in chunks["y"]] == [[2, 0], [3, 1]]

    def test_sums_accumulated(self):
        """The integral, its error and the loss are summed across batches."""
        record, _ = _record(self.solver, [0], [1], [2])
        assert torch.equal(record["integral"], torch.tensor([1.5], dtype=torch.float64))
        assert torch.equal(record["loss"], torch.tensor([3.0], dtype=torch.float64))

    def test_tracked_variables_are_chunk_keys(self):
        """Each tracked variable is recorded under its own key, as a chunk."""
        record, chunks = {}, {}
        for mesh_index in ([1], [0]):
            batch = _batch(mesh_index)
            batch.tracked_variables = (batch.nodes.clone(), 2 * batch.nodes)
            record = self.solver._record_results(
                record,
                chunks,
                False,
                batch,
                torch.tensor(mesh_index),
                result_device=self.solver.device,
            )
        assert torch.equal(
            torch.cat(chunks["tracked_variables_0"]), torch.cat(chunks["nodes"])
        )
        assert torch.equal(
            torch.cat(chunks["tracked_variables_1"]), 2 * torch.cat(chunks["nodes"])
        )

    def test_changed_tracked_variables_raise(self):
        """A batch whose tracked variables differ from the record's raises."""
        record, chunks = _record(self.solver, [0])
        batch = _batch([1])
        batch.tracked_variables = (batch.nodes.clone(),)
        with pytest.raises(ValueError, match="different set of tracked variables"):
            self.solver._record_results(
                record,
                chunks,
                False,
                batch,
                torch.tensor([1]),
                result_device=self.solver.device,
            )

    def test_a_view_of_a_larger_array_is_copied(self):
        """A chunk that is a view of a larger array (the accepted rows moved to
        the front of a pass's values) is copied, so the array can be freed; a
        tensor that owns exactly its memory is kept without a copy."""
        record, chunks = _record(self.solver, [0])
        batch = _batch([1, 2])
        pass_values = torch.zeros(5, 4, 1, dtype=torch.float64)
        batch.y = pass_values[:2]  # the kept rows of a pass of 5
        whole = batch.nodes
        self.solver._record_results(
            record,
            chunks,
            False,
            batch,
            torch.tensor([1, 2]),
            result_device=self.solver.device,
        )
        y_chunk = chunks["y"][-1]
        assert y_chunk.data_ptr() != pass_values.data_ptr()
        assert y_chunk.untyped_storage().nbytes() == y_chunk.nbytes
        assert torch.equal(y_chunk, pass_values[:2])
        assert chunks["nodes"][-1] is whole


# ---------------------------------------------------------------------------
# _sort_record
# ---------------------------------------------------------------------------


class TestSortRecord:
    """Tests for _sort_record: put the record of a finished integration in mesh order."""

    def setup_method(self):
        self.solver = make_solver_for_unit_test()

    @pytest.mark.parametrize("T", [1, 2])
    def test_scrambled_to_mesh_order(self, T):
        """Rows recorded out of mesh order (two batches) come out in mesh
        order in every field, by their integer mesh index alone (any T); the
        sums are untouched, the chunks emptied and mesh_index removed."""
        record, chunks = _record(self.solver, [2, 0], [3, 1], T=T)
        record = self.solver._sort_record(record, chunks, _mesh(4, T), "cpu")
        expected = torch.arange(4, dtype=torch.float64)
        for key in ("nodes", "h", "y", "mesh_quadratures", "mesh_quadrature_errors"):
            assert torch.equal(record[key].reshape(4, -1)[:, 0], expected), key
        assert torch.equal(record["error_ratios"], expected)
        assert torch.equal(record["integral"], torch.tensor([1.0], dtype=torch.float64))
        assert torch.equal(record["loss"], torch.tensor([2.0], dtype=torch.float64))
        assert "mesh_index" not in record
        assert all(len(parts) == 0 for parts in chunks.values())

    def test_one_batch_in_order_is_not_copied(self):
        """A record of one batch in mesh order keeps its tensors: no field is
        copied, the values included (the common case of one pass)."""
        record, chunks = _record(self.solver, [0, 1, 2])
        before = {key: parts[0] for key, parts in chunks.items()}
        before["mesh_quadratures"] = record["mesh_quadratures"]
        record = self.solver._sort_record(record, chunks, _mesh(3), "cpu")
        assert all(record[key] is value for key, value in before.items())

    def test_batches_in_order_are_joined(self):
        """Batches recorded from left to right are joined in their order."""
        record, chunks = _record(self.solver, [0, 1], [2], [3, 4])
        record = self.solver._sort_record(record, chunks, _mesh(5), "cpu")
        assert record["y"][:, 0, 0].tolist() == [0, 1, 2, 3, 4]

    @staticmethod
    def _cuda_record(solver, with_y):
        """Two batches recorded out of mesh order on a CUDA solver, with one
        tracked variable, and y when ``with_y``, recorded on the CPU."""
        record, chunks = {}, {}
        for mesh_index in ([1], [0]):
            batch = _batch(mesh_index)
            for key in (
                "nodes",
                "h",
                "y",
                "mesh_quadratures",
                "mesh_quadrature_errors",
            ):
                setattr(batch, key, getattr(batch, key).cuda())
            batch.error_ratios = batch.error_ratios.cuda()
            batch.tracked_variables = (2 * batch.nodes,)
            if not with_y:
                batch.y = None
            record = solver._record_results(
                record,
                chunks,
                False,
                batch,
                torch.tensor(mesh_index, device="cuda"),
                result_device="cpu",
            )
        return record, chunks

    @needs_cuda
    def test_chunk_fields_end_on_the_given_device(self):
        """The fields of chunks other than the values are moved to the given
        device; the values are on the device they were recorded on, the CPU;
        the loop's fields stay on the solver's."""
        solver = adaptive_quadrature("uniform", "bosh3", device="cuda")
        record, chunks = self._cuda_record(solver, with_y=True)
        record = solver._sort_record(record, chunks, _mesh(2, device="cuda"), "cpu")
        assert record["y"].device.type == "cpu"
        assert record["nodes"].device.type == "cpu"
        assert record["mesh_quadratures"].device.type == "cuda"
        assert record["y"][:, 0, 0].tolist() == [0, 1]

    @needs_cuda
    def test_sort_record_leaves_values_in_place(self):
        """Without y (record_evaluations=False the record is sorted on the
        solver's device), the tracked variable recorded on the CPU is put in
        mesh order there, not moved to the GPU and back; nodes and widths end
        on the given device."""
        solver = adaptive_quadrature("uniform", "bosh3", device="cuda")
        record, chunks = self._cuda_record(solver, with_y=False)
        key = f"{solver._TRACKED_KEY_PREFIX}0"
        record = solver._sort_record(record, chunks, _mesh(2, device="cuda"), "cuda")
        assert "y" not in record
        assert record[key].device.type == "cpu"
        assert record[key][:, 0, 0].tolist() == [0, 2]
        assert record["nodes"].device.type == "cuda"
        assert record["h"].device.type == "cuda"

    @pytest.mark.parametrize(
        "mesh_index", [[[0, 1], [1]], [[0, 3], [1]]], ids=["twice", "gap"]
    )
    def test_record_that_does_not_cover_the_mesh_once_raises(self, mesh_index):
        """With runtime_checks, a subinterval recorded twice or a missing one
        (the record must cover the final mesh once) raises."""
        record, chunks = _record(self.solver, *mesh_index)
        with pytest.raises(AssertionError, match="cover the final mesh once"):
            self.solver._sort_record(record, chunks, _mesh(3), "cpu")

    @pytest.mark.parametrize("runtime_checks", [True, False])
    def test_swapped_rows_raise(self, runtime_checks):
        """Two rows of different widths swapped (the indices still cover the
        mesh once) raise with runtime_checks, as the recorded widths are not
        the mesh's; without it the record is put out of place silently."""
        self.solver.runtime_checks = runtime_checks
        record, chunks = _record(self.solver, [2, 0], [3, 1])
        record["mesh_index"] = torch.tensor([2, 3, 0, 1])  # 0 and 3 swapped
        if runtime_checks:
            with pytest.raises(AssertionError, match="recorded width"):
                self.solver._sort_record(record, chunks, _mesh(4), "cpu")
        else:
            record = self.solver._sort_record(record, chunks, _mesh(4), "cpu")
            assert record["h"][:, 0].tolist() == [3.0, 1.0, 2.0, 0.0]

    def test_record_of_another_mesh_raises(self):
        """A record that covers fewer subintervals than the mesh has raises."""
        record, chunks = _record(self.solver, [1, 0])
        with pytest.raises(AssertionError, match="2 subintervals, the final mesh 3"):
            self.solver._sort_record(record, chunks, _mesh(3), "cpu")

    def test_gradient_passes_through_the_ordering(self):
        """With take_gradient=False the record keeps the autograd graph: the
        gradient of the ordered values reaches each recorded value."""
        record, chunks = {}, {}
        leaves = []
        for mesh_index in ([2, 0], [1]):
            batch = _batch(mesh_index)
            batch.y = batch.y.clone().requires_grad_()
            leaves.append(batch.y)
            record = self.solver._record_results(
                record,
                chunks,
                False,
                batch,
                torch.tensor(mesh_index),
                result_device=self.solver.device,
            )
        record = self.solver._sort_record(record, chunks, _mesh(3), "cpu")
        weights = torch.arange(1.0, 4.0, dtype=torch.float64).view(3, 1, 1)
        (record["y"] * weights).sum().backward()
        assert leaves[0].grad[:, 0, 0].tolist() == [3.0, 1.0]
        assert leaves[1].grad[:, 0, 0].tolist() == [2.0]


def _cancelling_peak(t):
    """A smooth part cancelled by a narrow peak: the re-check and a dropped
    error_integral_reference remove accepted subintervals."""
    return (
        1.0
        + 0.5 * torch.sin(4.0 * math.pi * t)
        - 100.0 / math.sqrt(math.pi) * torch.exp(-1e4 * (t - 0.37) ** 2)
    )


def _tracked_peak(t):
    """The cancelling peak with two tracked variables."""
    return _cancelling_peak(t), (2 * t, torch.cos(t).repeat(1, 3))


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"take_gradient": True, "max_batch": 40},
        {"error_integral_reference": 10.0},
        {"use_absolute_error_ratio": False},
        {"f": _tracked_peak},
        {"f": _tracked_peak, "trade_speed_for_memory": True},
        {"record_evaluations": False},
        {"f": _tracked_peak, "record_evaluations": False},
        {"max_adaptive_splits": 3},
        {"method": "gk21"},
    ],
    ids=[
        "default",
        "take_gradient",
        "step7",
        "cumulative",
        "tracked",
        "trade",
        "no_record",
        "tracked_no_record",
        "split_cap",
        "gk21",
    ],
)
def test_every_record_path_returns_mesh_order(options):
    """Through every path of the record (removals by the re-check and by a
    dropped reference, cumulative mode, tracked variables, values moved early or
    not recorded, the split cap, batches of take_gradient=True, a method
    without end nodes), the returned subintervals are in mesh order and tile
    the interval, and runtime_checks=False returns the same numbers bit for
    bit."""
    options = dict(options)
    f = options.pop("f", _cancelling_peak)
    ctor = {
        key: options.pop(key)
        for key in ("use_absolute_error_ratio", "method")
        if key in options
    }
    out = {}
    for checks in (True, False):
        solver = adaptive_quadrature(
            "uniform",
            **({"method": "bosh3"} | ctor),
            atol=1e-9,
            rtol=1e-6,
            device="cpu",
            runtime_checks=checks,
        )
        torch.manual_seed(0)
        out[checks] = solver.integrate(
            f,
            mesh_init=torch.tensor([0.0], dtype=torch.float64),
            mesh_final=torch.tensor([1.0], dtype=torch.float64),
            **({"max_batch": 64, "take_gradient": False} | options),
        )
    result, state = out[True]
    nodes = result.nodes[:, 0]
    assert torch.all(nodes[1:] > nodes[:-1])
    assert len(state.mesh) > 2
    assert abs(float(result.h.sum()) - 1.0) < 1e-12
    other, other_state = out[False]
    for key in ("integral", "integral_error", "nodes", "h", "mesh_quadratures", "loss"):
        assert torch.equal(getattr(result, key), getattr(other, key)), key
    if result.y is not None:
        assert torch.equal(result.y, other.y)
    if f is _tracked_peak:
        assert torch.equal(result.tracked_variables[0], 2 * result.nodes)
    assert torch.equal(state.mesh, other_state.mesh)


@pytest.mark.parametrize("swap", [False, True], ids=["record", "swapped"])
@pytest.mark.parametrize("bounds_grad", [False, True], ids=["bounds", "bounds_grad"])
@pytest.mark.parametrize("take_gradient", TAKE_GRADIENT_VALUES, ids=TAKE_GRADIENT_IDS)
def test_width_check_end_to_end(take_gradient, bounds_grad, swap):
    """The recorded widths equal the final mesh's spacings bit for bit in an
    integration of several batches, also with a bound that requires grad
    (with take_gradient=True each batch is evaluated on a detached copy of
    the mesh), so runtime_checks passes; the record's mesh indices of the
    subintervals at 2 and 5 swapped before the final ordering (a wrong but
    valid permutation) raise."""
    solver = adaptive_quadrature(
        "uniform", "gk21", atol=1e-10, rtol=1e-10, device="cpu"
    )
    sort_record = solver._sort_record

    def corrupted(record, *args):
        rows = record["mesh_index"]
        if swap:
            at_2, at_5 = (
                int((rows == 2).nonzero()[0, 0]),
                int((rows == 5).nonzero()[0, 0]),
            )
            rows[at_2], rows[at_5] = 5, 2
        return sort_record(record, *args)

    solver._sort_record = corrupted
    a, b = (torch.tensor([x], dtype=torch.float64) for x in (0.0, 1.0))
    a.requires_grad_(bounds_grad), b.requires_grad_(bounds_grad)
    torch.manual_seed(0)
    run = lambda: solver.integrate(  # noqa: E731
        lambda t: torch.exp(-3 * t) * torch.sin(30 * t),
        mesh_init=a,
        mesh_final=b,
        take_gradient=take_gradient,
        max_batch=105,
    )
    if swap:
        with pytest.raises(AssertionError, match="recorded width"):
            run()
    else:
        result, _ = run()
        assert result.converged


@needs_cuda
@pytest.mark.parametrize("stage", ["removal", "final_ordering"])
def test_fields_are_copied_one_at_a_time(stage):
    """A removal by the re-check (each field's chunks joined) and the final
    ordering (each field written in mesh order) free the copy of one field
    before the next field is copied: with two tracked variables of F bytes
    each, neighbors in the record, the GPU holds at most one field more than
    the record (a name left holding the previous field's joined rows, or its
    last chunk, made it two)."""
    solver = adaptive_quadrature("uniform", "bosh3", device="cuda")
    record, chunks = {}, {}
    for mesh_index in ([3], [2, 0, 1]):  # out of mesh order, the last chunk large
        batch = _batch(mesh_index)
        for key in ("nodes", "h", "y", "mesh_quadratures", "mesh_quadrature_errors"):
            setattr(batch, key, getattr(batch, key).cuda())
        batch.error_ratios = batch.error_ratios.cuda()
        tracked = torch.ones(len(mesh_index), 4, 2**17, dtype=torch.float64).cuda()
        batch.tracked_variables = (tracked, 2 * tracked)
        record = solver._record_results(
            record,
            chunks,
            False,
            batch,
            torch.tensor(mesh_index, device="cuda"),
            result_device=solver.device,
        )
    del batch, tracked  # the record's chunks are the only names of the values
    field = 4 * 4 * 2**17 * 8
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    if stage == "removal":
        zero = torch.zeros(1, dtype=torch.float64, device="cuda")
        keep = torch.tensor([True, False, True, True], device="cuda")
        solver._remove_failed_record_panels(
            record, keep, chunks, lambda r: r.integral, zero, zero + 1, "cuda"
        )
    else:
        solver._sort_record(record, chunks, _mesh(4, device="cuda"), "cuda")
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - before < 1.3 * field


def _weighted(f, d):
    """f's one output repeated d times, each with its own weight."""
    w = torch.linspace(1.0, 1.001, d, dtype=torch.float64)
    return lambda t: f(t) * w


@needs_cuda
@pytest.mark.parametrize(
    ("method", "f", "options", "bound"),
    [
        ("gk21", _weighted(torch.sin, 4096), {"N_init_steps": 400}, 1.3),
        ("gk21", _weighted(lambda t: torch.sin(2e3 * t), 256), {}, 2.05),
        ("bosh3", _weighted(_cancelling_peak, 256), {}, 2.05),
        ("bosh3", _weighted(torch.sin, 4096), {"N_init_steps": 400}, 2.1),
    ],
    ids=["gk21_one_pass", "gk21_passes", "bosh3_removals", "bosh3_one_pass"],
)
def test_record_device_peak_at_the_end(method, f, options, bound):
    """The record's device holds at most about twice the recorded values R over
    a whole call: the final ordering's chunks and array in mesh order (2 R),
    or for one pass of a method without end nodes the values once (the join is
    a view). A CPU solver keeps its record on the GPU (result_device="cuda"),
    the code path of the host with exact allocator numbers. The join copied
    the values (2.15 R for gk21) and the reuse mesh held up to six arrays of
    one number per subinterval and output beside the values (2.5 R for
    bosh3, whose four nodes make such an array a quarter of R)."""
    solver = adaptive_quadrature(
        "uniform", method, atol=1e-9, rtol=1e-6, device="cpu", dtype=torch.float64
    )
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result, _ = solver.integrate(
        f,
        mesh_init=torch.tensor([0.0], dtype=torch.float64),
        mesh_final=torch.tensor([1.0], dtype=torch.float64),
        take_gradient=False,
        random_initial_mesh=False,
        result_device="cuda",
        **options,
    )
    torch.cuda.synchronize()
    values = len(result.h) * solver.C * result.y.shape[-1] * 8
    assert torch.cuda.max_memory_allocated() - before < bound * values


@pytest.mark.parametrize("record_evaluations", [True, False])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=needs_cuda)])
@pytest.mark.parametrize("method", ["gk21", "bosh3"])
def test_result_shares_no_storage_with_f(device, method, record_evaluations):
    """With the record on the solver's device, a one-pass call (every
    subinterval of the starting mesh accepted, so one call of f covers the
    pass and its output is recorded as it is) returns values, nodes and
    tracked variables that share storage with nothing f returned or was given,
    and not with each other: f = t (its output is its input) and an f that
    keeps its outputs and inputs, with and without the values recorded.
    ``max_batch`` is given so that no test call of f comes before the
    pass."""
    kept = []

    def f(t):
        kept.extend([t, t])
        return t, (t,)

    solver = adaptive_quadrature("uniform", method, device=device, dtype=torch.float64)
    result, _ = solver.integrate(
        f,
        mesh_init=torch.tensor([0.0], dtype=torch.float64, device=device),
        mesh_final=torch.tensor([1.0], dtype=torch.float64, device=device),
        result_device=device,
        max_batch=10_000,
        record_evaluations=record_evaluations,
    )
    assert len(kept) == 2  # one call of f
    assert (result.y is None) == (not record_evaluations)
    returned = [result.y] if record_evaluations else []
    returned += [result.nodes, *result.tracked_variables]
    storages = [x.untyped_storage().data_ptr() for x in returned + kept[:1]]
    assert len(set(storages)) == len(storages)


@needs_cuda
@pytest.mark.parametrize(
    "options",
    [
        {"take_gradient": False},
        {"take_gradient": False, "trade_speed_for_memory": True},
        {"take_gradient": True},
    ],
    ids=["split", "trade", "take_gradient"],
)
def test_tracked_off_the_solver_device_shares_no_storage(options):
    """A tracked variable f returns already on result_device (the CPU, for a
    CUDA solver) is not moved there by PadaQuad, so it is copied once when f
    returns it: the result's tracked variable, a view of its record for gk21
    (no shared nodes), shares no storage with what f returned. One pass, one
    call of f covering it."""
    returned = []

    def f(t):
        tracked = 2 * t.cpu()
        returned.append(tracked)
        return t, (tracked,)

    solver = adaptive_quadrature("uniform", "gk21", device="cuda", dtype=torch.float64)
    result, _ = solver.integrate(
        f,
        mesh_init=torch.tensor([0.0], dtype=torch.float64, device="cuda"),
        mesh_final=torch.tensor([1.0], dtype=torch.float64, device="cuda"),
        result_device="cpu",
        max_batch=10_000,
        **options,
    )
    assert len(returned) == 1  # one call of f
    tracked = result.tracked_variables[0]
    assert torch.equal(tracked, 2 * result.nodes)
    assert tracked.untyped_storage().data_ptr() != (
        returned[0].untyped_storage().data_ptr()
    )


@needs_cuda
def test_call_f_copies_only_tracked_off_the_solver_device():
    """_call_f returns a tracked variable on the solver's device as the tensor
    f returned (no copy, the usual case) and copies one f returned on another
    device."""
    returned = []

    def f(t):
        returned.extend([2 * t, (3 * t).cpu()])
        return t, tuple(returned)

    solver = adaptive_quadrature("uniform", "gk21", device="cuda", dtype=torch.float64)
    points = torch.linspace(0, 1, 5, dtype=torch.float64, device="cuda")[:, None]
    _, tracked = solver._call_f(f, (), points, True)
    assert tracked[0] is returned[0]
    assert tracked[1] is not returned[1]
    assert torch.equal(tracked[1], returned[1])
    assert tracked[1].untyped_storage().data_ptr() != (
        returned[1].untyped_storage().data_ptr()
    )


class TestFlattenOutput:
    """_flatten_output writes the joined values into one array."""

    @staticmethod
    def _joined(panel_array):
        """The former two-copy formula, as the reference."""
        return torch.concatenate(
            [panel_array[0], torch.flatten(panel_array[1:, 1:], 0, 1)], dim=0
        )

    @pytest.mark.parametrize("n", [1, 2, 5])
    @pytest.mark.parametrize("c", [2, 4])
    @pytest.mark.parametrize("rest", [(), (3,), (2, 3)])
    @pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.int64])
    def test_equals_concatenation(self, n, c, rest, dtype):
        panel_array = torch.arange(n * c * math.prod(rest)).reshape(n, c, *rest)
        panel_array = panel_array.to(dtype)
        solver = make_solver_for_unit_test()
        out = solver._flatten_output(panel_array)
        assert out.dtype == dtype
        assert torch.equal(out, self._joined(panel_array))

    @pytest.mark.parametrize(
        "fractions",
        [[0.2, 0.8], [0.0, 2 / 3], [1 / 3, 1.0]],
        ids=["none", "start", "end"],
    )
    @pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=needs_cuda)])
    def test_no_shared_node_keeps_every_row(self, fractions, device):
        """Without a node at both ends neighbouring subintervals share no
        node (Gauss-Kronrod has none, a Radau-type rule one), so every row is
        an evaluated point of its own: N * C rows, in order. On the solver's
        device (the CPU here) they are copied, since the array may be f's own
        output; elsewhere the array was made by the move to result_device,
        and the rows are a view of it (a copy held the values twice at the
        end of a call)."""
        solver = make_solver_for_unit_test()
        c = torch.tensor(fractions, dtype=torch.float64)
        solver.method = UniformMethodClass(
            degree=0,
            error_exponent=2,
            tableau=_Tableau(c=c, b=torch.full_like(c, 0.5), b_error=0 * c),
        )
        panel_array = torch.arange(24, dtype=torch.float64, device=device)
        panel_array = panel_array.reshape(3, 2, 4)
        out = solver._flatten_output(panel_array)
        assert torch.equal(out, panel_array.reshape(6, 4))
        assert (out.data_ptr() == panel_array.data_ptr()) == (device != "cpu")

    def test_gradient_equals_concatenation(self):
        """The gradient reaches every value as through the concatenation."""
        g = torch.Generator().manual_seed(0)
        values = torch.randn(4, 3, 2, generator=g, dtype=torch.float64)
        weights = torch.randn(4 * 2 + 1, 2, generator=g, dtype=torch.float64)
        solver = make_solver_for_unit_test()
        grads = []
        for flatten in (solver._flatten_output, self._joined):
            panel_array = values.clone().requires_grad_()
            (flatten(panel_array) * weights).sum().backward()
            grads.append(panel_array.grad)
        assert torch.equal(grads[0], grads[1])
