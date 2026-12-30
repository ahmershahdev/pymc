#   Copyright 2024 - present The PyMC Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.

import numpy as np
import numpy.testing as npt
import pytest

import pymc as pm

from pymc.backends import base, ndarray
from pymc.step_methods import BlockedStep
from tests.backends import fixtures as bf

STATS1 = [{"a": np.float64, "b": bool}]

STATS2 = [
    {"a": np.float64},
    {
        "a": np.float64,
        "b": np.int64,
    },
]


class VariableLengthStep(BlockedStep):
    stats_dtypes_shapes = {"length": (np.int64, [])}

    def __init__(self):
        self.vars = pm.modelcontext(None).value_vars

    def step(self, point):
        n = self.rng.integers(1, 5)
        values = self.rng.normal(size=n)
        return {"n": np.asarray(n), "x": values}, [{"length": n}]


class TestRaggedTrace:
    @pytest.fixture
    def model(self):
        with pm.Model() as model:
            n = pm.DiscreteUniform("n", 1, 4)
            x = pm.Normal("x", size=n)
            pm.Deterministic("total", x.sum())
        return model

    def test_sample(self, model):
        with model:
            backend = ndarray.NDArray(ragged_vars="x")
            data = pm.sample(
                draws=10,
                tune=2,
                chains=2,
                cores=1,
                step=VariableLengthStep(),
                trace=backend,
                random_seed=42,
                discard_tuned_samples=False,
                progressbar=False,
                compute_convergence_checks=False,
            )
        assert not backend.samples
        for group in (data.posterior, data.warmup_posterior):
            assert group.x.dims == ("chain", "draw")
            assert group.x.dtype == object
            assert group.n.dtype != object
            for idx, n in np.ndenumerate(group.n.values):
                assert group.x.values[idx].shape == (n,)
                npt.assert_allclose(group.x.values[idx].sum(), group.total.values[idx])
        assert np.unique(data.posterior.n).size > 1
        npt.assert_array_equal(data.posterior.n, data.sample_stats.length)

    def test_record_copies_values(self, model):
        trace = ndarray.NDArray(model=model, ragged_vars=["x"])
        trace.setup(draws=2, chain=0)
        x = np.ones(2)
        trace.record({"n": np.array(2), "x": x}, in_warmup=False)
        x[:] = 0
        trace.record({"n": np.array(1), "x": x[:1]}, in_warmup=False)
        trace.close()
        npt.assert_array_equal(trace.point(0)["x"], [1, 1])
        npt.assert_array_equal(trace[1:].point(0)["x"], [0])

    @pytest.mark.parametrize(
        "cores, checks, message",
        [(2, False, "cores=1"), (1, True, "compute_convergence_checks=False")],
    )
    def test_incompatible_options(self, model, cores, checks, message):
        with model, pytest.raises(ValueError, match=message):
            pm.sample(
                step=VariableLengthStep(),
                trace=ndarray.NDArray(ragged_vars=["x"]),
                chains=2,
                cores=cores,
                compute_convergence_checks=checks,
            )

    def test_unknown_name(self, model):
        with pytest.raises(ValueError, match="missing"):
            ndarray.NDArray(model=model, ragged_vars=["missing"])


class TestNDArray0dSampling(bf.SamplingTestCase):
    backend = ndarray.NDArray
    name = None
    shape = ()


class TestNDArray0dSamplingStats1(bf.SamplingTestCase):
    backend = ndarray.NDArray
    name = None
    sampler_vars = STATS1
    shape = ()


class TestNDArray0dSamplingStats2(bf.SamplingTestCase):
    backend = ndarray.NDArray
    name = None
    sampler_vars = STATS2
    shape = ()


class TestNDArray1dSampling(bf.SamplingTestCase):
    backend = ndarray.NDArray
    name = None
    shape = 2


class TestNDArray2dSampling(bf.SamplingTestCase):
    backend = ndarray.NDArray
    name = None
    shape = (2, 3)


class TestNDArrayStats(bf.StatsTestCase):
    backend = ndarray.NDArray
    name = None
    shape = (2, 3)


class TestNDArray0dSelection(bf.SelectionTestCase):
    backend = ndarray.NDArray
    name = None
    shape = ()
    sampler_vars = STATS1


class TestNDArray0dSelection2(bf.SelectionTestCase):
    backend = ndarray.NDArray
    name = None
    shape = ()
    sampler_vars = STATS2


class TestNDArray0dSelectionStats1(bf.SelectionTestCase):
    backend = ndarray.NDArray
    name = None
    shape = ()
    sampler_vars = STATS2


class TestNDArray0dSelectionStats2(bf.SelectionTestCase):
    backend = ndarray.NDArray
    name = None
    shape = ()


class TestNDArray1dSelection(bf.SelectionTestCase):
    backend = ndarray.NDArray
    name = None
    shape = 2


class TestNDArray2dSelection(bf.SelectionTestCase):
    backend = ndarray.NDArray
    name = None
    shape = (2, 3)


class TestMultiTrace(bf.ModelBackendSetupTestCase):
    name = None
    backend = ndarray.NDArray
    shape = ()

    def setup_method(self):
        super().setup_method()
        self.strace0 = self.strace

        super().setup_method()
        self.strace1 = self.strace

    def test_multitrace_nonunique(self):
        with pytest.raises(ValueError):
            base.MultiTrace([self.strace0, self.strace1])

    def test_multitrace_iter_notimplemented(self):
        mtrace = base.MultiTrace([self.strace0])
        with pytest.raises(NotImplementedError):
            for _ in mtrace:
                pass


class TestSqueezeCat:
    def setup_method(self):
        self.x = np.arange(10)
        self.y = np.arange(10, 20)

    def test_combine_false_squeeze_false(self):
        expected = [self.x, self.y]
        result = base._squeeze_cat([self.x, self.y], False, False)
        npt.assert_equal(result, expected)

    def test_combine_true_squeeze_false(self):
        expected = [np.concatenate([self.x, self.y])]
        result = base._squeeze_cat([self.x, self.y], True, False)
        npt.assert_equal(result, expected)

    def test_combine_false_squeeze_true_more_than_one_item(self):
        expected = [self.x, self.y]
        result = base._squeeze_cat([self.x, self.y], False, True)
        npt.assert_equal(result, expected)

    def test_combine_false_squeeze_true_one_item(self):
        expected = self.x
        result = base._squeeze_cat([self.x], False, True)
        npt.assert_equal(result, expected)

    def test_combine_true_squeeze_true(self):
        expected = np.concatenate([self.x, self.y])
        result = base._squeeze_cat([self.x, self.y], True, True)
        npt.assert_equal(result, expected)
