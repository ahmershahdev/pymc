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
import pytest

import pymc as pm

from pymc.step_methods import CompoundStep
from pymc.step_methods.slicer import Slice
from tests import sampler_fixtures as sf
from tests.helpers import RVsAssignmentStepsTester, StepMethodTester

SEED = 20240920


class TestSliceUniform(sf.SliceFixture, sf.UniformFixture):
    n_samples = 10000
    tune = 1000
    burn = 0
    chains = 4
    min_n_eff = 5000
    rtol = 0.1
    atol = 0.05
    step_args = {"rng": np.random.default_rng(SEED)}


class TestStepSlicer(StepMethodTester):
    @pytest.mark.parametrize(
        "step_fn, draws",
        [
            (lambda *_: Slice(), 2000),
            (lambda *_: Slice(blocked=True), 2000),
        ],
        ids=str,
    )
    def test_step_continuous(self, step_fn, draws):
        self.step_continuous(step_fn, draws)


class TestRVsAssignmentSlicer(RVsAssignmentStepsTester):
    @pytest.mark.parametrize("step, step_kwargs", [(Slice, {})])
    def test_continuous_steps(self, step, step_kwargs):
        self.continuous_steps(step, step_kwargs)


@pytest.mark.parametrize("shape", [(), (3,), (2, 2)])
def test_record_slice_width(shape):
    with pm.Model() as model:
        pm.Normal("x", shape=shape)
        step = Slice(record_width=True, rng=42)
        plain = Slice(rng=42)
        point = model.initial_point()

    point, (stats,) = step.step(point)
    assert stats["slice_width_x"].shape == point["x"].shape
    np.testing.assert_array_equal(stats["slice_width_x"], step.w.reshape(shape))
    assert not np.shares_memory(stats["slice_width_x"], step.w)
    step.stop_tuning()
    _, (frozen,) = step.step(point)
    np.testing.assert_array_equal(frozen["slice_width_x"], stats["slice_width_x"])
    assert "slice_width_x" not in plain.stats_dtypes_shapes
    assert "slice_width_x" not in plain.step(point)[1][0]


def test_slice_width_trace():
    with pm.Model():
        pm.Normal("x", shape=3)
        with pytest.warns(FutureWarning, match="return_inferencedata=False"):
            trace = pm.sample(
                draws=4,
                tune=2,
                chains=1,
                cores=1,
                step=Slice(record_width=True),
                random_seed=42,
                return_inferencedata=False,
                compute_convergence_checks=False,
                progressbar=False,
            )

    widths = trace.get_sampler_stats("slice_width_x")
    assert widths.shape == (4, 3)
    assert np.all(widths > 0)
    np.testing.assert_array_equal(widths, np.broadcast_to(widths[0], widths.shape))


@pytest.mark.parametrize("blocked", [False, True])
def test_slice_width_multiple_variables(blocked):
    with pm.Model():
        pm.Normal("x")
        pm.Normal("y", shape=3)
        step = Slice(record_width=True, blocked=blocked)
        assert isinstance(step, CompoundStep) == (not blocked)
        idata = pm.sample(
            draws=4,
            tune=2,
            chains=1,
            cores=1,
            step=step,
            random_seed=42,
            compute_convergence_checks=False,
            progressbar=False,
        )

    stats = idata.sample_stats
    assert stats["slice_width_x"].shape == (1, 4)
    assert stats["slice_width_y"].shape == (1, 4, 3)
    for var in ("x", "y"):
        widths = stats[f"slice_width_{var}"].values
        assert np.all(widths > 0)
        np.testing.assert_array_equal(widths, np.broadcast_to(widths[:, :1], widths.shape))
