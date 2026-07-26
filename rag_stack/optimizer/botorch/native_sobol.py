# Adapted in part from Ax, Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Ax Sobol compatibility for constrained, discrete semantic parameters.

Ax's native polytope fallback reuses the last rounded arm as its starting point.
That arm can lie on a vertex from which HitAndRun cannot move, yielding only
duplicates on the next call. Ask BoTorch to compute an interior point instead.
The Sobol sequence, native rejection/deduplication, fallback seed, rounding and
checkpoint cursor otherwise follow Ax's implementation unchanged.

The generation method is adapted from Ax's MIT-licensed RandomGenerator.gen
and SobolGenerator.gen. This separate registry entry leaves stock Ax untouched.
"""
from collections.abc import Callable
import logging

import numpy as np
import numpy.typing as npt
from ax.adapter.registry import GENERATOR_KEY_TO_GENERATOR_SETUP, GeneratorRegistryBase
from ax.core.search_space import SearchSpaceDigest
from ax.exceptions.core import SearchSpaceExhausted
from ax.generators.random.sobol import SobolGenerator
from ax.generators.types import TConfig
from ax.generators.utils import DEFAULT_MAX_RS_DRAWS, rejection_sample, tunable_feature_indices
from ax.utils.common.typeutils import assert_is_instance_of_tuple
from botorch.utils.sampling import HitAndRunPolytopeSampler


logger = logging.getLogger(__name__)


class NativeSobolGenerator(SobolGenerator):
    """Native Ax sampling with a freshly solved polytope interior on fallback."""

    def gen(
        self,
        n: int,
        search_space_digest: SearchSpaceDigest,
        linear_constraints: tuple[npt.NDArray, npt.NDArray] | None = None,
        fixed_features: dict[int, float] | None = None,
        model_gen_options: TConfig | None = None,
        rounding_func: Callable[[npt.NDArray], npt.NDArray] | None = None,
        generated_points: npt.NDArray | None = None,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        tf_indices = tunable_feature_indices(
            bounds=search_space_digest.bounds, fixed_features=fixed_features,
        )
        if len(tf_indices) > 0:
            self.init_engine(len(tf_indices))
        self._bounds = np.array(search_space_digest.bounds)
        continuous_indices = (
            set(range(len(search_space_digest.feature_names)))
            - set(search_space_digest.discrete_choices)
            - set(fixed_features or {})
        )
        max_draws = DEFAULT_MAX_RS_DRAWS
        if model_gen_options:
            max_draws = int(assert_is_instance_of_tuple(
                model_gen_options.get("max_rs_draws", DEFAULT_MAX_RS_DRAWS),
                (int, float),
            ))
        sampling_options = dict(
            n=n,
            d=len(search_space_digest.bounds),
            tunable_feature_indices=tf_indices,
            linear_constraints=linear_constraints,
            deduplicate=self.deduplicate,
            max_draws=max_draws,
            fixed_features=fixed_features,
            rounding_func=rounding_func,
            existing_points=generated_points,
        )
        try:
            points, _ = rejection_sample(
                gen_unconstrained=self._gen_unconstrained, **sampling_options,
            )
        except SearchSpaceExhausted:
            if not (continuous_indices or self.fallback_to_sample_polytope):
                raise
            logger.warning(
                "Native Sobol rejection sampling exhausted its draw budget; "
                "using Ax's polytope fallback with a fresh interior point."
            )
            num_generated = len(generated_points) if generated_points is not None else 0
            kwargs = {"n_burnin": 100, "n_thinning": 20}
            kwargs.update(self.polytope_sampler_kwargs)
            sampler = HitAndRunPolytopeSampler(
                inequality_constraints=self._convert_inequality_constraints(linear_constraints),
                equality_constraints=self._convert_equality_constraints(
                    d=len(search_space_digest.bounds), fixed_features=fixed_features,
                ),
                bounds=self._convert_bounds(bounds=search_space_digest.bounds),
                # A rounded feasible arm need not be a usable interior point.
                interior_point=None,
                seed=self.seed + num_generated,
                **kwargs,
            )

            def gen_polytope_sampler(n, d, tunable_feature_indices, fixed_features=None):
                # Native fixed-feature equalities already constrain the sampler.
                return sampler.draw(n=n).numpy()

            points, _ = rejection_sample(
                gen_unconstrained=gen_polytope_sampler, **sampling_options,
            )
        if self.engine:
            self.init_position = self.engine.num_generated
        return points, np.ones(len(points))


class NativeGenerators(GeneratorRegistryBase):
    """Local registration; does not replace Ax's built-in Sobol generator."""

    SOBOL = "RAGStackSobol"

    @property
    def GENERATOR_KEY_TO_GENERATOR_SETUP(self):
        return {self.SOBOL.value: GENERATOR_KEY_TO_GENERATOR_SETUP["Sobol"]._replace(
            generator_class=NativeSobolGenerator,
        )}
