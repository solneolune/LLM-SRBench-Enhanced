"""
Enhanced Experience Buffer
--------------------------
Extends the original ExperienceBuffer from buffer.py with three modifications.
No original files were changed.

Enhancement 1: Complexity-Penalized Scoring
  If two equations fit the data equally well, we should preger the simpler one. This is just Occam's Razor applied to equation search. The shorter and cleaner equations tend to generalize better and are actually useful scientifically rather than just numerically convenient.
  The original code scores equations purely by MSE, the lower the better. We add a penalty term that grows alongside equation complexity and is measured by counting operators, numpy calls and free parameters.
  
  Original: score = -MSE  (from evaluator's BFGS fit)
  New:     score = -MSE - lambda_c * log(complexity(equation))

Enhancement 2: Diversity-Aware Island Reset
  The original reset copies founders purely from highest-scoring
  islands. This causes population collapse since all islands converge into the
  same equation family resulting in losing diversity.
  Our suggested fix finds out how diverse each island's search has been by measuring the spread of complexities it explored. When choosing a founder, we balance the score againt diversity so that islands which explored both simple and complex forms get preferential treatment.
  
  Original: founder = random.choice(keep_islands_by_score)
  New:     founder = argmax(score_rank + lambda_d * diversity_rank)
  
  diversity_rank is based on the std deviation of equation complexities seen on that island, high std means it explored a wider range.

Enhancement 3: Complexity-Stratified Temperature Annealing
  The LLM's sampling templerature controls how creative or random its equation suggestions are. The original schedule just decays temperature on a fixed timer regardless of what's in the buffer.
  Our new version checks whether the current buffer is dominated by complex equations. If the mean complexity is above the threschold, we will bump the temperature back up slightly so that if the search has drifted into overly complicated territory, we want to encourage the model to try something structurelly simpler rather than keep elaborating on what is already there.
  
  Original: temperature decays on fixed schedule (period=30000)
  New:     temperature gets a bonus when mean complexity > threshold, pushing the LLM to explore structurally simpler hypotheses.
"""

from __future__ import annotations

import re
import time
import numpy as np
from typing import Any, Mapping

from llmsr import code_manipulation
from llmsr import config as config_lib
from llmsr.buffer import ExperienceBuffer, Island, _reduce_score


ScoresPerTest = Mapping[Any, float]


def measure_complexity(code: str) -> int:
    """
    Count structural complexity of an equation body.
    Lower = simpler = more interpretable.
    
    We count:
    - Arithmetic operators
    - numpy function calls
    - params[] accesses (each free parameter adds complexity)
    - Line length penalty
    """
    if not code or not code.strip():
        return 100
    
    ops     = len(re.findall(r'[\+\-\*\/\^]', code))
    np_fns  = len(re.findall(r'np\.\w+', code)) * 2   # transcendentals cost more
    params  = len(re.findall(r'params\[\d+\]', code))
    lines   = sum(len(l) // 25 for l in code.split('\n') if l.strip())
    
    return max(1, ops + np_fns + params + lines)


# Enhanced Buffer

class EnhancedExperienceBuffer(ExperienceBuffer):
    """
    Enhanced version of ExperienceBuffer.
    Inherits everything; only overrides 3 methods.
    
    Args:
        config: Same ExperienceBufferConfig as original
        template: Same program template as original
        function_to_evolve: Same function name as original
        lambda_c: Weight for complexity penalty (default 0.01)
        lambda_d: Weight for diversity in island reset (default 0.1)
        complexity_threshold: Mean complexity above which temperature is boosted
    """

    def __init__(
        self,
        config: config_lib.ExperienceBufferConfig,
        template: code_manipulation.Program,
        function_to_evolve: str,
        lambda_c: float = 0.01,
        lambda_d: float = 0.1,
        complexity_threshold: float = 20.0,
    ):
        super().__init__(config, template, function_to_evolve)
        
        self.lambda_c = lambda_c
        self.lambda_d = lambda_d
        self.complexity_threshold = complexity_threshold
        
        # Track complexity history per island (for diversity measurement)
        self._island_complexities: list[list[int]] = [
            [] for _ in range(config.num_islands)
        ]

    # Enhancement 1: Complexity-penalized scoring 

    def _register_program_in_island(
        self,
        program: code_manipulation.Function,
        island_id: int,
        scores_per_test: ScoresPerTest,
        **kwargs
    ) -> None:
        """
        Override: apply complexity penalty before storing in island.
        The original stores raw scores_per_test.
        We subtract lambda_c * log(complexity) from each test score.
        """
        complexity = measure_complexity(program.body)
        
        # Enhancement 2: Track for diversity measurement
        if island_id < len(self._island_complexities):
            self._island_complexities[island_id].append(complexity)
        
        # Apply complexity penalty to scores
        penalty = self.lambda_c * np.log(max(1, complexity))
        penalized_scores = {
            k: v - penalty
            for k, v in scores_per_test.items()
        }
        
        # Call real parent method with penalized scores
        super()._register_program_in_island(
            program, island_id, penalized_scores, **kwargs
        )

    # Enhancement 2: Diversity-aware island reset

    def _island_diversity(self, island_id: int) -> float:
        """
        Diversity of island = std deviation of equation complexities seen.
        High diversity = island explored both simple and complex structures.
        """
        cmplxs = self._island_complexities[island_id]
        if len(cmplxs) < 2:
            return 0.0
        return float(np.std(cmplxs))

    def reset_islands(self) -> None:
        """
        Choose founders based on score AND diversity, not score alone.
        """
        indices_sorted_by_score: np.ndarray = np.argsort(
            self._best_score_per_island +
            np.random.randn(len(self._best_score_per_island)) * 1e-6
        )
        num_to_reset = self._config.num_islands // 2
        reset_ids = indices_sorted_by_score[:num_to_reset]
        keep_ids  = indices_sorted_by_score[num_to_reset:]

        for island_id in reset_ids:
            # Scores of keep islands
            keep_scores = np.array([
                self._best_score_per_island[i] for i in keep_ids
            ], dtype=float)
            
            # Diversity of keep islands
            keep_diversity = np.array([
                self._island_diversity(i) for i in keep_ids
            ], dtype=float)
            
            # Normalize both to [0, 1]
            def safe_norm(arr):
                r = arr - arr.min()
                denom = r.max()
                return r / denom if denom > 1e-10 else np.zeros_like(r)
            
            combined = safe_norm(keep_scores) + self.lambda_d * safe_norm(keep_diversity)
            founder_idx = int(np.argmax(combined))
            founder_island_id = keep_ids[founder_idx]

            self._islands[island_id] = Island(
                self._template,
                self._function_to_evolve,
                self._config.functions_per_prompt,
                self._config.cluster_sampling_temperature_init,
                self._config.cluster_sampling_temperature_period,
            )
            self._best_score_per_island[island_id] = -float('inf')
            self._island_complexities[island_id] = []

            founder = self._best_program_per_island[founder_island_id]
            founder_scores = self._best_scores_per_test_per_island[founder_island_id]
            if founder is not None and founder_scores is not None:
                self._register_program_in_island(founder, island_id, founder_scores)

    # Enhancement 3: Complexity-stratified temperature

    def get_prompt(self):
        """
        If mean equation complexity across all islands is high,
        temporarily boost island sampling temperature to escape the complex region.
        """
        all_complexities = [
            c for cs in self._island_complexities for c in cs
        ]
        
        if len(all_complexities) >= 10:
            mean_complexity = float(np.mean(all_complexities))
            
            if mean_complexity > self.complexity_threshold:
                # Boost temperature: increase init temp of all islands slightly, this will make the LLM sample more diverse
                boost = min(0.05, 0.005 * (mean_complexity - self.complexity_threshold))
                for island in self._islands:
                    if hasattr(island, '_cluster_sampling_temperature_init'):
                        island._cluster_sampling_temperature_init = min(
                            0.5,
                            island._cluster_sampling_temperature_init + boost
                        )
        
        return super().get_prompt()
