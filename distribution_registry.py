from scipy import stats
from typing import Dict, Callable, Tuple
import numpy as np

class DistributionRegistry:
    """Central registry for all supported distributions."""
    # ============================================================
    # EXISTING METHODS (keep as-is)
    # ============================================================
    @staticmethod
    def get_rvs_function(dist_type: str) -> Callable:
        """Return the random sampling function for a distribution."""
        registry = {
            'Skew-Normal': stats.skewnorm.rvs,
            'Weibull': stats.weibull_min.rvs,
            'Lognormal': stats.lognorm.rvs,
            'Gamma': stats.gamma.rvs,
            'Normal': stats.norm.rvs,
        }
        return registry[dist_type]

    @staticmethod
    def get_stats_function(dist_type: str) -> Callable:
        """Return the stats function for a distribution."""
        registry = {
            'Skew-Normal': stats.skewnorm.stats,
            'Weibull': stats.weibull_min.stats,
            'Lognormal': stats.lognorm.stats,
            'Gamma': stats.gamma.stats,
            'Normal': stats.norm.stats,
        }
        return registry[dist_type]

    @staticmethod
    def get_ppf_function(dist_type: str) -> Callable:
        """Return the inverse CDF (ppf) for a distribution."""
        registry = {
            'Skew-Normal': stats.skewnorm.ppf,
            'Weibull': stats.weibull_min.ppf,
            'Lognormal': stats.lognorm.ppf,
            'Gamma': stats.gamma.ppf,
            'Normal': stats.norm.ppf,
        }
        return registry[dist_type]

    @staticmethod
    def extract_params(player_data: Dict, dist_type: str) -> Dict:
        """Extract the correct parameters for each distribution type."""
        if dist_type == 'Skew-Normal':
            return {'a': player_data['alpha'], 'loc': player_data['loc'], 'scale': player_data['scale']}
        elif dist_type == 'Weibull':
            return {'c': player_data['alpha'], 'loc': player_data['loc'], 'scale': player_data['scale']}
        elif dist_type == 'Lognormal':
            return {'s': player_data['alpha'], 'loc': player_data['loc'], 'scale': player_data['scale']}
        elif dist_type == 'Gamma':
            return {'a': player_data['alpha'], 'loc': player_data['loc'], 'scale': player_data['scale']}
        elif dist_type == 'Normal':
            return {'loc': player_data['loc'], 'scale': player_data['scale']}
        else:
            raise ValueError(f"Unknown distribution type: {dist_type}")

    # ============================================================
    # NEW: TRUNCATED SAMPLING METHODS
    # ============================================================

    @staticmethod
    def _get_base_distribution(dist_type: str):
        """
        Get the scipy.stats distribution object for a given type.
        Args:
            dist_type: Distribution name ('Skew-Normal', 'Gamma', etc.)
        Returns:
            scipy.stats distribution object
        """
        dist_map = {
            'Skew-Normal': stats.skewnorm,
            'Weibull': stats.weibull_min,
            'Lognormal': stats.lognorm,
            'Gamma': stats.gamma,
            'Normal': stats.norm,
        }

        if dist_type not in dist_map:
            raise ValueError(f"Unknown distribution type: {dist_type}")

        return dist_map[dist_type]

    @staticmethod
    def sample_truncated(dist_type: str,
                         params: Dict,
                         lower_bound: float,
                         upper_bound: float,
                         size: int = 1,
                         random_state=None) -> np.ndarray:
        """
        Sample from a truncated distribution using inverse CDF method.
        Works with pre-fitted truncated parameters (from ImprovedTruncatedDistribution).
        Guarantees all samples are within [lower_bound, upper_bound].
        Method:
            1. Calculate CDF at bounds: P(X ≤ lower) and P(X ≤ upper)
            2. Generate uniform random in [CDF(lower), CDF(upper)]
            3. Apply inverse CDF to get samples in bounds

        Args:
            dist_type: Distribution name ('Skew-Normal', 'Gamma', etc.)
            params: Distribution parameters as dict (e.g., {'a': -2, 'loc': 20, 'scale': 5})
            lower_bound: Lower truncation bound
            upper_bound: Upper truncation bound
            size: Number of samples to generate
            random_state: Random state for reproducibility

        Returns:
            Array of samples guaranteed to be in [lower_bound, upper_bound]
        """
        # Get base distribution
        base_dist = DistributionRegistry._get_base_distribution(dist_type)

        # Convert params dict to tuple for scipy
        params_tuple = tuple(params.values())

        # Calculate CDF at bounds
        cdf_lower = base_dist.cdf(lower_bound, *params_tuple)
        cdf_upper = base_dist.cdf(upper_bound, *params_tuple)

        # Handle edge case: virtually no probability mass in bounds
        if cdf_upper - cdf_lower < 1e-10:
            # Return midpoint (degenerate case)
            return np.full(size, (lower_bound + upper_bound) / 2)

        # Generate uniform random in [cdf_lower, cdf_upper]
        if random_state is not None:
            if isinstance(random_state, np.random.Generator):
                rng = random_state
            else:
                rng = np.random.default_rng(random_state)
            u = rng.uniform(cdf_lower, cdf_upper, size=size)
        else:
            u = np.random.uniform(cdf_lower, cdf_upper, size=size)

        # Apply inverse CDF to get truncated samples
        samples = base_dist.ppf(u, *params_tuple)

        # Safety clip to handle numerical precision issues
        samples = np.clip(samples, lower_bound, upper_bound)

        return samples

    @staticmethod
    def get_truncated_rvs_function(dist_type: str) -> Callable:
        """
        Return a truncated sampling function for uncorrelated sampling.
        Use this for solo players (not in correlated groups).
        Args:
            dist_type: Distribution name
        Returns:
            Function with signature: f(params, lower_bound, upper_bound, size, random_state) -> samples
        """

        def truncated_rvs(params: Dict, lower_bound: float, upper_bound: float,
                          size: int = 1, random_state=None) -> np.ndarray:
            return DistributionRegistry.sample_truncated(
                dist_type, params, lower_bound, upper_bound, size, random_state
            )

        return truncated_rvs

    @staticmethod
    def apply_truncated_ppf(dist_type: str,
                            u: np.ndarray,
                            params: Dict,
                            lower_bound: float,
                            upper_bound: float) -> np.ndarray:
        """
        Transform uniform [0,1] variables to truncated distribution.
        Used in Gaussian copula for correlated sampling.
        Process:
            1. u comes from norm.cdf(correlated_normal_variables) → uniform [0,1]
            2. Scale u to [CDF(lower), CDF(upper)] range
            3. Apply inverse CDF to get samples in target truncated distribution
        Args:
            dist_type: Distribution name
            u: Uniform random variables in [0, 1] (from copula)
            params: Distribution parameters
            lower_bound: Lower bound
            upper_bound: Upper bound
        Returns:
            Samples from truncated distribution (same shape as u)
        """
        # Get base distribution
        base_dist = DistributionRegistry._get_base_distribution(dist_type)

        # Convert params dict to tuple
        params_tuple = tuple(params.values())

        # Calculate CDF at bounds
        cdf_lower = base_dist.cdf(lower_bound, *params_tuple)
        cdf_upper = base_dist.cdf(upper_bound, *params_tuple)

        # Handle edge case
        if cdf_upper - cdf_lower < 1e-10:
            return np.full_like(u, (lower_bound + upper_bound) / 2)

        # Scale uniform [0,1] to [cdf_lower, cdf_upper]
        u_scaled = cdf_lower + u * (cdf_upper - cdf_lower)

        # Clip to valid CDF range for numerical stability
        u_scaled = np.clip(u_scaled, 1e-10, 1 - 1e-10)

        # Apply inverse CDF
        samples = base_dist.ppf(u_scaled, *params_tuple)

        # Safety clip
        samples = np.clip(samples, lower_bound, upper_bound)

        return samples

    @staticmethod
    def get_truncated_ppf_function(dist_type: str) -> Callable:
        """
        Return a truncated PPF function for Gaussian copula.
        Use this for correlated players (in same game).
        Args:
            dist_type: Distribution name
        Returns:
            Function with signature: f(u, params, lower_bound, upper_bound) -> samples
        """

        def truncated_ppf(u: np.ndarray, params: Dict,
                          lower_bound: float, upper_bound: float) -> np.ndarray:
            return DistributionRegistry.apply_truncated_ppf(
                dist_type, u, params, lower_bound, upper_bound
            )

        return truncated_ppf

    @staticmethod
    def sample_with_bounds(dist_type: str, params: Dict, size: int,
                           lower_bound: float, upper_bound: float,
                           random_state=None) -> np.ndarray:
        """
        Sample from distribution with truncation bounds.
        Uses rejection sampling (generate-and-filter) for all distributions.
        This is simple and works for all distribution types.

        NOTE: This is the OLD method using rejection sampling.
        Use sample_truncated() instead for better performance (inverse CDF method).
        """

        # Generate extra samples to account for rejection
        # Estimate: if bounds cover 80% of distribution, generate 1.3x samples
        oversample_factor = 2.0  # Conservative - generate 2x and keep what we need
        n_generate = int(size * oversample_factor)

        # Get the RVS function
        rvs_func = DistributionRegistry.get_rvs_function(dist_type)

        # Generate samples in batches until we have enough
        valid_samples = []
        max_attempts = 10
        attempt = 0

        while len(valid_samples) < size and attempt < max_attempts:
            # Generate batch
            samples = rvs_func(**params, size=n_generate, random_state=random_state)

            # Filter to bounds
            valid = samples[(samples >= lower_bound) & (samples <= upper_bound)]
            valid_samples.extend(valid)

            attempt += 1

        # Return exactly 'size' samples
        if len(valid_samples) < size:
            raise ValueError(
                f"Could not generate {size} samples within bounds [{lower_bound}, {upper_bound}] "
                f"for {dist_type} with params {params}. Only got {len(valid_samples)} samples. "
                f"Bounds may be too tight for this distribution."
            )

        return np.array(valid_samples[:size])


# ============================================================================
# BOOTSTRAP SAMPLING FUNCTIONS (NON-PARAMETRIC)
# ============================================================================

    @staticmethod
    def sample_bootstrap_with_smoothing(historical_samples: np.ndarray,
                                        n_samples: int = 1,
                                        smoothing_bandwidth: float = None,
                                        lower_bound: float = None,
                                        upper_bound: float = None,
                                        random_state=None) -> np.ndarray:
        """
        Sample from empirical distribution with Gaussian smoothing (bootstrap).
        This is the NON-PARAMETRIC alternative to sampling from fitted distributions.
        Instead of assuming scores follow Gamma/Skew-Normal/etc., we directly resample
        from historical data with optional smoothing.
        Method:
            1. Resample from historical data with replacement
            2. Add small Gaussian noise for smoothing (makes distribution continuous)
            3. Clip to bounds for safety
        Args:
            historical_samples: Array of historical observed values (e.g., 60 QB1 games)
            n_samples: Number of samples to generate
            smoothing_bandwidth: Std dev of smoothing noise (if None, uses smooth_factor from data)
            lower_bound: Clip results to this minimum
            upper_bound: Clip results to this maximum
            random_state: Random state for reproducibility
        Returns:
            Array of bootstrapped samples
        Example:
            # QB1 has 60 historical games: [23, 31, 18, 27, ...]
            scores = sample_bootstrap_with_smoothing(
                historical_samples=qb1_data,
                n_samples=1000,
                smoothing_bandwidth=2.5,
                lower_bound=0,
                upper_bound=40
            )
            # Returns 1000 QB1 scores resampled from historical data
        """
        # Set random state if provided
        if random_state is not None:
            if isinstance(random_state, np.random.Generator):
                rng = random_state
            else:
                rng = np.random.default_rng(random_state)
        else:
            rng = np.random.default_rng()

        # 1. Resample from historical data with replacement
        indices = rng.choice(len(historical_samples), size=n_samples, replace=True)
        base_samples = historical_samples[indices]

        # 2. Add Gaussian smoothing noise
        if smoothing_bandwidth is None:
            # Use Silverman's rule of thumb as fallback
            smoothing_bandwidth = 1.06 * np.std(historical_samples) * (len(historical_samples) ** (-0.2))

        if smoothing_bandwidth > 0:
            noise = rng.normal(0, smoothing_bandwidth, size=n_samples)
            smoothed_samples = base_samples + noise
        else:
            smoothed_samples = base_samples

        # 3. Clip to bounds (safety net)
        if lower_bound is not None or upper_bound is not None:
            smoothed_samples = np.clip(smoothed_samples, lower_bound, upper_bound)

        return smoothed_samples

###using empirical_ppf
    @staticmethod
    def empirical_ppf(u: np.ndarray,
                    historical_samples: np.ndarray,
                    smoothing_bandwidth: float = None,
                    lower_bound: float = None,
                    upper_bound: float = None) -> np.ndarray:
        """
        Empirical inverse CDF (PPF) for use with Gaussian copula. This transforms uniform [0,1] values to the empirical
        distribution by mapping to percentiles of the historical data. This is the NON-PARAMETRIC alternative to parametric
        PPF (gamma.ppf, skewnorm.ppf).Used in correlated sampling:
            1. Generate correlated standard normals (Cholesky)
            2. Transform to uniform [0,1] via norm.cdf()
            3. Transform to empirical distribution via THIS FUNCTION
        Args:
            u: Uniform [0,1] values (from Gaussian copula)
            historical_samples: Historical data points
            smoothing_bandwidth: Optional Gaussian smoothing after percentile lookup
            lower_bound: Clip to this minimum
            upper_bound: Clip to this maximum
        Returns:
            Values from empirical distribution (same shape as u)
        Example:
            # From Gaussian copula, we have correlated uniforms
            u_mahomes = 0.85  # 85th percentile
            u_kelce = 0.78    # 78th percentile (correlated with Mahomes)
            # Map to empirical distributions
            mahomes_score = empirical_ppf(u_mahomes, qb1_historical_data)
            # Returns ~85th percentile of QB1 historical scores
            kelce_score = empirical_ppf(u_kelce, te1_historical_data)
            # Returns ~78th percentile of TE1 historical scores
        """
        # Sort historical data once
        sorted_samples = np.sort(historical_samples)
        n_samples = len(sorted_samples)

        # Map uniform [0,1] to indices in sorted historical data
        # u=0.0 → 0th percentile (minimum)
        # u=0.5 → 50th percentile (median)
        # u=1.0 → 100th percentile (maximum)
        indices = u * (n_samples - 1)

        # Interpolate between historical values
        # This handles non-integer indices smoothly
        samples = np.interp(indices, np.arange(n_samples), sorted_samples)

        # Optional: Add smoothing noise
        if smoothing_bandwidth is not None and smoothing_bandwidth > 0:
            noise = np.random.normal(0, smoothing_bandwidth, size=len(samples))
            samples = samples + noise

        # Clip to bounds
        if lower_bound is not None or upper_bound is not None:
            samples = np.clip(samples, lower_bound, upper_bound)

        return samples

# ============================================================
# VALIDATION CODE (can be run directly)
# ============================================================

if __name__ == "__main__":
    """Quick validation that truncated sampling works correctly."""

    if __name__ == "__main__":
        """Test bootstrap sampling functions."""
        print("=" * 60)
        print("Testing Bootstrap Sampling Functions")
        print("=" * 60)

        # Create fake historical data
        from Parameters import df
        test_historical_data = np.array(df['historical_samples'].iat[0])
        print(f"\nTest historical data (n={len(test_historical_data)}):")
        print(f"  Mean: {np.mean(test_historical_data):.1f}")
        print(f"  Std: {np.std(test_historical_data):.1f}")
        print(f"  Range: [{np.min(test_historical_data)}, {np.max(test_historical_data)}]")

        # Test 1: Bootstrap sampling (uncorrelated)
        print("\n" + "-" * 60)
        print("TEST 1: Bootstrap Sampling (Uncorrelated)")
        print("-" * 60)

        samples = DistributionRegistry.sample_bootstrap_with_smoothing(
            historical_samples=test_historical_data,
            n_samples=10000,
            smoothing_bandwidth=2.0,
            lower_bound=0,
            upper_bound=50,
            random_state=42
        )

        print(f"Generated {len(samples)} samples:")
        print(f"  Mean: {np.mean(samples):.1f} (historical: {np.mean(test_historical_data):.1f})")
        print(f"  Std: {np.std(samples):.1f} (historical: {np.std(test_historical_data):.1f})")
        print(f"  Range: [{np.min(samples):.1f}, {np.max(samples):.1f}]")
        print(f"  Samples outside [0, 50]: {np.sum((samples < 0) | (samples > 50))}")

        if np.all((samples >= 0) & (samples <= 50)):
            print("  ✓ All samples within bounds")
        else:
            print("  ✗ Some samples outside bounds!")

        # Test 2: Empirical PPF (correlated)
        print("\n" + "-" * 60)
        print("TEST 2: Empirical PPF (Correlated)")
        print("-" * 60)

        # Generate uniform values (simulating copula output)
        u_values = np.array([0.1, 0.25, 0.5, 0.75, 0.9, 0.95])

        empirical_scores = DistributionRegistry.empirical_ppf(
            u=u_values,
            historical_samples=test_historical_data,
            smoothing_bandwidth=0,  # No smoothing for this test
            lower_bound=0,
            upper_bound=50
        )

        print("Mapping uniform to empirical percentiles:")
        for i, (u, score) in enumerate(zip(u_values, empirical_scores)):
            expected_percentile = u * 100
            print(f"  u={u:.2f} (P{expected_percentile:.0f}) → score={score:.1f}")

        # Verify percentiles are monotonic
        if np.all(np.diff(empirical_scores) >= 0):
            print("  ✓ Scores are monotonically increasing (correct)")
        else:
            print("  ✗ Scores are not monotonic!")

        print("\n" + "=" * 60)
        print("✓ Bootstrap sampling tests complete")
        print("=" * 60)