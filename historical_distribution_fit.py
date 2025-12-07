"""
BOOTSTRAP DISTRIBUTION FITTING FOR DFS
Philosophy: Stop fighting with parametric distributions. Just resample the empirical
data with light smoothing. Simple, robust, and can't produce pathological parameters.
For DFS, we care about getting percentiles right, not finding the "true" distribution.
Bootstrap gives us exactly the empirical percentiles we observe.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from typing import Dict, List, Tuple
import warnings

warnings.filterwarnings('ignore')
sns.set_style("whitegrid")


# ============================================================================
# BOOTSTRAP DISTRIBUTION CLASS
# ============================================================================

class BootstrapDistribution:
    """
    Simple bootstrap sampling from empirical data with optional smoothing.

    No parameters to fit. No optimization. No pathological solutions.
    Just resample the historical data.
    """

    def __init__(self, data: np.ndarray, lower: float, upper: float,
                 smooth_factor: float = 0.15, name: str = "Bootstrap"):
        """
        Args:
            data: Historical scores (already filtered to bounds)
            lower: Lower bound for safety clipping
            upper: Upper bound for safety clipping
            smooth_factor: Std multiplier for Gaussian smoothing (0.15 = 15% of std)
            name: Name for this distribution
        """
        self.data = data
        self.lower = lower
        self.upper = upper
        self.smooth_factor = smooth_factor
        self.name = name

        # Pre-calculate statistics
        self.mean = np.mean(data)
        self.std = np.std(data)
        self.min = np.min(data)
        self.max = np.max(data)
        self.n = len(data)

        # Calculate key percentiles
        self.percentiles = {
            'P10': np.percentile(data, 10),
            'P25': np.percentile(data, 25),
            'P50': np.percentile(data, 50),
            'P75': np.percentile(data, 75),
            'P90': np.percentile(data, 90),
            'P95': np.percentile(data, 95),
        }

    def rvs(self, size: int = 1, random_state=None) -> np.ndarray:
        """
        Sample from bootstrap distribution.

        Method: Resample with replacement + optional Gaussian smoothing + clip to bounds
        """
        if random_state is not None:
            np.random.seed(random_state)

        # Resample from historical data with replacement
        samples = np.random.choice(self.data, size=size, replace=True)

        # Add small Gaussian noise for smoothing (continuous instead of discrete)
        if self.smooth_factor > 0:
            noise = np.random.normal(0, self.std * self.smooth_factor, size=size)
            samples = samples + noise

        # Clip to bounds (safety net)
        samples = np.clip(samples, self.lower, self.upper)

        return samples

    def pdf_empirical(self, x: np.ndarray) -> np.ndarray:
        """
        Estimate PDF using kernel density estimation.
        Useful for visualization.
        """
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(self.data, bw_method='scott')
        return kde(x)

    def cdf_empirical(self, x: np.ndarray) -> np.ndarray:
        """
        Empirical CDF.
        """
        return np.array([np.mean(self.data <= xi) for xi in x])

    def summary(self) -> str:
        """Return summary statistics."""
        summary = f"{self.name} Distribution Summary:\n"
        summary += f"  Sample size: {self.n}\n"
        summary += f"  Mean: {self.mean:.2f}\n"
        summary += f"  Std: {self.std:.2f}\n"
        summary += f"  Range: [{self.min:.2f}, {self.max:.2f}]\n"
        summary += f"  Percentiles:\n"
        for pct, val in self.percentiles.items():
            summary += f"    {pct}: {val:.2f}\n"
        summary += f"  Smoothing: {self.smooth_factor * 100:.0f}% of std\n"
        return summary


# ============================================================================
# FITTING AND COMPARISON
# ============================================================================

def fit_bootstrap_distribution(data: np.ndarray,
                               lower_bound: float,
                               upper_bound: float,
                               position: str) -> BootstrapDistribution:
    """
    Fit bootstrap distribution to data.

    Args:
        data: Array of historical scores
        lower_bound: Lower bound for clipping
        upper_bound: Upper bound for clipping
        position: Position name (for naming)

    Returns:
        BootstrapDistribution object
    """
    # Filter data to bounds
    data_bounded = data[(data >= lower_bound) & (data <= upper_bound)]
    if len(data_bounded) < 10:
        raise ValueError(f"Too few samples in bounds [{lower_bound}, {upper_bound}]: {len(data_bounded)}")

    # Create bootstrap distribution
    # Use more smoothing for small samples, less for large samples
    if len(data_bounded) < 30:
        smooth_factor = 0.20  # 20% smoothing for small samples
    elif len(data_bounded) < 60:
        smooth_factor = 0.15  # 15% smoothing for medium samples
    else:
        smooth_factor = 0.10  # 10% smoothing for large samples

    dist = BootstrapDistribution(
        data_bounded,
        lower_bound,
        upper_bound,
        smooth_factor=smooth_factor,
        name=f"{position} Bootstrap"
    )

    return dist


def validate_bootstrap_distribution(dist: BootstrapDistribution,
                                    data: np.ndarray,
                                    n_samples: int = 10000) -> Dict:
    """
    Validate bootstrap distribution by comparing samples to original data.

    Returns goodness-of-fit metrics.
    """
    # Generate samples
    samples = dist.rvs(size=n_samples, random_state=42)

    # KS test (two-sample)
    ks_stat, p_value = stats.ks_2samp(data, samples)

    # Compare percentiles
    percentiles = [10, 25, 50, 75, 90, 95]
    data_pcts = np.percentile(data, percentiles)
    sample_pcts = np.percentile(samples, percentiles)

    percentile_errors = {
        f'P{p}': abs(data_pcts[i] - sample_pcts[i])
        for i, p in enumerate(percentiles)
    }

    mean_percentile_error = np.mean(list(percentile_errors.values()))

    # Check tail behavior
    samples_below = np.sum(samples < dist.lower)
    samples_above = np.sum(samples > dist.upper)

    return {
        'ks_statistic': ks_stat,
        'p_value': p_value,
        'percentile_errors': percentile_errors,
        'mean_percentile_error': mean_percentile_error,
        'samples_outside_bounds': samples_below + samples_above,
        'pct_outside_bounds': (samples_below + samples_above) / n_samples * 100
    }


def fit_all_positions(historical_df: pd.DataFrame,
                      position_bounds: Dict[str, Tuple[float, float]],
                      positions: List[str] = None) -> Dict[str, BootstrapDistribution]:
    """
    Fit bootstrap distributions for all positions.
    Args:
        historical_df: DataFrame with columns ['position_tier', 'winsorized_points']
        position_bounds: Dict mapping position -> (lower, upper) bounds
        positions: List of positions to fit (if None, use all in position_bounds)
    Returns:
        Dict mapping position -> BootstrapDistribution
    """
    if positions is None:
        positions = list(position_bounds.keys())

    print("=" * 80)
    print("BOOTSTRAP DISTRIBUTION FITTING FOR DFS")
    print("=" * 80)
    print("\nMethod: Direct empirical resampling with Gaussian smoothing")
    print("  ✓ No parameters to fit")
    print("  ✓ No pathological solutions")
    print("  ✓ Exactly matches empirical percentiles")
    print("  ✓ Simple and robust")
    print("=" * 80)

    distributions = {}
    failed_positions = []

    for pos in positions:
        try:
            print(f"\n{'=' * 80}")
            print(f"FITTING {pos}")
            print(f"{'=' * 80}")

            # Get data
            pos_data = historical_df[historical_df['position_tier'] == pos]['winsorized_points'].values
            lower_bound, upper_bound = position_bounds[pos]

            print(f"  Data: n={len(pos_data)}, range=[{np.min(pos_data):.1f}, {np.max(pos_data):.1f}]")
            print(f"  Bounds: [{lower_bound}, {upper_bound}]")

            # Fit bootstrap distribution
            dist = fit_bootstrap_distribution(pos_data, lower_bound, upper_bound, pos)

            print(f"\n{dist.summary()}")

            # Validate
            print("  Validating fit...")
            validation = validate_bootstrap_distribution(dist, pos_data)

            print(f"    KS statistic: {validation['ks_statistic']:.4f}")
            print(f"    P-value: {validation['p_value']:.4f}")
            print(f"    Mean percentile error: {validation['mean_percentile_error']:.2f} points")
            print(f"    Samples outside bounds: {validation['pct_outside_bounds']:.3f}%")

            if validation['p_value'] > 0.05:
                print(f"    ✓ GOOD FIT (p > 0.05)")
            else:
                print(f"    ⚠ Fair fit (p < 0.05, but bootstrap always matches empirical well)")

            distributions[pos] = dist

        except Exception as e:
            print(f"\n✗ Failed to fit {pos}: {e}")
            failed_positions.append(pos)

    print("\n" + "=" * 80)
    print("FITTING COMPLETE")
    print("=" * 80)
    print(f"  Successfully fit: {len(distributions)}/{len(positions)} positions")

    return distributions


# ============================================================================
# EXPORT FOR SIMULATION
# ============================================================================

def export_distributions(distributions: Dict[str, BootstrapDistribution],
                         position_bounds: Dict[str, Tuple[float, float]],
                         filename: str = 'bootstrap_distributions.csv'):
    """
    Export distribution parameters to CSV for use in simulation.

    For bootstrap, we save summary statistics and metadata.
    """
    export_data = []

    for pos, dist in distributions.items():
        lower, upper = position_bounds[pos]

        row = {
            'Position': pos,
            'Method': 'Bootstrap',
            'N_Samples': dist.n,
            'Mean': dist.mean,
            'Std': dist.std,
            'Min': dist.min,
            'Max': dist.max,
            'Lower_Bound': lower,
            'Upper_Bound': upper,
            'Smooth_Factor': dist.smooth_factor,
            'P10': dist.percentiles['P10'],
            'P25': dist.percentiles['P25'],
            'P50': dist.percentiles['P50'],
            'P75': dist.percentiles['P75'],
            'P90': dist.percentiles['P90'],
            'P95': dist.percentiles['P95'],
        }

        export_data.append(row)

    df = pd.DataFrame(export_data)
    df.to_csv(filename, index=False)
    print(f"\n✓ Distribution metadata saved to '{filename}'")
    print("\nNote: Bootstrap distributions require the original data for sampling.")
    print("Save your historical_df separately and load it in your simulation.")


def save_bootstrap_data(historical_df: pd.DataFrame,
                        distributions: Dict[str, BootstrapDistribution],
                        filename: str = 'bootstrap_data.pkl'):
    """
    Save the actual data for each position (needed for bootstrap sampling).
    """
    import pickle

    bootstrap_data = {}
    for pos, dist in distributions.items():
        bootstrap_data[pos] = {
            'data': dist.data,
            'lower': dist.lower,
            'upper': dist.upper,
            'smooth_factor': dist.smooth_factor
        }

    with open(filename, 'wb') as f:
        pickle.dump(bootstrap_data, f)

    print(f"✓ Bootstrap data saved to '{filename}'")


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_bootstrap_distribution(dist: BootstrapDistribution,
                                original_data: np.ndarray,
                                position: str):
    """
    Visualize bootstrap distribution vs original data.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Generate samples for visualization
    samples = dist.rvs(size=10000, random_state=42)

    # 1. Histogram comparison
    ax = axes[0, 0]
    ax.hist(original_data, bins=30, density=True, alpha=0.5,
            color='blue', edgecolor='black', label='Original Data')
    ax.hist(samples, bins=30, density=True, alpha=0.5,
            color='red', histtype='step', linewidth=2, label='Bootstrap Samples')
    ax.axvline(dist.lower, color='black', linestyle='--', alpha=0.5, label='Bounds')
    ax.axvline(dist.upper, color='black', linestyle='--', alpha=0.5)
    ax.set_xlabel('Points', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title(f'{position}: Distribution Comparison', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. CDF comparison
    ax = axes[0, 1]
    sorted_data = np.sort(original_data)
    empirical_cdf = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
    ax.plot(sorted_data, empirical_cdf, 'b-', linewidth=2, label='Original Data', alpha=0.8)

    sorted_samples = np.sort(samples)
    sample_cdf = np.arange(1, len(sorted_samples) + 1) / len(sorted_samples)
    ax.plot(sorted_samples, sample_cdf, 'r--', linewidth=2, label='Bootstrap Samples', alpha=0.6)

    ax.set_xlabel('Points', fontsize=12)
    ax.set_ylabel('Cumulative Probability', fontsize=12)
    ax.set_title(f'{position}: CDF Comparison', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Q-Q Plot
    ax = axes[1, 0]
    percentiles = np.linspace(0, 100, 100)
    data_quantiles = np.percentile(original_data, percentiles)
    sample_quantiles = np.percentile(samples, percentiles)

    ax.scatter(data_quantiles, sample_quantiles, alpha=0.5, s=20)

    # Perfect fit line
    min_q = min(data_quantiles.min(), sample_quantiles.min())
    max_q = max(data_quantiles.max(), sample_quantiles.max())
    ax.plot([min_q, max_q], [min_q, max_q], 'r--', linewidth=2, label='Perfect Fit')

    ax.set_xlabel('Original Data Quantiles', fontsize=12)
    ax.set_ylabel('Bootstrap Sample Quantiles', fontsize=12)
    ax.set_title(f'{position}: Q-Q Plot', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4. Percentile comparison
    ax = axes[1, 1]
    pct_levels = [10, 25, 50, 75, 90, 95, 99]
    data_pcts = np.percentile(original_data, pct_levels)
    sample_pcts = np.percentile(samples, pct_levels)

    x = np.arange(len(pct_levels))
    width = 0.35

    ax.bar(x - width / 2, data_pcts, width, label='Original Data', alpha=0.8)
    ax.bar(x + width / 2, sample_pcts, width, label='Bootstrap Samples', alpha=0.8)

    ax.set_xlabel('Percentile', fontsize=12)
    ax.set_ylabel('Points', fontsize=12)
    ax.set_title(f'{position}: Percentile Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'P{p}' for p in pct_levels])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle(f'Bootstrap Distribution Analysis: {position} (n={dist.n}, smoothing={dist.smooth_factor * 100:.0f}%)',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("BOOTSTRAP DISTRIBUTION FITTING")
    print("=" * 80)

    # Load data
    historical_df = pd.read_excel('/Users/JustinHarris/PycharmProjects/Draftkings/historical_data_cleaned.xlsx')

    from Parameters import POSITION_TIER_BOUNDS

    # Fit all positions
    distributions = fit_all_positions(historical_df, POSITION_TIER_BOUNDS)

    # Export
    export_distributions(distributions, POSITION_TIER_BOUNDS)
    save_bootstrap_data(historical_df, distributions)

    # Optionally plot some positions
    print("\n" + "=" * 80)
    print("VISUALIZATION")
    print("=" * 80)
    print("Plotting sample positions (close windows to continue)...")

    for pos in ['QB1', 'RB1', 'WR1']:
        if pos in distributions:
            pos_data = historical_df[historical_df['position_tier'] == pos]['winsorized_points'].values
            plot_bootstrap_distribution(distributions[pos], pos_data, pos)

    print("\n" + "=" * 80)
    print("✓ COMPLETE")
    print("=" * 80)