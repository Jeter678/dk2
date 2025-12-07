import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import logging
from collections import Counter

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class OwnershipSubsetSelector:
    """
    Selects a subset of lineups that match target ownership distributions.
    Optimized with incremental updates and vectorized operations.
    """

    def __init__(self,
                 target_individual_ownership: Dict[str, float],
                 target_2stack_ownership: pd.DataFrame,
                 tolerance: float = 0.20,
                 removal_batch_pct: float = 0.02):
        """
        Args:
            target_individual_ownership: Dict[player_name -> ownership_pct (0-100)]
            target_2stack_ownership: DataFrame with columns [player_1, player_2, joint_ownership]
            tolerance: Relative tolerance (0.20 = ±20%)
            removal_batch_pct: Percentage of lineups to remove per iteration (e.g., 0.02 = 2%)
        """
        self.target_individual = target_individual_ownership
        if isinstance(self.target_individual, pd.DataFrame):
            self.target_individual = self.target_individual.set_index('player name')['ownership'].to_dict()

        self.target_2stack = target_2stack_ownership.copy()
        self.tolerance = tolerance
        self.removal_batch_pct = removal_batch_pct

        # Precompute sorted stack tuples for fast lookup
        self.target_2stack['stack_key'] = self.target_2stack.apply(
            lambda row: tuple(sorted([row['player_1'], row['player_2']])), axis=1
        )
        self.stack_target_map = dict(zip(
            self.target_2stack['stack_key'],
            self.target_2stack['joint_ownership']
        ))

    def select_subset(self, lineups: List[List[str]],
                      target_size: int = 118000,
                      max_iterations: int = 10000) -> Tuple[List[List[str]], Dict]:
        """
        Select a subset of lineups matching ownership targets using incremental updates.
        """
        logger.info(f"Starting subset selection: {len(lineups):,} → {target_size:,}")

        # Convert lineups to tuples for immutability
        lineups_tuple = [tuple(lu) for lu in lineups]

        # Initialize with all lineup indices
        active_indices = set(range(len(lineups_tuple)))

        # Build initial ownership counts (do this ONCE)
        logger.info("Building initial ownership counts...")
        player_counts = Counter()
        stack_counts = Counter()

        for lineup in lineups_tuple:
            # Count individual players
            for player in lineup:
                player_counts[player] += 1

            # Count stacks
            lineup_set = set(lineup)
            for stack_key in self.stack_target_map.keys():
                if stack_key[0] in lineup_set and stack_key[1] in lineup_set:
                    stack_counts[stack_key] += 1

        # Store initial ownership for comparison
        initial_ownership = self._convert_counts_to_ownership(
            player_counts, stack_counts, len(lineups_tuple)
        )

        iteration = 0
        while len(active_indices) > target_size and iteration < max_iterations:
            iteration += 1

            current_size = len(active_indices)

            # Calculate current ownership from counts (fast!)
            current_ownership = self._convert_counts_to_ownership(
                player_counts, stack_counts, current_size
            )

            if iteration % 2 == 0 or iteration == 1:
                logger.info(f"Iteration {iteration}: {current_size:,} lineups remaining")

            # Score lineups based on current ownership
            lineup_scores = self._score_lineups_incremental(
                lineups_tuple, active_indices, current_ownership, current_size
            )

            # Determine how many to remove
            n_to_remove = min(
                max(100, int(current_size * self.removal_batch_pct)),
                current_size - target_size
            )

            # Get indices of worst lineups (highest scores)
            # Convert active_indices to list for indexing
            active_list = list(active_indices)
            worst_positions = np.argsort(lineup_scores)[-n_to_remove:]
            worst_indices = [active_list[pos] for pos in worst_positions]

            # INCREMENTAL UPDATE: Remove lineups and update counts
            for idx in worst_indices:
                lineup = lineups_tuple[idx]
                active_indices.remove(idx)

                # Decrement player counts
                for player in lineup:
                    player_counts[player] -= 1

                # Decrement stack counts
                lineup_set = set(lineup)
                for stack_key in self.stack_target_map.keys():
                    if stack_key[0] in lineup_set and stack_key[1] in lineup_set:
                        stack_counts[stack_key] -= 1

        # Convert active indices back to lineups
        final_lineups = [lineups_tuple[i] for i in sorted(active_indices)]
        final_ownership = self._convert_counts_to_ownership(
            player_counts, stack_counts, len(final_lineups)
        )

        logger.info(f"\n{'=' * 60}")
        logger.info(f"SUBSET SELECTION COMPLETE")
        logger.info(f"{'=' * 60}")
        logger.info(f"Final subset size: {len(final_lineups):,}")
        logger.info(f"Iterations used: {iteration}/{max_iterations}")

        comparison = self._create_comparison_report(initial_ownership, final_ownership)
        self._log_ownership_comparison(comparison)

        return final_lineups, comparison

    def _convert_counts_to_ownership(self, player_counts: Counter,
                                     stack_counts: Counter,
                                     total_lineups: int) -> Dict:
        """Convert raw counts to ownership percentages."""
        ownership = {
            'individual': {
                player: count / total_lineups
                for player, count in player_counts.items()
            },
            '2stack': {
                stack: count / total_lineups
                for stack, count in stack_counts.items()
            }
        }
        return ownership

    def _score_lineups_incremental(self,
                                   lineups: List[Tuple[str, ...]],
                                   active_indices: set,
                                   current_ownership: Dict,
                                   current_size: int) -> np.ndarray:
        """
        Score lineups based on how much removing them would improve ownership accuracy.
        Vectorized for speed.
        """
        # Convert active indices to list for array indexing
        active_list = list(active_indices)
        n_active = len(active_list)

        # Initialize scores
        lineup_scores = np.zeros(n_active, dtype=np.float64)

        # Pre-calculate the factor for hypothetical ownership
        inv_factor = 1.0 / (current_size - 1) if current_size > 1 else 0.0

        # Vectorized scoring for individual players
        for i, idx in enumerate(active_list):
            lineup = lineups[idx]
            improvement = 0.0

            # Calculate improvement for each player in lineup
            for player in lineup:
                target = self.target_individual.get(player, 0)
                if target > 0:
                    current_own = current_ownership['individual'].get(player, 0)
                    current_error = abs(current_own - target)

                    # If we remove this lineup, ownership becomes:
                    hypothetical_own = (current_own * current_size - 1) * inv_factor
                    hypothetical_error = abs(hypothetical_own - target)

                    # Improvement is reduction in error
                    improvement += max(0, current_error - hypothetical_error)

            # Calculate improvement for stacks
            lineup_set = set(lineup)
            for stack_key, target in self.stack_target_map.items():
                if target > 0 and stack_key[0] in lineup_set and stack_key[1] in lineup_set:
                    current_own = current_ownership['2stack'].get(stack_key, 0)
                    current_error = abs(current_own - target)

                    hypothetical_own = (current_own * current_size - 1) * inv_factor
                    hypothetical_error = abs(hypothetical_own - target)

                    improvement += max(0, current_error - hypothetical_error)

            lineup_scores[i] = improvement

        return lineup_scores

    def _create_comparison_report(self, initial_ownership: Dict, final_ownership: Dict) -> Dict:
        """Create a comparison report of initial vs final ownership."""
        report = {
            'individuals': [],
            'stacks': []
        }

        # Individual comparison
        for player, target in self.target_individual.items():
            initial = initial_ownership['individual'].get(player, 0) * 100
            final = final_ownership['individual'].get(player, 0) * 100
            report['individuals'].append({
                'player': player,
                'target': target * 100,
                'initial': initial,
                'final': final,
                'change': final - initial
            })

        # Stack comparison
        for stack_key, target in self.stack_target_map.items():
            initial = initial_ownership['2stack'].get(stack_key, 0) * 100
            final = final_ownership['2stack'].get(stack_key, 0) * 100
            report['stacks'].append({
                'stack': stack_key,
                'target': target * 100,
                'initial': initial,
                'final': final,
                'change': final - initial
            })

        return report

    def _log_ownership_comparison(self, comparison: Dict) -> None:
        """Log side-by-side comparison of initial vs final ownership."""
        logger.info(f"\n{'=' * 100}")
        logger.info(f"OWNERSHIP COMPARISON: Initial → Final (vs Target)")
        logger.info(f"{'=' * 100}\n")

        # Individual player comparison
        logger.info(f"{'PLAYER':<20s} {'TARGET':<12s} {'INITIAL':<12s} {'FINAL':<12s} {'CHANGE':<12s}")
        logger.info(f"{'-' * 100}")

        for row in sorted(comparison['individuals'], key=lambda x: x['player']):
            logger.info(f"{row['player']:<20s} {row['target']:>10.2f}% {row['initial']:>10.2f}% "
                        f"{row['final']:>10.2f}% {row['change']:>+10.2f}%")

        # Stack comparison
        logger.info(f"\n{'STACK (Player1, Player2)':<30s} {'TARGET':<12s} {'INITIAL':<12s} {'FINAL':<12s} {'CHANGE':<12s}")
        logger.info(f"{'-' * 100}")

        for row in sorted(comparison['stacks'], key=lambda x: x['stack']):
            stack_str = f"({row['stack'][0]}, {row['stack'][1]})"
            logger.info(f"{stack_str:<30s} {row['target']:>10.2f}% {row['initial']:>10.2f}% "
                        f"{row['final']:>10.2f}% {row['change']:>+10.2f}%")

        logger.info(f"{'=' * 100}")