import pandas as pd
import numpy as np
import time
import sys
from typing import Dict, List, Tuple, Optional
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
pd.set_option('display.max_columns', None)

# Import your modules
try:
    import claude_lineup_generator
except ImportError:
    print("Error: The 'claude_lineup_generator' module was not found.")
    print("Please compile the Cython .pyx file first.")
    sys.exit(1)

# Import your optimized Monte Carlo simulator
from monte_carlo_simulator import run_monte_carlo_parallelization

from Parameters import (
    min_salary,
    max_salary,
    min_points,
    max_points,
    required_counts,
    df,
    correlation_df,
    payout_structure,
    field_size,
    buy_in,
    indiv_ownership_df,
    target_2stack)

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def _score_lineups_batch(lineup_batch_indices: List[int],
                         test_lineup_names: List[List[str]],
                         all_player_scores: Dict[str, np.ndarray],
                         num_simulations: int) -> Dict[int, np.ndarray]:
    """
    Score a batch of lineups across ALL simulations using vectorized operations.

    Args:
        lineup_batch_indices: Indices of lineups to score in this batch
        test_lineup_names: All test lineup names (for lookup)
        all_player_scores: Dict[player_name -> array of scores across all simulations]
        num_simulations: Number of simulations

    Returns:
        Dict[lineup_idx -> array of simulation scores]
    """
    batch_results = {}

    for lineup_idx in lineup_batch_indices:
        lineup = test_lineup_names[lineup_idx]

        # Vectorized scoring: sum player score arrays
        # Each player has shape (num_simulations,), result is shape (num_simulations,)
        lineup_scores = np.zeros(num_simulations, dtype=np.float64)
        for player_name in lineup:
            lineup_scores += all_player_scores[player_name]

        batch_results[lineup_idx] = lineup_scores

    return batch_results


def _rank_and_calculate_payouts_for_simulation(sim_idx: int,
                                               test_scores_this_sim: np.ndarray,
                                               field_scores_this_sim: np.ndarray,
                                               payout_array: np.ndarray,
                                               bucket_size: int,
                                               field_size: int,
                                               last_itm_rank: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rank test lineups against field for ONE simulation and calculate payouts.

    OPTIMIZED: Only ranks lineups that could potentially be in-the-money.
    Uses partial sort on field and threshold filtering on test lineups.
    """

    # Time each operation for first simulation
    if sim_idx == 0:
        t0 = time.time()

    # OPTIMIZATION 1: Partial sort of field (only need top ITM ranks)
    # Instead of sorting all 118K field scores, only partition/sort the top 28,495
    if last_itm_rank < len(field_scores_this_sim):
        # Use argpartition to find top ITM ranks (O(n) instead of O(n log n))
        partition_idx = np.argpartition(-field_scores_this_sim, last_itm_rank)[:last_itm_rank]
        top_field_scores = field_scores_this_sim[partition_idx]
        # Now sort only the top ITM scores (O(k log k) where k = 28,495)
        top_field_scores_sorted = -np.sort(-top_field_scores)
    else:
        # Edge case: if field is smaller than ITM ranks, sort all
        top_field_scores_sorted = -np.sort(-field_scores_this_sim)

    if sim_idx == 0:
        t1 = time.time()
        logger.info(f"  [Sim {sim_idx}] Field partitioning took: {(t1 - t0) * 1000:.1f}ms")

    # OPTIMIZATION 2: Find ITM threshold score
    # Any test lineup scoring below this has 0 payout
    itm_threshold_score = top_field_scores_sorted[-1]  # Last (worst) ITM score

    # OPTIMIZATION 3: Filter test lineups - only rank those above threshold
    itm_mask = test_scores_this_sim >= itm_threshold_score
    itm_count = np.sum(itm_mask)

    if sim_idx == 0:
        t2 = time.time()
        logger.info(f"  [Sim {sim_idx}] Filtering took: {(t2 - t1) * 1000:.1f}ms")

    # Initialize results (all zeros by default = out of money)
    payouts = np.zeros(len(test_scores_this_sim), dtype=np.float64)
    percentiles = np.zeros(len(test_scores_this_sim), dtype=np.float64)

    # Only rank ITM lineups (massive speedup!)
    if itm_count > 0:
        itm_scores = test_scores_this_sim[itm_mask]

        # Rank only ITM lineups against top field scores
        ranks_itm = np.searchsorted(-top_field_scores_sorted, -itm_scores, side='left') + 1

        if sim_idx == 0:
            t3 = time.time()
            logger.info(f"  [Sim {sim_idx}] Ranking {itm_count:,} ITM lineups took: {(t3 - t2) * 1000:.1f}ms")

        # Calculate payouts for ITM lineups
        bucket_ids = (ranks_itm - 1) // bucket_size
        payouts_itm = np.zeros(itm_count, dtype=np.float64)
        valid_indices = bucket_ids < len(payout_array)
        payouts_itm[valid_indices] = payout_array[bucket_ids[valid_indices]]

        # Calculate percentiles for ITM lineups
        percentiles_itm = 100.0 * (1.0 - ranks_itm / field_size)
        percentiles_itm = np.clip(percentiles_itm, 0.0, 100.0)

        # Assign results back to full arrays
        payouts[itm_mask] = payouts_itm
        percentiles[itm_mask] = percentiles_itm

        if sim_idx == 0:
            t4 = time.time()
            logger.info(f"  [Sim {sim_idx}] Payout calculation took: {(t4 - t3) * 1000:.1f}ms")
            logger.info(f"  [Sim {sim_idx}] TOTAL for one simulation: {(t4 - t0) * 1000:.1f}ms")

    # Log diagnostics for first simulation only
    if sim_idx == 0:
        otm_count = len(test_scores_this_sim) - itm_count
        itm_pct = (itm_count / len(test_scores_this_sim)) * 100
        logger.info(f"  [Sim {sim_idx}] ITM threshold score: {itm_threshold_score:.2f}")
        logger.info(f"  [Sim {sim_idx}] Test lineups ITM: {itm_count:,} ({itm_pct:.1f}%)")
        logger.info(f"  [Sim {sim_idx}] Test lineups OTM: {otm_count:,} ({100 - itm_pct:.1f}%) - skipped ranking")

    return payouts, percentiles


class LineupOptimizationPipeline:
    """Complete pipeline for DFS lineup optimization."""

    def __init__(self, players_df: pd.DataFrame, correlation_df: pd.DataFrame,
                 conditional_ownership_data: Optional[Dict] = None):
        """
        Initialize the pipeline.

        Args:
            players_df: Player data DataFrame
            correlation_df: Correlation matrix
            conditional_ownership_data: Dict with keys 'n2', 'n3', 'n4' for conditional ownership DataFrames
        """
        self.players_df = players_df
        self.correlation_df = correlation_df
        self.conditional_ownership_data = conditional_ownership_data or {}

        # Prepare player data structures
        self.players_dict = players_df.set_index('player name').to_dict('index')
        self.correlation_np_array = correlation_df.to_numpy()

        # Position mapping for correlation matrix
        self.position_map = {pos: i for i, pos in enumerate([
            'QB_Self', 'WR_Self', 'RB_Self', 'TE_Self', 'DST_Self',
            'QB_Opp', 'WR_Opp', 'RB_Opp', 'TE_Opp', 'DST_Opp'
        ])}

        # Payout structure (from your hill climbing script)
        self.payout_thresholds = [200, 210, 220, 230, 240]
        self.payout_amounts = [25000, 100000, 250000, 500000, 1000000]

    def step1_generate_lineups(self, target_lineups: int,
                               batch_size: int = 10000,
                               export_lineups: bool = False) -> List[List[Dict]]:
        """
        Step 1: Generate random valid lineups using Cython.
        """
        logger.info(f"Step 1: Generating {target_lineups:,} random lineups...")

        # Prepare data for Cython
        player_data_dicts, precalculated_data = self._prepare_cython_data()

        print(f"Data preparation complete:")
        for pos, players in player_data_dicts.items():
            print(f"  {pos}: {len(players)} players")

        # Generate lineups with duplicate filtering
        lineups = []
        lineup_signatures = set()  # Track unique lineups
        attempts = 0  # Total lineup generation attempts
        start_time = time.time()

        while len(lineups) < target_lineups and attempts < target_lineups * 3:  # Limit total attempts
            if attempts > 0 and attempts % batch_size == 0:
                elapsed = time.time() - start_time
                rate = len(lineups) / elapsed if elapsed > 0 else 0
                logger.info(f"Generated {len(lineups):,} unique lineups from {attempts:,} attempts (Rate: {rate:.0f}/sec, Uniqueness: {len(lineups) / attempts * 100:.1f}%)")

            # Force unique seed for each lineup generation
            unique_seed = int(time.time() * 1000000) % 2147483647 + attempts

            lineup = claude_lineup_generator.generate_random_lineup(
                player_data_dicts,
                required_counts,
                min_salary, max_salary,
                min_points, max_points,
                *precalculated_data,
                max_attempts=1000,
                seed=unique_seed
            )

            attempts += 1

            if lineup:
                # Create unique signature for this lineup
                lineup_names = tuple(sorted([player['player name'] for player in lineup]))

                if lineup_names not in lineup_signatures:
                    lineup_signatures.add(lineup_names)
                    lineups.append(lineup)

        elapsed = time.time() - start_time
        uniqueness_rate = len(lineups) / attempts * 100 if attempts > 0 else 0
        logger.info(f"Step 1 Complete: Generated {len(lineups):,} unique lineups from {attempts:,} attempts in {elapsed:.1f}s")
        logger.info(f"Uniqueness rate: {uniqueness_rate:.1f}% (Duplicates filtered: {attempts - len(lineups):,})")

        # Export lineups if requested
        if export_lineups:
            self._export_generated_lineups(lineups)

        return lineups

    def step2_select_field_subset(self,
                                  lineups: List[List[Dict]],
                                  target_field_size: int,
                                  target_individual_ownership: Dict[str, float],
                                  target_2stack: pd.DataFrame,
                                  tolerance: float = 0.20) -> List[List[Dict]]:
        """
        Step 2: Select a subset of lineups that match target ownership distribution.
        Args:
            lineups: List of candidate lineups (list of dicts with player data)
            target_field_size: Number of lineups to select (e.g., 118000)
            target_individual_ownership: Dict[player_name -> ownership_pct (0-100)]
            target_2stack: DataFrame with columns [player1, player2, joint_ownership]
            target_3stack: DataFrame with columns [player1, player2, player3, joint_ownership]
            target_4stack: DataFrame with columns [player1, player2, player3, player4, joint_ownership]
            tolerance: Relative tolerance (0.20 = ±20%)
        Returns:
            List of selected lineups (subset matching ownership targets)
        """

        logger.info(f"Step 2: Selecting ownership-matched field subset...")
        logger.info(f"  Candidate lineups: {len(lineups):,}")
        logger.info(f"  Target field size: {target_field_size:,}")
        logger.info(f"  Ownership tolerance: ±{tolerance * 100:.0f}%")

        # Convert lineups from list of dicts to list of player name lists
        lineup_names = [
            [player['player name'] for player in lineup]
            for lineup in lineups
        ]

        # Initialize selector
        from ownership_subset_selector import OwnershipSubsetSelector

        selector = OwnershipSubsetSelector(
            target_individual_ownership=target_individual_ownership,
            target_2stack_ownership=target_2stack,
            tolerance=tolerance
        )

        # Run selection algorithm
        start_time = time.time()
        selected_lineup_names, violations_report = selector.select_subset(
            lineups=lineup_names,
            target_size=target_field_size,
            max_iterations=1000
        )
        elapsed = time.time() - start_time

        # Build mapping of lineup names → original lineup dicts
        # Use tuple of sorted player names as key to handle any ordering
        lineup_name_to_dict = {}
        for lineup_dict in lineups:
            lineup_names_tuple = tuple(sorted([player['player name'] for player in lineup_dict]))
            lineup_name_to_dict[lineup_names_tuple] = lineup_dict

        # Convert selected lineup names back to dict format
        selected_lineups = []
        for names in selected_lineup_names:
            names_tuple = tuple(sorted(names))
            if names_tuple in lineup_name_to_dict:
                selected_lineups.append(lineup_name_to_dict[names_tuple])

        logger.info(f"Step 2 Complete: Selected {len(selected_lineups):,} lineups in {elapsed:.1f}s")

        return selected_lineups

    def step3_simulate_lineups(self, lineups: List[List[Dict]],
                               num_simulations: int = 100,
                               base_seed: Optional[int] = None,
                               export_results: bool = False) -> Dict[int, np.ndarray]:
        """
        Step 3: Run Monte Carlo simulation using optimized monte_carlo_simulator.
        """
        logger.info(f"Step 3: Simulating {len(lineups):,} lineups with {num_simulations} simulations each...")

        start_time = time.time()

        # Convert lineups to player names format
        lineup_names = []
        for lineup in lineups:
            player_names = [player['player name'] for player in lineup]
            lineup_names.append(player_names)
        #print(lineup_names) ###
        # Run optimized Monte Carlo simulation
        logger.info("Running optimized Monte Carlo simulation with parallelization...")

        lineup_scores = self._run_monte_carlo_with_indices(lineup_names, num_simulations, base_seed=base_seed)

        logger.info(f"Monte Carlo returned {len(lineup_scores):,} lineups with {num_simulations} scores each")

        # Export simulation results if requested
        if export_results:
            self._export_simulation_results_from_dict(lineup_scores, lineup_names, num_simulations)

        elapsed = time.time() - start_time
        rate = len(lineups) / elapsed if elapsed > 0 else 0
        logger.info(f"Step 3 Complete: Simulated all lineups in {elapsed:.1f}s (Rate: {rate:,.0f} lineups/sec)")
        return lineup_scores

    import numpy as np
    import pandas as pd
    import logging
    from typing import List, Dict, Tuple

    logger = logging.getLogger(__name__)

    def step6_calculate_field_relative_ev(self,
                                          test_lineups: List[List[Dict]],
                                          field_lineups: List[List[Dict]],
                                          num_simulations: int,
                                          payout_structure: List[Tuple[int, int, float]],
                                          field_size: int,
                                          base_seed: Optional[int] = None) -> pd.DataFrame:
        """
        Step 6: Calculate field-relative EV using CRN approach (MUCH FASTER).
        NEW APPROACH:
        - Process one simulation at a time
        - Generate player scores once, score both field and test lineups
        - Rank and calculate payouts for this simulation
        - Accumulate results across simulations
        This avoids storing huge arrays in memory and eliminates cross-process
        communication overhead.
        Args:
            test_lineups: Lineups to evaluate (list of lists of player dicts)
            field_lineups: Field lineups (ownership-matched)
            num_simulations: Number of simulations
            payout_structure: Contest payout structure
            field_size: Total field size
            base_seed: Seed for reproducibility
        Returns:
            DataFrame with EV metrics per test lineup
        """
        logger.info(f"Step 6: Calculating field-relative EV (CRN approach)...")
        logger.info(f"  Test lineups: {len(test_lineups):,}")
        logger.info(f"  Field lineups: {len(field_lineups):,}")
        logger.info(f"  Simulations: {num_simulations:,}")

        # Prepare player data
        players_df = self.players_df.copy()
        players_df['position'] = pd.Categorical(
            players_df['position'],
            categories=['QB', 'WR', 'RB', 'TE', 'DST'],
            ordered=True
        )
        players_df_dict = players_df.sort_values(by=['position']).set_index('player name').to_dict('index')
        # Pre-compute game correlations
        from monte_carlo_simulator import precompute_game_level_correlations
        game_correlation_cache = precompute_game_level_correlations(players_df, self.correlation_df)

        # Convert lineups to player names (just the names, not the full dicts)
        test_lineup_names = [
            [player['player name'] for player in lineup]
            for lineup in test_lineups
        ]

        field_lineup_names = [
            [player['player name'] for player in lineup]
            for lineup in field_lineups
        ]

        num_test = len(test_lineup_names)
        num_field = len(field_lineup_names)

        # Create payout lookup
        from monte_carlo_simulator import create_bucketed_payout_lookup
        bucket_lookup, bucket_size = create_bucketed_payout_lookup(
            payout_structure, field_size, num_simulations
        )

        # Convert bucket lookup to array for fast access
        payout_array = np.zeros(max(bucket_lookup.keys()) + 1, dtype=np.float64)
        for bucket_id, payout in bucket_lookup.items():
            payout_array[bucket_id] = payout

        logger.info(f"Processing with vectorized approach...")
        start_time = time.time()

        # ==================================================================
        # PHASE 1: Generate all player scores for all simulations (CRN)
        # ==================================================================
        logger.info(f"Phase 1: Generating player scores for all simulations...")
        phase1_start = time.time()

        from monte_carlo_simulator import generate_all_player_scores_for_simulation

        # Generate player scores for each simulation
        all_player_scores_by_sim = {}  # sim_idx -> {player_name -> score}

        for sim_idx in range(num_simulations):
            if base_seed is not None:
                simulation_seed = base_seed + sim_idx
            else:
                simulation_seed = np.random.randint(0, 2 ** 31 - 1)

            player_scores = generate_all_player_scores_for_simulation(
                players_df_dict,
                game_correlation_cache,
                simulation_seed
            )
            all_player_scores_by_sim[sim_idx] = player_scores

            # Progress update
            if (sim_idx + 1) % max(1, num_simulations // 10) == 0:
                elapsed = time.time() - phase1_start
                rate = (sim_idx + 1) / elapsed
                eta = (num_simulations - sim_idx - 1) / rate if rate > 0 else 0
                logger.info(f"  Generated scores for {sim_idx + 1}/{num_simulations} simulations "
                            f"({rate:.1f} sims/sec, ETA: {eta:.0f}s)")

        phase1_elapsed = time.time() - phase1_start
        logger.info(f"✓ Phase 1 complete in {phase1_elapsed:.1f}s")

        # ==================================================================
        # PHASE 2: Reorganize player scores by player (for vectorization)
        # ==================================================================
        logger.info(f"Phase 2: Reorganizing player scores for vectorization...")
        phase2_start = time.time()

        # Get all unique player names from both test and field
        all_player_names = set()
        for lineup in test_lineup_names:
            all_player_names.update(lineup)
        for lineup in field_lineup_names:
            all_player_names.update(lineup)

        # Reorganize: player_name -> array of scores across simulations
        all_player_scores = {}
        for player_name in all_player_names:
            scores_array = np.array([
                all_player_scores_by_sim[sim_idx][player_name]
                for sim_idx in range(num_simulations)
            ], dtype=np.float64)
            all_player_scores[player_name] = scores_array

        phase2_elapsed = time.time() - phase2_start
        logger.info(f"✓ Phase 2 complete in {phase2_elapsed:.1f}s")

        # ==================================================================
        # PHASE 3: Score all test lineups across all simulations (VECTORIZED)
        # ==================================================================
        logger.info(f"Phase 3: Scoring {num_test:,} test lineups (vectorized)...")
        phase3_start = time.time()

        # Parallelize across lineups (not simulations!)
        from concurrent.futures import ProcessPoolExecutor, as_completed
        import os

        max_workers = os.cpu_count() or 1
        logger.info(f"  Using {max_workers} parallel workers")

        # Batch lineups across workers
        lineups_per_worker = max(1, num_test // max_workers)
        lineup_batches = []

        for worker_idx in range(max_workers):
            start_idx = worker_idx * lineups_per_worker
            end_idx = min(start_idx + lineups_per_worker, num_test)

            if start_idx < num_test:
                batch_indices = list(range(start_idx, end_idx))
                lineup_batches.append(batch_indices)

        logger.info(f"  Created {len(lineup_batches)} batches ({lineups_per_worker:,} lineups per batch)")

        # Score test lineups in parallel (TRANSPOSED: sims × lineups)
        test_scores_all_sims = np.zeros((num_simulations, num_test), dtype=np.float64)

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for batch_indices in lineup_batches:
                future = executor.submit(
                    _score_lineups_batch,
                    batch_indices,
                    test_lineup_names,
                    all_player_scores,
                    num_simulations
                )
                futures[future] = batch_indices

            completed_lineups = 0
            for future in as_completed(futures):
                batch_indices = futures[future]

                try:
                    batch_results = future.result()

                    # Store results (TRANSPOSED: store as column, not row)
                    for lineup_idx, scores in batch_results.items():
                        test_scores_all_sims[:, lineup_idx] = scores

                    completed_lineups += len(batch_indices)

                    # Progress update
                    if completed_lineups % max(1, num_test // 10) == 0 or completed_lineups == num_test:
                        elapsed = time.time() - phase3_start
                        rate = completed_lineups / elapsed
                        eta = (num_test - completed_lineups) / rate if rate > 0 else 0
                        logger.info(f"    Scored {completed_lineups:,}/{num_test:,} test lineups "
                                    f"({rate:,.0f} lineups/sec, ETA: {eta:.0f}s)")

                except Exception as e:
                    logger.error(f"Batch {batch_indices[0]}-{batch_indices[-1]} failed: {e}")
                    raise

        phase3_elapsed = time.time() - phase3_start
        logger.info(f"✓ Phase 3 complete in {phase3_elapsed:.1f}s ({num_test / phase3_elapsed:,.0f} lineups/sec)")

        # ==================================================================
        # PHASE 4: Score all field lineups across all simulations (VECTORIZED)
        # ==================================================================
        logger.info(f"Phase 4: Scoring {num_field:,} field lineups (vectorized)...")
        phase4_start = time.time()

        # Batch field lineups across workers
        lineups_per_worker = max(1, num_field // max_workers)
        lineup_batches = []

        for worker_idx in range(max_workers):
            start_idx = worker_idx * lineups_per_worker
            end_idx = min(start_idx + lineups_per_worker, num_field)

            if start_idx < num_field:
                batch_indices = list(range(start_idx, end_idx))
                lineup_batches.append(batch_indices)

        # Score field lineups in parallel (TRANSPOSED: sims × lineups)
        field_scores_all_sims = np.zeros((num_simulations, num_field), dtype=np.float64)

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for batch_indices in lineup_batches:
                future = executor.submit(
                    _score_lineups_batch,
                    batch_indices,
                    field_lineup_names,
                    all_player_scores,
                    num_simulations
                )
                futures[future] = batch_indices

            completed_lineups = 0
            for future in as_completed(futures):
                batch_indices = futures[future]

                try:
                    batch_results = future.result()

                    # Store results (TRANSPOSED: store as column, not row)
                    for lineup_idx, scores in batch_results.items():
                        field_scores_all_sims[:, lineup_idx] = scores

                    completed_lineups += len(batch_indices)

                    # Progress update
                    if completed_lineups % max(1, num_field // 10) == 0 or completed_lineups == num_field:
                        elapsed = time.time() - phase4_start
                        rate = completed_lineups / elapsed
                        eta = (num_field - completed_lineups) / rate if rate > 0 else 0
                        logger.info(f"    Scored {completed_lineups:,}/{num_field:,} field lineups "
                                    f"({rate:,.0f} lineups/sec, ETA: {eta:.0f}s)")

                except Exception as e:
                    logger.error(f"Batch {batch_indices[0]}-{batch_indices[-1]} failed: {e}")
                    raise

        phase4_elapsed = time.time() - phase4_start
        logger.info(f"✓ Phase 4 complete in {phase4_elapsed:.1f}s ({num_field / phase4_elapsed:,.0f} lineups/sec)")

        # ==================================================================
        # PHASE 5: Rank and calculate payouts for each simulation
        # ==================================================================
        logger.info(f"Phase 5: Ranking and calculating payouts across {num_simulations} simulations...")
        phase5_start = time.time()

        # Calculate last ITM rank from payout structure
        last_itm_rank = max(rank_end for rank_start, rank_end, payout in payout_structure if payout > 0)
        logger.info(f"  Last in-the-money rank: {last_itm_rank:,}")
        logger.info(f"  Any lineup ranking {last_itm_rank + 1:,} or worse receives $0")

        # Initialize results storage (TRANSPOSED: sims × lineups)
        test_payouts = np.zeros((num_simulations, num_test), dtype=np.float64)
        test_percentiles = np.zeros((num_simulations, num_test), dtype=np.float64)

        # Process each simulation (this is now fast - just ranking)
        for sim_idx in range(num_simulations):
            test_scores_this_sim = test_scores_all_sims[sim_idx, :]  # ← ROW access now!
            field_scores_this_sim = field_scores_all_sims[sim_idx, :]  # ← ROW access now!

            payouts, percentiles = _rank_and_calculate_payouts_for_simulation(
                sim_idx,
                test_scores_this_sim,
                field_scores_this_sim,
                payout_array,
                bucket_size,
                field_size,
                last_itm_rank
            )

            test_payouts[sim_idx, :] = payouts  # ← ROW write now!
            test_percentiles[sim_idx, :] = percentiles  # ← ROW write now!

            # Progress update
            if (sim_idx + 1) % max(1, num_simulations // 10) == 0 or (sim_idx + 1) == num_simulations:
                elapsed = time.time() - phase5_start
                rate = (sim_idx + 1) / elapsed
                eta = (num_simulations - sim_idx - 1) / rate if rate > 0 else 0
                logger.info(f"  Ranked {sim_idx + 1}/{num_simulations} simulations "
                            f"({rate:.1f} sims/sec, ETA: {eta:.0f}s)")

        phase5_elapsed = time.time() - phase5_start
        logger.info(f"✓ Phase 5 complete in {phase5_elapsed:.1f}s")

        # ==================================================================
        # SUMMARY
        # ==================================================================
        elapsed = time.time() - start_time
        logger.info(f"\n{'=' * 60}")
        logger.info(f"✓ All simulations complete in {elapsed:.1f}s")
        logger.info(f"  Phase 1 (Generate player scores): {phase1_elapsed:.1f}s ({phase1_elapsed / elapsed * 100:.1f}%)")
        logger.info(f"  Phase 2 (Reorganize data): {phase2_elapsed:.1f}s ({phase2_elapsed / elapsed * 100:.1f}%)")
        logger.info(f"  Phase 3 (Score test lineups): {phase3_elapsed:.1f}s ({phase3_elapsed / elapsed * 100:.1f}%)")
        logger.info(f"  Phase 4 (Score field lineups): {phase4_elapsed:.1f}s ({phase4_elapsed / elapsed * 100:.1f}%)")
        logger.info(f"  Phase 5 (Rank & payouts): {phase5_elapsed:.1f}s ({phase5_elapsed / elapsed * 100:.1f}%)")
        logger.info(f"  Overall rate: {num_simulations / elapsed:.1f} sims/sec")
        logger.info(f"{'=' * 60}\n")

        # Calculate EV metrics
        logger.info("Calculating EV metrics...")

        # Transpose for fast row access
        test_payouts_T = test_payouts.T  # Now (num_test, num_simulations)
        test_percentiles_T = test_percentiles.T

        results = []

        for test_idx in range(num_test):
            test_lineup = test_lineups[test_idx]
            test_lineup_name = ' | '.join([p['player name'] for p in test_lineup])
            payouts = test_payouts_T[test_idx, :]  # ← ROW access - fast!
            percentiles = test_percentiles_T[test_idx, :]  # ← ROW access - fast!

            mean_payout = float(np.mean(payouts))
            stdev_payout = float(np.std(payouts))
            p95_payout = float(np.percentile(payouts, 95))
            median_payout = float(np.median(payouts))
            itm_frequency = float((payouts > 0).mean())
            top_1pct_freq = float((percentiles >= 99.0).mean())

            results.append({
                'lineup_id': test_idx,
                'lineup': test_lineup_name,
                'field_relative_ev': mean_payout - buy_in,
                'payout_stdev': stdev_payout,
                'p95_payout': p95_payout,
                'median_payout': median_payout,
                'itm_frequency': itm_frequency,
                'top_1pct_frequency': top_1pct_freq
            })

        results_df = pd.DataFrame(results).sort_values('field_relative_ev', ascending=False).reset_index(drop=True)
        logger.info(f"\nField-Relative EV Summary:")
        logger.info(f"  Top lineup EV: ${results_df.iloc[0]['field_relative_ev']:.4f}")
        logger.info(f"  Median EV: ${results_df['field_relative_ev'].median():.4f}")
        logger.info(f"  Mean EV: ${results_df['field_relative_ev'].mean():.4f}")
        logger.info(f"  Lineups with positive EV: {(results_df['field_relative_ev'] > 0).sum():,}")

        return results_df


    def _prepare_cython_data(self) -> Tuple[Dict, Tuple]:
        """Prepare data for Cython lineup generation."""
        # Create FLEX pool
        flex_pool = self.players_df[self.players_df['position'].isin(['RB', 'WR', 'TE'])]

        grouped_data = {
            'QB': self.players_df[self.players_df['position'] == 'QB'],
            'RB': self.players_df[self.players_df['position'] == 'RB'],
            'WR': self.players_df[self.players_df['position'] == 'WR'],
            'TE': self.players_df[self.players_df['position'] == 'TE'],
            'FLEX': flex_pool,
            'DST': self.players_df[self.players_df['position'] == 'DST']
        }

        player_data_dicts = {pos: group.to_dict('records') for pos, group in grouped_data.items()}

        # Pre-calculate min/max values for pruning
        precalculated_data = self._precalculate_bounds(player_data_dicts)

        return player_data_dicts, precalculated_data

    def _precalculate_bounds(self, player_data_dicts: Dict) -> Tuple[Dict, Dict, Dict, Dict]:
        """Pre-calculate min/max salary and points bounds."""
        precalculated_min_salaries = {}
        precalculated_max_salaries = {}
        precalculated_min_points = {}
        precalculated_max_points = {}

        for pos, count in required_counts.items():
            players = player_data_dicts.get(pos, [])
            if not players:
                precalculated_min_salaries[pos] = 0
                precalculated_max_salaries[pos] = 0
                precalculated_min_points[pos] = 0
                precalculated_max_points[pos] = 0
                continue

            sorted_by_salary = sorted(players, key=lambda x: x['salary'])
            min_salary_sum = sum(p['salary'] for p in sorted_by_salary[:count])
            max_salary_sum = sum(p['salary'] for p in sorted_by_salary[-count:])

            sorted_by_points = sorted(players, key=lambda x: x['points'])
            min_points_sum = sum(p['points'] for p in sorted_by_points[:count])
            max_points_sum = sum(p['points'] for p in sorted_by_points[-count:])

            precalculated_min_salaries[pos] = min_salary_sum
            precalculated_max_salaries[pos] = max_salary_sum
            precalculated_min_points[pos] = min_points_sum
            precalculated_max_points[pos] = max_points_sum

        return (precalculated_min_salaries, precalculated_max_salaries,
                precalculated_min_points, precalculated_max_points)

    def _export_generated_lineups(self, lineups: List[List[Dict]]) -> None:
        """Export generated lineups to Excel for validation."""
        logger.info("Exporting generated lineups...")

        export_data = []
        for idx, lineup in enumerate(lineups):
            lineup_names = [player['player name'] for player in lineup]
            total_salary = sum(player['salary'] for player in lineup)
            total_points = sum(player['points'] for player in lineup)

            export_data.append({
                'lineup_id': idx,
                'lineup': ' | '.join(lineup_names),
                'total_salary': total_salary,
                'total_points': total_points,
                'QB': next((p['player name'] for p in lineup if p['position'] == 'QB'), ''),
                'RB1': next((p['player name'] for p in lineup if p['position'] == 'RB'), ''),
                'RB2': [p['player name'] for p in lineup if p['position'] == 'RB'][1] if len([p for p in lineup if p['position'] == 'RB']) > 1 else '',
                'WR1': next((p['player name'] for p in lineup if p['position'] == 'WR'), ''),
                'WR2': [p['player name'] for p in lineup if p['position'] == 'WR'][1] if len([p for p in lineup if p['position'] == 'WR']) > 1 else '',
                'WR3': [p['player name'] for p in lineup if p['position'] == 'WR'][2] if len([p for p in lineup if p['position'] == 'WR']) > 2 else '',
                'TE': next((p['player name'] for p in lineup if p['position'] == 'TE'), ''),
                'FLEX': self._get_flex_player(lineup),
                'DST': next((p['player name'] for p in lineup if p['position'] == 'DST'), '')
            })

        export_df = pd.DataFrame(export_data)
        export_df.to_excel("generated_lineups.xlsx", index=False)
        logger.info(f"Exported {len(lineups):,} lineups to generated_lineups.xlsx")

    def _get_flex_player(self, lineup: List[Dict]) -> str:
        """Determine which player is in the FLEX position."""
        # Count required positions
        rb_count = len([p for p in lineup if p['position'] == 'RB'])
        wr_count = len([p for p in lineup if p['position'] == 'WR'])
        te_count = len([p for p in lineup if p['position'] == 'TE'])

        # FLEX is the extra player beyond base requirements (2 RB, 3 WR, 1 TE)
        if rb_count > 2:
            rb_players = [p['player name'] for p in lineup if p['position'] == 'RB']
            return rb_players[-1]  # Return last RB as FLEX
        elif wr_count > 3:
            wr_players = [p['player name'] for p in lineup if p['position'] == 'WR']
            return wr_players[-1]  # Return last WR as FLEX
        elif te_count > 1:
            te_players = [p['player name'] for p in lineup if p['position'] == 'TE']
            return te_players[-1]  # Return last TE as FLEX

        return ''  # Shouldn't happen with valid lineups

    def _run_monte_carlo_with_indices(self, lineup_names: List[List[str]],
                                      num_simulations: int,
                                      base_seed=None) -> pd.DataFrame:
        """Run monte carlo simulator."""
        # Prepare players DataFrame
        simulation_columns = ['position', 'player name', 'points', 'stdev', 'team', 'game id', 'alpha', 'loc', 'scale','distribution type', 'lower bound', 'upper bound', 'historical_samples', 'smooth_factor']
        players_df_for_sim = self.players_df[simulation_columns].copy()

        # Run simulation - the new monte carlo handles indexing internally
        results_df = run_monte_carlo_parallelization(
            players_df_for_sim,
            self.correlation_df,
            lineup_names,
            num_simulations,
            base_seed=base_seed
        )

        return results_df


    def _export_simulation_results_from_dict(self, lineup_scores: Dict[int, np.ndarray],
                                           lineup_names: Optional[List[List[str]]],
                                           num_simulations: int) -> None:
        """Export simulation results - optimized version."""
        logger.info("Exporting simulation results...")

        # Only create DataFrame if we need to export
        export_data = []

        for lineup_id in sorted(lineup_scores.keys())[:1000]:  # Top 1000 only
            scores = lineup_scores[lineup_id]
            lineup_str = ' | '.join(lineup_names[lineup_id]) if lineup_names else str(lineup_id)

            # Calculate stats directly from numpy array (fast!)
            export_data.append({
                'lineup_id': lineup_id,
                'lineup': lineup_str,
                'mean_score': float(np.mean(scores)),
                'std_score': float(np.std(scores)),
                'min_score': float(np.min(scores)),
                'max_score': float(np.max(scores)),
                'median_score': float(np.median(scores)),
                'p75_score': float(np.percentile(scores, 75)),
                'p95_score': float(np.percentile(scores, 95)),
                **{f'hit_rate_{thresh}': float((scores >= thresh).mean())
                   for thresh in self.payout_thresholds}
            })

        # Only create DataFrame at the end for export
        export_df = pd.DataFrame(export_data)
        export_df.to_csv("simulation_results.csv", index=False)
        logger.info(f"Exported simulation results for {len(export_df):,} lineups")


    def run_full_pipeline(self, target_lineups_1: int = 150000,
                          target_lineups_2: int = 150000,
                          target_field_size: int = 118000,
                          num_simulations: int = 100,
                          target_individual_ownership: Dict[str, float] = None,
                          target_2stack: pd.DataFrame = None,
                          target_3stack: pd.DataFrame = None,
                          target_4stack: pd.DataFrame = None) -> pd.DataFrame:
        """Run the complete pipeline with ownership-matched field."""

        logger.info("=" * 60)
        logger.info("LINEUP OPTIMIZATION PIPELINE")
        logger.info("=" * 60)

        total_start = time.time()

        base_seed = np.random.randint(0, 2 ** 31 - 1)
        logger.info(f"Pipeline base_seed: {base_seed}")

        # Step 1: Generate candidate lineups
        candidate_lineups = self.step1_generate_lineups(
            target_lineups=target_lineups_1,
            export_lineups=False
        )

        # Step 2: Select ownership-matched subset for field
        logger.info(f"\nSTEP 2: Selecting ownership-matched field subset...")
        field_lineups = self.step2_select_field_subset(
            lineups=candidate_lineups,
            target_field_size=target_field_size,
            target_individual_ownership=target_individual_ownership,
            target_2stack=target_2stack
        )

        # Step 3: Generate fresh test lineups
        logger.info(f"\nSTEP 3: Generating {target_lineups_2:,} fresh test lineups...")
        test_lineups = self.step1_generate_lineups(
            target_lineups=target_lineups_2,
            export_lineups=False
        )

        # Step 4: Calculate field-relative EV (includes simulation with CRN)
        logger.info(f"\nSTEP 4: Calculating field-relative EV (CRN + Bootstrap)...")
        results_with_ev = self.step6_calculate_field_relative_ev(
            test_lineups=test_lineups,
            field_lineups=field_lineups,  # ← NEW: Pass lineups, not scores
            num_simulations=num_simulations,  # ← NEW: Tell it how many sims
            payout_structure=payout_structure,
            field_size=target_field_size,
            base_seed=base_seed  # ← NEW: Pass seed for reproducibility
        )

        # Step 5: Export top 100K
        top_100k = results_with_ev.nlargest(100000, 'field_relative_ev')
        top_100k.to_excel("top_100k_lineups.xlsx", index=False)
        logger.info(f"Exported top 100K lineups to top_100k_lineups.xlsx")

        total_elapsed = time.time() - total_start
        minutes = int(total_elapsed // 60)
        seconds = int(total_elapsed % 60)

        logger.info("\n" + "=" * 60)
        logger.info("PIPELINE COMPLETE")
        logger.info(f"Total runtime: {minutes}m {seconds}s")
        logger.info("=" * 60)

        return results_with_ev


def main():
    """Main execution function with testing exports."""
    print()

    try:
        # Initialize pipeline
        pipeline = LineupOptimizationPipeline(df, correlation_df)

        # Run pipeline with exports enabled for testing
        results = pipeline.run_full_pipeline(
            target_lineups_1=750000,  # Generate n lineups
            target_lineups_2=1000000,
            target_field_size=field_size,
            num_simulations=1000,  # n simulations per lineup
            target_individual_ownership=indiv_ownership_df,
            target_2stack=target_2stack
        )

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()