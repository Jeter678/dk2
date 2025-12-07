import pandas as pd
import numpy as np
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.stats import skewnorm
from typing import Dict, List, Tuple, Any, Optional
from collections import defaultdict
from itertools import combinations
import logging
from distribution_registry import DistributionRegistry

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
DEFAULT_POSITIONS = ['QB', 'WR', 'RB', 'TE', 'DST']
MATRIX_POSITION_ORDER = ['QB_Self', 'WR_Self', 'RB_Self', 'TE_Self', 'DST_Self',
                         'QB_Opp', 'WR_Opp', 'RB_Opp', 'TE_Opp', 'DST_Opp']
MIN_EIGENVALUE_THRESHOLD = 1e-12
MAX_STACK_SIZE = 4  # Pre-compute up to 4-player combinations


def precompute_game_correlations(players_df: pd.DataFrame, correlation_matrix: pd.DataFrame) -> Dict[Tuple[str, ...], Dict[str, Any]]:
    """
    Pre-compute correlation matrices for all player combinations within each game.
    This is done once at the start, then lookups are fast during simulation.
    """
    logger.info("Pre-computing game correlations...")
    start_time = time.time()

    players_df_dict = players_df.set_index('player name').to_dict('index')
    correlation_np_array = correlation_matrix.to_numpy()
    position_map = {pos: i for i, pos in enumerate(MATRIX_POSITION_ORDER)}

    # Group players by game
    game_players = defaultdict(list)
    for player_name, player_data in players_df_dict.items():
        game_id = player_data['game id']
        game_players[game_id].append(player_name)
    # Pre-compute all combinations for each game
    global_correlation_cache = {}
    total_combinations = 0

    for game_id, players_in_game in game_players.items():
        # Generate all 2, 3, and 4 player combinations
        for stack_size in range(2, min(MAX_STACK_SIZE + 1, len(players_in_game) + 1)):
            for player_combo in combinations(players_in_game, stack_size):
                player_combo_sorted = tuple(sorted(player_combo))
                # Compute correlation for this combination
                corr_data = _compute_combination_correlation(
                    player_combo_sorted, players_df_dict, correlation_np_array, position_map
                )

                if corr_data is not None:
                    global_correlation_cache[player_combo_sorted] = corr_data
                    total_combinations += 1

    elapsed = time.time() - start_time
    logger.info(f"Pre-computed {total_combinations:,} player combinations across {len(game_players)} games in {elapsed:.1f}s")

    return global_correlation_cache

###using precompute_game_level_correlations
def precompute_game_level_correlations(players_df: pd.DataFrame,
                                       correlation_matrix: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """
    Pre-compute correlation matrices for ALL players in each game (not just lineup combinations).
    This is the foundation for Common Random Numbers (CRN) approach where we generate
    scores for all players once per simulation, then reuse across lineups.
    Args:
        players_df: DataFrame with all players (must include 'game id', 'player name', etc.)
        correlation_matrix: Full correlation matrix for position correlations
    Returns:
        Dict mapping game_id -> {
            'players_list': List of all player names in this game,
            'L': Cholesky decomposition matrix,
            'dist_types': Distribution types for each player,
            'dist_params': Distribution parameters for each player,
            'lower_bounds': Lower bounds for each player,
            'upper_bounds': Upper bounds for each player,
            'true_mean': True means for correlation calculation,
            'true_stdev': True stdevs for correlation calculation
        }
    """
    logger.info("Pre-computing game-level correlations for CRN...")
    start_time = time.time()

    # Convert to dict for faster lookup
    players_df_dict = players_df.set_index('player name').to_dict('index')
    correlation_np_array = correlation_matrix.to_numpy()
    position_map = {pos: i for i, pos in enumerate(MATRIX_POSITION_ORDER)}

    # Group players by game
    game_players = defaultdict(list)
    for player_name in players_df['player name']:
        game_id = players_df_dict[player_name]['game id']
        game_players[game_id].append(player_name)
    logger.info(f"Found {len(game_players)} games with players")

    # Pre-compute correlation structure for each game
    game_correlation_cache = {}

    for game_id, players_in_game in game_players.items():
        # Sort players for consistency
        players_in_game_sorted = sorted(players_in_game)
        try:
            # Compute correlation structure for ALL players in this game
            corr_data = _compute_game_level_correlation(
                players_in_game_sorted,
                players_df_dict,
                correlation_np_array,
                position_map
            )

            if corr_data is not None:
                game_correlation_cache[game_id] = corr_data
                logger.info(f"  ✓ Game {game_id}: {len(players_in_game_sorted)} players")
            else:
                logger.warning(f"  ✗ Game {game_id}: Failed to compute correlation")

        except Exception as e:
            logger.error(f"  ✗ Game {game_id}: Error - {e}")
            continue

    elapsed = time.time() - start_time
    logger.info(f"Pre-computed {len(game_correlation_cache)} game correlations in {elapsed:.1f}s")

    return game_correlation_cache

###using generate_all_player_scores_for_simulation
def generate_all_player_scores_for_simulation(players_df_dict: Dict[str, Dict],
                                              game_correlation_cache: Dict[str, Dict],
                                              simulation_seed: int) -> Dict[str, float]:
    """
    Generate scores for ALL players in the player pool for ONE simulation.
    This is the core of Common Random Numbers (CRN) approach.
    Args:
        players_df_dict: Dict mapping player_name -> player_data
        game_correlation_cache: Pre-computed correlation structures per game
        simulation_seed: Seed for this specific simulation (for reproducibility)
    Returns:
        Dict mapping player_name -> score for this simulation
    """
    # Set seed for this simulation
    np.random.seed(simulation_seed)
    player_scores = {}

    # Generate scores for each game independently
    for game_id, corr_data in game_correlation_cache.items():
        players_list = corr_data['players_list']
        L = corr_data['L']
        n_players = len(players_list)

        # Step 1: Generate correlated standard normals using Cholesky
        z = np.random.standard_normal(n_players)
        correlated_z = L @ z
        # Step 2: Transform to uniform [0,1] via normal CDF
        from scipy.stats import norm
        u = norm.cdf(correlated_z)

        # Step 3: Transform to empirical distributions via empirical PPF
        for i in range(n_players):
            player_name = players_list[i]
            player_data = players_df_dict[player_name]

            # Get bootstrap data
            historical_samples = player_data['historical_samples']
            smooth_factor = player_data['smooth_factor']
            lower_bound = player_data['lower bound']
            upper_bound = player_data['upper bound']

            # Calculate smoothing bandwidth
            smoothing_bandwidth = smooth_factor * np.std(historical_samples)

            # Handle edge cases for u
            u_safe = np.clip(u[i], 1e-10, 1 - 1e-10)
            # Transform to empirical distribution
            player_score = DistributionRegistry.empirical_ppf(
                u=np.array([u_safe]),
                historical_samples=historical_samples,
                smoothing_bandwidth=smoothing_bandwidth,
                lower_bound=lower_bound,
                upper_bound=upper_bound
            )[0]

            # Store this player's score for this simulation
            player_scores[player_name] = player_score

    return player_scores


def generate_all_simulations_player_scores(players_df_dict: Dict[str, Dict],
                                           game_correlation_cache: Dict[str, Dict],
                                           num_simulations: int,
                                           base_seed: Optional[int] = None) -> Dict[int, Dict[str, float]]:
    """
    Generate player scores for ALL simulations.

    This creates the complete CRN structure: for each simulation, every player
    has a score, and these scores can be reused across all lineups.

    Args:
        players_df_dict: Player data lookup
        game_correlation_cache: Game correlation structures
        num_simulations: Number of simulations to run
        base_seed: Base seed for reproducibility

    Returns:
        Dict mapping sim_idx -> {player_name -> score}

    Example:
        all_scores = {
            0: {'Mahomes': 25.3, 'Kelce': 12.1, 'Allen': 30.2, ...},  # Sim 1
            1: {'Mahomes': 18.7, 'Kelce': 8.4, 'Allen': 22.1, ...},   # Sim 2
            ...
        }
    """
    logger.info(f"Generating CRN player scores for {num_simulations} simulations...")
    start_time = time.time()

    all_simulation_scores = {}

    for sim_idx in range(num_simulations):
        # Create unique seed for this simulation
        if base_seed is not None:
            simulation_seed = base_seed + sim_idx
        else:
            simulation_seed = np.random.randint(0, 2 ** 31 - 1)

        # Generate all player scores for this simulation
        player_scores = generate_all_player_scores_for_simulation(
            players_df_dict,
            game_correlation_cache,
            simulation_seed
        )

        all_simulation_scores[sim_idx] = player_scores

        # Progress update
        if (sim_idx + 1) % max(1, num_simulations // 10) == 0:
            elapsed = time.time() - start_time
            rate = (sim_idx + 1) / elapsed
            logger.info(f"  Generated {sim_idx + 1}/{num_simulations} simulations ({rate:.0f} sims/sec)")

    elapsed = time.time() - start_time
    logger.info(f"✓ Generated all player scores in {elapsed:.1f}s")

    return all_simulation_scores


def score_lineups_from_player_scores(lineups: List[List[str]],
                                     all_simulation_scores: Dict[int, Dict[str, float]],
                                     num_simulations: int) -> Dict[int, np.ndarray]:
    """
    Score all lineups using pre-generated player scores (CRN approach).

    This is MUCH faster than generating scores per lineup because we just
    sum up pre-generated scores from a lookup table.

    Args:
        lineups: List of lineups (each lineup is a list of 9 player names)
        all_simulation_scores: Pre-generated scores from generate_all_simulations_player_scores()
        num_simulations: Number of simulations

    Returns:
        Dict mapping lineup_idx -> array of simulation scores
    """
    logger.info(f"Scoring {len(lineups):,} lineups using CRN player scores...")
    start_time = time.time()

    lineup_scores = {}

    for lineup_idx, lineup in enumerate(lineups):
        # Initialize scores array for this lineup
        scores = np.zeros(num_simulations, dtype=np.float64)

        # For each simulation, sum up the player scores
        for sim_idx in range(num_simulations):
            player_scores_this_sim = all_simulation_scores[sim_idx]

            # Sum scores for all 9 players in this lineup
            lineup_score = sum(player_scores_this_sim[player] for player in lineup)
            scores[sim_idx] = lineup_score

        lineup_scores[lineup_idx] = scores

        # Progress update
        if (lineup_idx + 1) % max(1, len(lineups) // 10) == 0:
            elapsed = time.time() - start_time
            rate = (lineup_idx + 1) / elapsed
            logger.info(f"  Scored {lineup_idx + 1}/{len(lineups):,} lineups ({rate:,.0f} lineups/sec)")

    elapsed = time.time() - start_time
    rate = len(lineups) / elapsed
    logger.info(f"✓ Scored all lineups in {elapsed:.1f}s ({rate:,.0f} lineups/sec)")

    return lineup_scores

###using _compute_game_level_correlation - here is where you change position to position_tier for correlation
def _compute_game_level_correlation(players_in_game: List[str],
                                    players_df_dict: Dict[str, Dict],
                                    correlation_np_array: np.ndarray,
                                    position_map: Dict[str, int]) -> Optional[Dict[str, Any]]:
    """
    Compute correlation data for ALL players in a single game.
    Similar to _compute_combination_correlation but for entire game, not just lineup subset.
    Args:
        players_in_game: List of all player names in this game (sorted)
        players_df_dict: Player data lookup
        correlation_np_array: Correlation matrix
        position_map: Mapping of position strings to matrix indices
    Returns:
        Dict with correlation data, or None if computation fails
    """
    try:
        # Verify all players are from the same game (sanity check)
        games = {players_df_dict[player]['game id'] for player in players_in_game}
        if len(games) != 1:
            logger.warning(f"Players from multiple games: {games}")
            return None

        # Get teams involved in this game
        teams = {players_df_dict[player]['team'] for player in players_in_game}
        teams_list = sorted(list(teams))

        if len(teams) != 2:
            logger.warning(f"Game doesn't have exactly 2 teams: {teams}")
            return None

        # Build position mapping for correlation matrix
        # Assign Self/Opp based on alphabetical team order for consistency
        team1 = teams_list[0]
        game_correlated_positions = []

        for player in players_in_game:
            player_team = players_df_dict[player]['team']
            player_position = players_df_dict[player]['position']
            # Team1 = Self, Team2 = Opp
            suffix = '_Self' if player_team == team1 else '_Opp'
            game_correlated_positions.append(player_position + suffix)

        # Extract bounds for each player
        game_lower_bounds = []
        game_upper_bounds = []

        for player in players_in_game:
            player_data = players_df_dict[player]

            # Extract bounds
            game_lower_bounds.append(player_data['lower bound'])
            game_upper_bounds.append(player_data['upper bound'])

        # Calculate statistics for covariance matrix
        game_means = np.array([players_df_dict[p]['points'] for p in players_in_game])

        # Calculate true means and stdevs from historical samples
        true_means = []
        true_stdevs = []

        for player in players_in_game:
            player_data = players_df_dict[player]
            historical_samples = player_data['historical_samples']

            # Use historical statistics
            true_means.append(np.mean(historical_samples))
            true_stdevs.append(np.std(historical_samples))

        true_means = np.array(true_means)
        true_stdevs = np.array(true_stdevs)

        if np.any(true_stdevs <= 0):
            logger.warning(f"Invalid stdevs in game: {true_stdevs}")
            return None

        # Build correlation submatrix
        n = len(game_correlated_positions)
        sub_corr_matrix = np.zeros((n, n))

        for i, pos1 in enumerate(game_correlated_positions):
            for j, pos2 in enumerate(game_correlated_positions):
                idx1 = position_map.get(pos1)
                idx2 = position_map.get(pos2)

                if idx1 is not None and idx2 is not None:
                    sub_corr_matrix[i, j] = correlation_np_array[idx1, idx2]
                else:
                    sub_corr_matrix[i, j] = 1.0 if i == j else 0.0

        # Regularize and perform Cholesky decomposition
        eigenvalues = np.linalg.eigvalsh(sub_corr_matrix)
        min_eigenvalue = np.min(eigenvalues)

        if min_eigenvalue < 0:
            regularization = np.abs(min_eigenvalue) + MIN_EIGENVALUE_THRESHOLD
            sub_corr_matrix += np.eye(n) * regularization
        else:
            sub_corr_matrix += np.eye(n) * MIN_EIGENVALUE_THRESHOLD

        # Perform Cholesky decomposition
        L = np.linalg.cholesky(sub_corr_matrix)

        return {
            'players_list': list(players_in_game),
            'L': L,
            'lower_bounds': game_lower_bounds,
            'upper_bounds': game_upper_bounds,
            'true_mean': true_means,
            'true_stdev': true_stdevs,
            'game_means': game_means
        }

    except Exception as e:
        logger.error(f"Error computing game correlation: {e}")
        import traceback
        traceback.print_exc()
        return None


def _compute_combination_correlation(player_combination: Tuple[str, ...],
                                     players_df_dict: Dict[str, Dict],
                                     correlation_np_array: np.ndarray,
                                     position_map: Dict[str, int]) -> Optional[Dict[str, Any]]:
    """Compute correlation data for a specific combination of players."""
    try:
        # Verify all players are from the same game
        games = {players_df_dict[player]['game id'] for player in player_combination}
        if len(games) != 1:
            return None

        # Get teams involved
        teams = {players_df_dict[player]['team'] for player in player_combination}
        teams_list = sorted(list(teams))

        # Build position mapping for correlation matrix
        game_correlated_positions = []
        if len(teams) == 1:
            # All players from same team - use Self positions only
            for player in player_combination:
                game_correlated_positions.append(players_df_dict[player]['position'] + '_Self')
        else:
            # Multiple teams - assign Self/Opp based on team order
            team1 = teams_list[0]
            for player in player_combination:
                player_team = players_df_dict[player]['team']
                suffix = '_Self' if player_team == team1 else '_Opp'
                game_correlated_positions.append(players_df_dict[player]['position'] + suffix)

        # Extract player statistics
        game_dist_types = [players_df_dict[p].get('distribution type', 'Skew-Normal') for p in player_combination]
        game_dist_params = []
        for player, dist_type in zip(player_combination, game_dist_types):
            params = DistributionRegistry.extract_params(players_df_dict[player], dist_type)
            game_dist_params.append(params)

        # Calculate statistics for covariance matrix
        game_stdevs = []
        game_means = np.array([players_df_dict[p]['points'] for p in player_combination])

        for dist_type, params in zip(game_dist_types, game_dist_params):
            stats_func = DistributionRegistry.get_stats_function(dist_type)
            mean, var = stats_func(**params, moments='mv')
            stdev = np.sqrt(np.maximum(var, 1e-12))
            game_stdevs.append(stdev)

        game_stdevs = np.array(game_stdevs)

        if np.any(game_stdevs <= 0):
            return None

        # Build correlation submatrix
        n = len(game_correlated_positions)
        sub_corr_matrix = np.zeros((n, n))

        for i, pos1 in enumerate(game_correlated_positions):
            for j, pos2 in enumerate(game_correlated_positions):
                idx1 = position_map.get(pos1)
                idx2 = position_map.get(pos2)
                if idx1 is not None and idx2 is not None:
                    sub_corr_matrix[i, j] = correlation_np_array[idx1, idx2]
                else:
                    sub_corr_matrix[i, j] = 1.0 if i == j else 0.0

        # Build and regularize covariance matrix
        eigenvalues = np.linalg.eigvalsh(sub_corr_matrix)
        min_eigenvalue = np.min(eigenvalues)

        if min_eigenvalue < 0:
            regularization = np.abs(min_eigenvalue) + MIN_EIGENVALUE_THRESHOLD
            sub_corr_matrix += np.eye(n) * regularization
        else:
            sub_corr_matrix += np.eye(n) * MIN_EIGENVALUE_THRESHOLD

        # Perform Cholesky decomposition
        L = np.linalg.cholesky(sub_corr_matrix)

        true_means = []
        true_stdevs = []
        for dist_type, params in zip(game_dist_types, game_dist_params):
            stats_func = DistributionRegistry.get_stats_function(dist_type)
            mean, var = stats_func(**params, moments='mv')
            true_means.append(mean)
            true_stdevs.append(np.sqrt(np.maximum(var, 1e-12)))

        return {
            'L': L,
            'true_mean': np.array(true_means),
            'true_stdev': np.array(true_stdevs),
            'players_list': list(player_combination),
            'game_means': game_means,
            'dist_types': game_dist_types,
            'dist_params': game_dist_params
        }
    except Exception:
        return None


def _simulate_correlated_player_group(player_combination: Tuple[str, ...],
                                      correlation_cache: Dict[Tuple[str, ...], Dict[str, Any]]) -> Dict[str, float]:
    """Simulate scores for a correlated group of players using pre-computed cache."""
    if player_combination not in correlation_cache:
        return None  # Will fall back to uncorrelated simulation

    corr_data = correlation_cache[player_combination]
    L = corr_data['L']
    true_mean = corr_data['true_mean']
    true_stdev = corr_data['true_stdev']
    players_list = corr_data['players_list']
    game_means = corr_data['game_means']
    game_alphas = corr_data['game_alphas']

    # Generate correlated random variables
    raw_z = skewnorm.rvs(a=game_alphas, size=len(players_list))
    z = (raw_z - true_mean) / np.maximum(true_stdev, 1e-12)
    correlated_points = game_means + L @ z

    return {players_list[i]: correlated_points[i] for i in range(len(players_list))}


def simulate_lineups_batch_python(lineups: List[List[str]],
                           players_df_dict: Dict[str, Dict],
                           correlation_cache: Dict[Tuple[str, ...], Dict[str, Any]],
                           num_simulations: int) -> Dict[int, np.ndarray]:
    """
    Simulate a batch of lineups using pre-computed correlation cache with vectorization.
    """
    lineup_scores = {}

    # Pre-generate ALL random numbers needed for this batch
    # This is much faster than calling skewnorm.rvs() millions of times individually
    rng = np.random.default_rng()

    for lineup_idx, lineup in enumerate(lineups):
        # Group players by game once per lineup
        print(lineup)###
        lineup_by_game = defaultdict(list)
        for player in lineup:
            if player in players_df_dict:
                game = players_df_dict[player]['game id']
                lineup_by_game[game].append(player)

        # Identify which players need uncorrelated simulation
        uncorrelated_players = []
        correlated_groups = []
        for game_players in lineup_by_game.values():
            if len(game_players) == 1:
                uncorrelated_players.append(game_players[0])
            else:
                player_combo = tuple(sorted(game_players))
                if player_combo in correlation_cache:
                    correlated_groups.append(player_combo)
                else:
                    # Cache miss - treat as uncorrelated
                    uncorrelated_players.extend(game_players)

        # Vectorized simulation: generate all scores at once
        scores = np.zeros(num_simulations, dtype=np.float64)

        # Generate uncorrelated scores in batch
        # Generate uncorrelated scores in batch
        # Generate uncorrelated scores in batch (BOOTSTRAP)
        if uncorrelated_players:

            for player in uncorrelated_players:
                player_data = players_df_dict[player]

                # Get bootstrap data (historical samples + smoothing)
                historical_samples = player_data['historical_samples']
                smooth_factor = player_data['smooth_factor']
                lower_bound = player_data['lower bound']
                upper_bound = player_data['upper bound']

                # Calculate smoothing bandwidth (smooth_factor is a multiplier)
                # smooth_factor = 0.15 means "15% of the historical std"
                smoothing_bandwidth = smooth_factor * np.std(historical_samples)

                # Generate all simulations for this player at once (BOOTSTRAP)
                player_scores = DistributionRegistry.sample_bootstrap_with_smoothing(
                    historical_samples=historical_samples,
                    n_samples=num_simulations,
                    smoothing_bandwidth=smoothing_bandwidth,
                    lower_bound=lower_bound,
                    upper_bound=upper_bound,
                    random_state=rng
                )

                scores += player_scores

        # Generate correlated scores (BOOTSTRAP WITH GAUSSIAN COPULA)
        from scipy.stats import norm

        for player_combo in correlated_groups:
            corr_data = correlation_cache[player_combo]
            L = corr_data['L']
            players_list = corr_data['players_list']
            n_players = len(players_list)

            # Generate all simulations for this group
            for sim_idx in range(num_simulations):
                # Step 1: Generate correlated standard normals (UNCHANGED)
                z = np.random.standard_normal(n_players)
                correlated_z = L @ z

                # Step 2: Transform to uniform [0,1] via normal CDF (UNCHANGED)
                u = norm.cdf(correlated_z)

                # Step 3: Transform to EMPIRICAL distribution via EMPIRICAL PPF (CHANGED)
                for i in range(n_players):
                    player_name = players_list[i]
                    player_data = players_df_dict[player_name]

                    # Get bootstrap data
                    historical_samples = player_data['historical_samples']
                    smooth_factor = player_data['smooth_factor']
                    lower_bound = player_data['lower bound']
                    upper_bound = player_data['upper bound']

                    # Calculate smoothing bandwidth
                    smoothing_bandwidth = smooth_factor * np.std(historical_samples)

                    # Handle edge cases for u (must be in (0, 1))
                    u_safe = np.clip(u[i], 1e-10, 1 - 1e-10)

                    # Transform uniform to empirical distribution
                    player_score = DistributionRegistry.empirical_ppf(
                        u=np.array([u_safe]),  # empirical_ppf expects array
                        historical_samples=historical_samples,
                        smoothing_bandwidth=smoothing_bandwidth,
                        lower_bound=lower_bound,
                        upper_bound=upper_bound
                    )[0]  # Extract scalar from array

                    scores[sim_idx] += player_score

        lineup_scores[lineup_idx] = scores

    return lineup_scores


# CRN approach doesn't need a Cython/Python toggle - it's pure Python with numpy
# The speed comes from doing less work (generate each player once, not per lineup)
# If we want to optimize further later, we can Cythonize the scoring function

def simulate_lineups_batch(lineups, players_df_dict, correlation_cache, num_simulations):
    """
    DEPRECATED: This wrapper is no longer used with CRN approach.

    CRN uses run_monte_carlo_parallelization() directly, which handles
    everything internally.
    """
    raise NotImplementedError(
        "This function is deprecated. Use run_monte_carlo_parallelization() directly."
    )


def run_monte_carlo_batched_with_indices(players_df: pd.DataFrame,
                                         correlation_cache: Dict[Tuple[str, ...], Dict[str, Any]],
                                         lineup_data: List[Tuple[int, List[str]]],
                                         num_simulations: int,
                                         base_seed: Optional[int] = None) -> Dict[int, np.ndarray]:
    """Run simulation on a batch while preserving original lineup indices."""
    if base_seed is not None:
        # Use deterministic seed derived from base seed + process ID for each worker
        seed = base_seed + os.getpid()
    else:
        # Fall back to random seeding
        seed = os.getpid()

    np.random.seed(seed)

    # Prepare player data
    players_df = players_df.copy()
    players_df['position'] = pd.Categorical(players_df['position'], categories=DEFAULT_POSITIONS, ordered=True)
    players_df_dict = players_df.sort_values(by=['position'], ascending=True).set_index('player name').to_dict('index')

    # Extract lineups with their original indices
    original_indices = [idx for idx, _ in lineup_data]
    #print(original_indices) ###
    lineups = [lineup for _, lineup in lineup_data]

    # Simulate all lineups

    temp_scores = simulate_lineups_batch(lineups, players_df_dict, correlation_cache, num_simulations)

    # Map back to original indices
    final_scores = {}
    for temp_idx, original_idx in enumerate(original_indices):
        final_scores[original_idx] = temp_scores[temp_idx]

    return final_scores


def run_monte_carlo_parallelization(players_df: pd.DataFrame,
                                    correlation_matrix: pd.DataFrame,
                                    lineups: List[List[str]],
                                    num_simulations: int,
                                    max_workers: Optional[int] = None,
                                    base_seed: Optional[int] = None) -> Dict[int, np.ndarray]:
    """
    Run Monte Carlo simulation with CRN (Common Random Numbers) approach.

    NEW APPROACH:
    1. Pre-compute game-level correlations (once)
    2. Generate all player scores for each simulation (once per sim)
    3. Score all lineups by looking up player scores (fast!)

    This is MUCH faster than the old approach because:
    - Each player is simulated once per simulation (not once per lineup appearance)
    - Lineup scoring is just lookup + sum (no RNG calls)
    - Parallelization is simpler (parallelize by simulation, not by lineup)

    Args:
        players_df: Player data DataFrame
        correlation_matrix: Correlation matrix
        lineups: List of lineups (each is list of player names)
        num_simulations: Number of Monte Carlo simulations
        max_workers: Number of parallel workers (None = auto-detect)
        base_seed: Base seed for reproducibility

    Returns:
        Dict mapping lineup_idx -> array of simulation scores
    """
    if max_workers is None:
        max_workers = os.cpu_count() or 1

    logger.info(f"=" * 80)
    logger.info(f"MONTE CARLO SIMULATION WITH CRN + BOOTSTRAP")
    logger.info(f"=" * 80)
    logger.info(f"Lineups: {len(lineups):,}")
    logger.info(f"Simulations: {num_simulations:,}")
    logger.info(f"Workers: {max_workers}")
    logger.info(f"Base seed: {base_seed}")
    logger.info(f"=" * 80)

    # Step 1: Prepare player data
    players_df = players_df.copy()
    players_df['position'] = pd.Categorical(players_df['position'],
                                            categories=DEFAULT_POSITIONS,
                                            ordered=True)
    players_df_dict = players_df.sort_values(by=['position'], ascending=True).set_index('player name').to_dict('index')

    # Step 2: Pre-compute game-level correlations (ONCE)
    logger.info("Step 1: Pre-computing game-level correlations...")
    game_correlation_cache = precompute_game_level_correlations(players_df, correlation_matrix)

    # Step 3: Generate all player scores for all simulations
    logger.info("Step 2: Generating player scores for all simulations (CRN)...")
    all_simulation_scores = generate_all_simulations_player_scores(
        players_df_dict,
        game_correlation_cache,
        num_simulations,
        base_seed
    )

    # Step 4: Score all lineups using pre-generated player scores
    logger.info("Step 3: Scoring lineups from pre-generated player scores...")
    lineup_scores = score_lineups_from_player_scores(
        lineups,
        all_simulation_scores,
        num_simulations
    )

    logger.info(f"=" * 80)
    logger.info(f"✓ SIMULATION COMPLETE")
    logger.info(f"=" * 80)

    return lineup_scores


def rank_lineups_across_simulations(all_lineup_scores: Dict[int, np.ndarray],
                                    payout_structure: List[Tuple[int, int, float]],
                                    field_size: int,
                                    num_simulations: int) -> Dict[int, Dict[str, float]]:
    """
    Cross-rank lineups for each simulation iteration using bucketed payouts and
    calculate ownership-adjusted EV metrics.

    Args:
        all_lineup_scores: Dict[lineup_id → array of num_simulations scores]
        payout_structure: List of tuples (rank_start, rank_end, payout_amount)
        field_size: Total number of lineups in the field
        num_simulations: Number of Monte Carlo simulations per lineup

    Returns:
        Dict[lineup_id → {
            'ownership_adjusted_ev': float,
            'median_percentile': float,
            'p90_percentile': float,
            'p10_percentile': float,
            'payout_stdev': float,
            'top_1pct_frequency': float,
            'top_01pct_frequency': float,
            'top_001pct_frequency': float,
            'payout_array': np.ndarray,
            'percentile_array': np.ndarray
        }]
    """

    # Create bucketed ranking function
    rank_to_payout = create_bucketed_ranking_function(
        payout_structure, field_size, num_simulations
    )

    # Get lineup metadata
    lineup_ids = sorted(all_lineup_scores.keys())
    num_lineups = len(lineup_ids)

    logger.info(f"Cross-ranking {num_lineups:,} lineups across {num_simulations} simulations...")

    # Initialize storage for results
    lineup_metrics = {lid: {
        'payouts': np.zeros(num_simulations, dtype=np.float64),
        'percentiles': np.zeros(num_simulations, dtype=np.float64)
    } for lid in lineup_ids}

    start_time = time.time()

    # For each simulation iteration
    for sim_idx in range(num_simulations):
        if (sim_idx + 1) % max(1, num_simulations // 10) == 0:
            logger.info(f"  Processed {sim_idx + 1}/{num_simulations} simulations...")

        # Extract scores for this simulation across all lineups
        scores_this_sim = [(lid, all_lineup_scores[lid][sim_idx]) for lid in lineup_ids]

        # Sort by score descending (highest score = rank 1)
        scores_this_sim.sort(key=lambda x: x[1], reverse=True)

        # Assign ranks and payouts using bucketed lookup
        for rank, (lid, score) in enumerate(scores_this_sim, start=1):
            payout = rank_to_payout(rank)
            percentile = 100.0 * (1.0 - rank / field_size)

            lineup_metrics[lid]['payouts'][sim_idx] = payout
            lineup_metrics[lid]['percentiles'][sim_idx] = percentile

    elapsed = time.time() - start_time
    logger.info(f"Cross-ranking complete in {elapsed:.1f}s")

    # Calculate summary metrics for each lineup
    logger.info("Calculating summary metrics...")
    results = {}

    for lid in lineup_ids:
        payouts = lineup_metrics[lid]['payouts']
        percentiles = lineup_metrics[lid]['percentiles']

        # Calculate metrics
        avg_payout = float(np.mean(payouts))
        median_percentile = float(np.median(percentiles))
        p90_percentile = float(np.percentile(percentiles, 90))
        p10_percentile = float(np.percentile(percentiles, 10))
        payout_stdev = float(np.std(payouts))

        # Frequency of reaching certain thresholds
        top_1pct_threshold = 99.0
        top_01pct_threshold = 99.9
        top_001pct_threshold = 99.99

        top_1pct_freq = float((percentiles >= top_1pct_threshold).mean())
        top_01pct_freq = float((percentiles >= top_01pct_threshold).mean())
        top_001pct_freq = float((percentiles >= top_001pct_threshold).mean())

        results[lid] = {
            'ownership_adjusted_ev': avg_payout,
            'median_percentile': median_percentile,
            'p90_percentile': p90_percentile,
            'p10_percentile': p10_percentile,
            'payout_stdev': payout_stdev,
            'top_1pct_frequency': top_1pct_freq,
            'top_01pct_frequency': top_01pct_freq,
            'top_001pct_frequency': top_001pct_freq,
            'payout_array': payouts,
            'percentile_array': percentiles
        }

    logger.info("Summary metrics complete")

    return results

###using create_bucketed_payout_lookup
def create_bucketed_payout_lookup(payout_structure: List[Tuple[int, int, float]],
                                  field_size: int,
                                  num_simulations: int) -> Tuple[Dict[int, float], int]:
    """
    Create a bucketed payout lookup table with flexible bucket size based on
    field size and number of simulations. Only creates buckets up to the last payout rank.
    Args:
        payout_structure: List of tuples (rank_start, rank_end, payout_amount)
        field_size: Total number of entries in the contest
        num_simulations: Number of Monte Carlo simulations per lineup
    Returns:
        Tuple of (bucket_lookup_dict, bucket_size)
        where bucket_lookup_dict[bucket_id] = average_payout
    """
    # Calculate optimal bucket size
    bucket_size = max(1, field_size // num_simulations)
    logger.info(f"Payout bucketing parameters:")
    logger.info(f"  Field size: {field_size:,}")
    logger.info(f"  Simulations: {num_simulations:,}")
    logger.info(f"  Bucket size: {bucket_size} ranks per bucket")

    # Find the last rank with a payout
    last_payout_rank = max(rank_end for rank_start, rank_end, payout in payout_structure if payout > 0)

    logger.info(f"  Last payout rank: {last_payout_rank:,}")

    # Build a full rank → payout mapping
    rank_to_payout = {}
    for rank in range(1, last_payout_rank + 1):
        rank_to_payout[rank] = _get_payout_for_rank(rank, payout_structure)

    # Aggregate into buckets (only up to last payout rank)
    bucket_lookup = {}
    bucket_id = 0

    for rank_start in range(1, last_payout_rank + 1, bucket_size):
        rank_end = min(rank_start + bucket_size - 1, last_payout_rank)

        # Calculate average payout for this bucket
        payouts_in_bucket = [
            rank_to_payout[rank]
            for rank in range(rank_start, rank_end + 1)
        ]

        avg_payout = float(np.mean(payouts_in_bucket))

        bucket_lookup[bucket_id] = avg_payout
        bucket_id += 1

    logger.info(f"Created {len(bucket_lookup)} buckets")
    logger.info(f"Sample buckets:")
    logger.info(f"  Bucket 0 (ranks 1-{bucket_size}): ${bucket_lookup[0]:.2f}")
    if 10 in bucket_lookup:
        logger.info(f"  Bucket 1 (ranks {1 * bucket_size + 1}-{2 * bucket_size}): ${bucket_lookup[1]:.2f}")
    logger.info(f"  Bucket {len(bucket_lookup) - 1} (final): ${bucket_lookup[len(bucket_lookup) - 1]:.2f}")

    return bucket_lookup, bucket_size


def _get_payout_for_rank(rank: int, payout_structure: List[Tuple[int, int, float]]) -> float:
    """
    Get payout for a specific rank from the payout structure.
    Returns 0 if rank is not in any tier.
    """
    for rank_start, rank_end, payout in payout_structure:
        if rank_start <= rank <= rank_end:
            return payout
    return 0.0


def create_bucketed_ranking_function(payout_structure: List[Tuple[int, int, float]],
                                     field_size: int,
                                     num_simulations: int) -> callable:
    """
    Create a pre-computed ranking function that maps rank → bucketed payout.
    Args:
        payout_structure: List of tuples (rank_start, rank_end, payout_amount)
        field_size: Total number of entries in the contest
        num_simulations: Number of Monte Carlo simulations per lineup
    Returns:
        Function that takes rank (int) → payout (float)
    """

    bucket_lookup, bucket_size = create_bucketed_payout_lookup(
        payout_structure, field_size, num_simulations
    )

    def rank_to_payout(rank: int) -> float:
        """Convert a rank (1-indexed) to bucketed payout."""
        if rank < 1:
            return 0.0
        bucket_id = (rank - 1) // bucket_size
        return bucket_lookup.get(bucket_id, 0.0)

    return rank_to_payout


def validate_crn_properties(all_simulation_scores: Dict[int, Dict[str, float]],
                            lineup_scores: Dict[int, np.ndarray],
                            lineups: List[List[str]],
                            num_simulations: int) -> bool:
    """
    Validate that CRN properties hold:
    1. Same player has same score across all lineups in a simulation
    2. Same player has different scores across simulations
    3. Lineup scores are correct sums of player scores

    Args:
        all_simulation_scores: Player scores per simulation
        lineup_scores: Lineup scores per simulation
        lineups: List of lineups
        num_simulations: Number of simulations

    Returns:
        True if validation passes
    """
    logger.info("\n" + "=" * 60)
    logger.info("VALIDATING CRN PROPERTIES")
    logger.info("=" * 60)

    # Test 1: Same player, same score within simulation
    logger.info("\nTest 1: Same player = same score within simulation")
    test_player = lineups[0][0]  # First player from first lineup

    # Find all lineups containing this player
    lineups_with_player = [i for i, lineup in enumerate(lineups) if test_player in lineup]

    if len(lineups_with_player) >= 2:
        sim_idx = 0
        expected_score = all_simulation_scores[sim_idx][test_player]

        logger.info(f"  Player: {test_player}")
        logger.info(f"  Simulation: {sim_idx}")
        logger.info(f"  Expected score: {expected_score:.2f}")
        logger.info(f"  Found in {len(lineups_with_player)} lineups")

        # Check that this player's contribution is the same in all lineups
        all_same = True
        for lineup_idx in lineups_with_player[:5]:  # Check first 5
            lineup = lineups[lineup_idx]
            # Manually recalculate to verify
            manual_score = sum(all_simulation_scores[sim_idx][p] for p in lineup)
            stored_score = lineup_scores[lineup_idx][sim_idx]

            if abs(manual_score - stored_score) > 0.01:
                logger.error(f"    ✗ Lineup {lineup_idx}: Manual={manual_score:.2f}, Stored={stored_score:.2f}")
                all_same = False

        if all_same:
            logger.info(f"  ✓ Player score consistent across all lineups")
        else:
            logger.error(f"  ✗ Player score NOT consistent!")
            return False

    # Test 2: Same player, different scores across simulations
    logger.info("\nTest 2: Same player = different scores across simulations")
    player_scores_across_sims = [
        all_simulation_scores[sim_idx][test_player]
        for sim_idx in range(min(10, num_simulations))
    ]

    logger.info(f"  Player: {test_player}")
    logger.info(f"  Scores across first 10 sims: {[f'{s:.1f}' for s in player_scores_across_sims]}")

    unique_scores = len(set(player_scores_across_sims))
    if unique_scores >= 8:  # At least 80% should be unique
        logger.info(f"  ✓ Scores vary across simulations ({unique_scores}/10 unique)")
    else:
        logger.warning(f"  ⚠ Low variation ({unique_scores}/10 unique) - check randomness")

    # Test 3: Lineup scores are correct sums
    logger.info("\nTest 3: Lineup scores = sum of player scores")

    test_lineup_idx = 0
    test_sim_idx = 0
    test_lineup = lineups[test_lineup_idx]

    manual_sum = sum(all_simulation_scores[test_sim_idx][p] for p in test_lineup)
    stored_sum = lineup_scores[test_lineup_idx][test_sim_idx]

    logger.info(f"  Lineup: {test_lineup_idx}")
    logger.info(f"  Simulation: {test_sim_idx}")
    logger.info(f"  Manual sum: {manual_sum:.2f}")
    logger.info(f"  Stored sum: {stored_sum:.2f}")
    logger.info(f"  Difference: {abs(manual_sum - stored_sum):.6f}")

    if abs(manual_sum - stored_sum) < 0.01:
        logger.info(f"  ✓ Lineup score matches player sum")
    else:
        logger.error(f"  ✗ Lineup score MISMATCH!")
        return False

    logger.info("\n" + "=" * 60)
    logger.info("✓ ALL CRN VALIDATIONS PASSED")
    logger.info("=" * 60 + "\n")

    return True