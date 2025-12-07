import pandas as pd
import pickle

required_counts = {
    'QB': 1,
    'WR': 3,
    'RB': 2,
    'TE': 1,
    'DST': 1,
    'FLEX': 1
}

min_salary = 49500
max_salary = 50000

min_points = 50
max_points = float('inf')

total_lineup_size = 9

max_players_per_team = 3
max_players_per_game = 5

raw_df = pd.read_excel('/Users/JustinHarris/Downloads/Model Test 11-30-25.xlsx', 'Player Data').sort_values(by=['salary'], ascending=False)
df = raw_df[raw_df['in pool'] == 1]

correlation_df = pd.read_excel('/Users/JustinHarris/Downloads/Model Test 11-30-25.xlsx', 'Correlation Matrix', index_col=0)

indiv_ownership_df = df[['player name', 'ownership']]
raw_target_2stack = pd.read_excel('/Users/JustinHarris/Downloads/Model Test 11-30-25.xlsx', '2-Player Stacks', index_col=0)
target_2stack = raw_target_2stack[['player_1', 'player_2', 'joint_ownership']]

POSITION_TIER_BOUNDS = {
    'QB1': (4, 44),
    'QB2': (2, 41),
    'QB3': (0, 37),
    'RB1': (4, 59),
    'RB2': (1, 40),
    'RB3': (0, 33),
    'RB4': (0, 31),
    'WR1': (3, 43),
    'WR2': (0, 42),
    'WR3': (0, 38),
    'WR4': (0, 29),
    'TE1': (0, 46),
    'TE2': (0, 29),
    'TE3': (0, 34),
    'DST1': (-4, 29),
    'DST2': (-4, 24),
    'DST3': (-4, 20),
}

'''POSITION_TIER_BOUNDS = {
    'QB1': None,
    'QB2': None,
    'QB3': None,
    'RB1': None,
    'RB2': None,
    'RB3': None,
    'RB4': None,
    'WR1': None,
    'WR2': None,
    'WR3': None,
    'WR4': None,
    'TE1': None,
    'TE2': None,
    'TE3': None,
    'DST1': None,
    'DST2': None,
    'DST3': None,
}'''

#big field
field_size = 118000
#field_size = 19000
#field_size = 10
buy_in = 0.10

#big field
payout_structure = [
    (1, 1, 500),
    (2, 2, 300),
    (3, 3, 200),
    (4, 4, 150),
    (5, 5, 100),
    (6, 7, 75),
    (8, 10, 50),
    (11, 13, 40),
    (14, 16, 30),
    (17, 20, 25),
    (21, 25, 20),
    (26, 30, 15),
    (31, 40, 10),
    (41, 55, 8),
    (56, 70, 6),
    (71, 90, 5),
    (91, 115, 4),
    (116, 150, 3),
    (151, 200, 2),
    (201, 265, 1.50),
    (266, 385, 1),
    (386, 705, 0.75),
    (706, 1515, 0.50),
    (1516, 3570, 0.40),
    (3571, 9375, 0.30),
    (9376, 28495, 0.20),
]

'''payout_structure = [
    (1, 1, 200),
    (2, 2, 150),
    (3, 3, 100),
    (4, 4, 75),
    (5, 5, 50),
    (6, 6, 40),
    (7, 7, 30),
    (8, 8, 25),
    (9, 10, 20),
    (11, 13, 15),
    (14, 16, 10),
    (17, 20, 8),
    (21, 25, 6),
    (26, 35, 5),
    (36, 45, 4),
    (46, 70, 3),
    (71, 140, 2),
    (141, 295, 1.5),
    (296, 720, 1),
    (721, 1810, 0.75),
    (1811, 4556, 0.5),
]'''

'''payout_structure = [
    (1, 1, 300),
    (2, 2, 200),
    (3, 3, 125),
    (4, 4, 80),
    (5, 5, 55),
    (6, 10, 30),
    (11, 15, 25),
    (16, 20, 20),
    (21, 25, 15),
    (26, 30, 10),
    (31, 40, 8),
    (41, 50, 6),
    (51, 60, 5),
    (61, 75, 4),
    (76, 95, 3),
    (96, 125, 2),
    (126, 165, 1.5),
    (166, 310, 1),
    (311, 700, 0.75),
    (701, 1650, 0.50),
    (1651, 3765, 0.40),
    (3766, 9080, 0.30),
    (9081, 21365, 0.20)
]'''

with open('bootstrap_data.pkl', 'rb') as f:
    bootstrap_data = pickle.load(f)


def attach_bootstrap_data_to_players(players_df, bootstrap_data):
    """
    Add historical_samples, smooth_factor to each player based on position tier.
    Args:
        players_df: DataFrame with player data
        bootstrap_data: Dict[position_tier -> {'data': array, 'lower': float, ...}]
    Returns:
        DataFrame with added columns
    """
    # Create new columns
    players_df = players_df.copy()
    players_df['historical_samples'] = None
    players_df['smooth_factor'] = None

    # Track how many players we couldn't match
    unmatched_players = []

    for idx, row in players_df.iterrows():
        pos_tier = row['position tier']
        if pos_tier in bootstrap_data:
            # Get bootstrap data for this position tier
            tier_data = bootstrap_data[pos_tier]
            # Attach historical samples and smoothing factor
            players_df.at[idx, 'historical_samples'] = tier_data['data']
            players_df.at[idx, 'smooth_factor'] = tier_data['smooth_factor']
        else:
            unmatched_players.append((row['player name'], pos_tier))

   # Report any issues
    if unmatched_players:
        print(f"\n⚠ Warning: {len(unmatched_players)} players couldn't be matched to bootstrap data:")
        for player_name, pos_tier in unmatched_players[:5]:
            print(f"  - {player_name} (position tier: {pos_tier})")
        if len(unmatched_players) > 5:
            print(f"  ... and {len(unmatched_players) - 5} more")

    # Verify all matched
    matched_count = players_df['historical_samples'].notna().sum()
    print(f"✓ Successfully attached bootstrap data to {matched_count}/{len(players_df)} players")
    pd.set_option('display.max_columns', None)

    return players_df


# Attach bootstrap data to player DataFrame
df = attach_bootstrap_data_to_players(df, bootstrap_data)
