import pandas as pd
import numpy as np
from scipy.stats import spearmanr

# Read the Excel file
df = pd.read_excel('/Users/JustinHarris/PycharmProjects/Draftkings/historical_data_cleaned.xlsx')

print("Data preview:")
print(df.head())
print(f"\nShape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# Ensure we have the necessary columns
#required_cols = ['Week', 'Team', 'Opp', 'position', 'actual_points']###
required_cols = ['Week', 'Team', 'Opp', 'position_tier', 'actual_points']
for col in required_cols:
    if col not in df.columns:
        print(f"\nERROR: Missing required column '{col}'")
        print(f"Available columns: {df.columns.tolist()}")
        exit()

# Clean data
#df = df.dropna(subset=['Week', 'Team', 'Opp', 'position', 'actual_points'])###
df = df.dropna(subset=['Week', 'Team', 'Opp', 'position_tier', 'actual_points'])
df['actual_points'] = pd.to_numeric(df['actual_points'], errors='coerce')
df = df.dropna(subset=['actual_points'])

print(f"\nCleaned data shape: {df.shape}")

# Create game identifier (each game appears twice, once per team)
# Sort teams alphabetically to create consistent game ID
df['team_pair'] = df.apply(lambda x: '_'.join(sorted([str(x['Team']), str(x['Opp'])])), axis=1)
df['game_id'] = df['Week'].astype(str) + '_' + df['team_pair']

# Get all positions
#positions = sorted(df['position'].unique())###
positions = sorted(df['position_tier'].unique())
print(f"\nPositions in data: {positions}")


# For each game, create TWO records - one from each team's perspective
def create_game_level_data():
    """
    Create a dataset where each game generates TWO rows:
    - One from Team A's perspective (Team A = home, Team B = opponent)
    - One from Team B's perspective (Team B = home, Team A = opponent)

    This ensures every team appears in both 'home' and 'opponent' columns.
    """
    game_data = []

    for game_id in df['game_id'].unique():
        game_df = df[df['game_id'] == game_id]

        # Get the two teams
        teams = game_df['Team'].unique()
        if len(teams) != 2:
            continue  # Skip if we don't have both teams

        team_a, team_b = teams[0], teams[1]

        # Record 1: From Team A's perspective
        record_a = {'game_id': f"{game_id}_A"}

        # Team A positions (home)
        team_a_data = game_df[game_df['Team'] == team_a]
        for pos in positions:
            #pos_data = team_a_data[team_a_data['position'] == pos]['actual_points'].values###
            pos_data = team_a_data[team_a_data['position_tier'] == pos]['actual_points'].values
            record_a[pos] = np.mean(pos_data) if len(pos_data) > 0 else np.nan

        # Team B positions (opponent)
        team_b_data = game_df[game_df['Team'] == team_b]
        for pos in positions:
            #pos_data = team_b_data[team_b_data['position'] == pos]['actual_points'].values###
            pos_data = team_b_data[team_b_data['position_tier'] == pos]['actual_points'].values
            record_a[f"{pos}_Opp"] = np.mean(pos_data) if len(pos_data) > 0 else np.nan

        game_data.append(record_a)

        # Record 2: From Team B's perspective (flipped)
        record_b = {'game_id': f"{game_id}_B"}

        # Team B positions (home)
        for pos in positions:
            #pos_data = team_b_data[team_b_data['position'] == pos]['actual_points'].values###
            pos_data = team_b_data[team_b_data['position_tier'] == pos]['actual_points'].values
            record_b[pos] = np.mean(pos_data) if len(pos_data) > 0 else np.nan

        # Team A positions (opponent)
        for pos in positions:
            #pos_data = team_a_data[team_a_data['position'] == pos]['actual_points'].values###
            pos_data = team_a_data[team_a_data['position_tier'] == pos]['actual_points'].values
            record_b[f"{pos}_Opp"] = np.mean(pos_data) if len(pos_data) > 0 else np.nan

        game_data.append(record_b)

    return pd.DataFrame(game_data)


# Create game-level dataset
print("\nCreating game-level dataset...")
game_df = create_game_level_data()
pd.set_option('display.max_columns', None)
print(f"Game-level data shape: {game_df.shape}")
print(f"Number of game records (2x games): {len(game_df)}")

# List all position columns in specific order: same team first, then opponent
# Order: QB, WR, RB, TE, DST, QB_Opp, WR_Opp, RB_Opp, TE_Opp, DST_Opp
#ordered_positions = ['QB', 'WR', 'RB', 'TE', 'DST']###
ordered_positions = ['QB1', 'QB2', 'QB3', 'WR1', 'WR2', 'WR3', 'WR4', 'RB1', 'RB2', 'RB3', 'RB4', 'TE1', 'TE2', 'TE3', 'DST1', 'DST2', 'DST3']
position_cols = ordered_positions + [f"{pos}_Opp" for pos in ordered_positions]
print(f"\nPosition columns: {position_cols}")

# Display sample of game-level data
print("\nSample game records:")
print(game_df[position_cols].head(10))

# Calculate Spearman correlation matrix
print("\nCalculating correlations...")

# Initialize correlation matrix
n_positions = len(position_cols)
corr_matrix = pd.DataFrame(index=position_cols, columns=position_cols, dtype=float)
pval_matrix = pd.DataFrame(index=position_cols, columns=position_cols, dtype=float)
n_matrix = pd.DataFrame(index=position_cols, columns=position_cols, dtype=int)

# Calculate correlations for all pairs
for i, pos1 in enumerate(position_cols):
    for j, pos2 in enumerate(position_cols):
        if i == j:
            corr_matrix.loc[pos1, pos2] = 1.0
            pval_matrix.loc[pos1, pos2] = 0.0
            n_matrix.loc[pos1, pos2] = len(game_df[pos1].dropna())
        else:
            # Get data for both positions, removing rows where either is missing
            valid_data = game_df[[pos1, pos2]].dropna()
            #print(valid_data)

            if len(valid_data) >= 30:  # Need at least 30 points!!!
                corr, pval = spearmanr(valid_data[pos1], valid_data[pos2])
                corr_matrix.loc[pos1, pos2] = corr
                pval_matrix.loc[pos1, pos2] = pval
                n_matrix.loc[pos1, pos2] = len(valid_data)
            else:
                corr_matrix.loc[pos1, pos2] = np.nan
                pval_matrix.loc[pos1, pos2] = np.nan
                n_matrix.loc[pos1, pos2] = len(valid_data)

# Verify symmetry for opposing correlations
print("\n" + "=" * 100)
print("VERIFICATION: QB vs DST_Opp should equal DST_Opp vs QB")
print("=" * 100)
#print(f"QB vs DST_Opp: {corr_matrix.loc['QB', 'DST_Opp']:.4f}")###
#print(f"DST_Opp vs QB: {corr_matrix.loc['DST_Opp', 'QB']:.4f}")###
#print(f"Difference: {abs(corr_matrix.loc['QB', 'DST_Opp'] - corr_matrix.loc['DST_Opp', 'QB']):.6f}")###
print(f"QB vs DST_Opp: {corr_matrix.loc['QB2', 'DST3_Opp']:.4f}")
print(f"DST_Opp vs QB: {corr_matrix.loc['DST3_Opp', 'QB2']:.4f}")
print(f"Difference: {abs(corr_matrix.loc['QB3', 'DST3_Opp'] - corr_matrix.loc['DST3_Opp', 'QB2']):.6f}")

# Display results
print("\n" + "=" * 100)
print("UNIFIED CORRELATION MATRIX (Same Team + Opposing Team)")
print("=" * 100)
print("\nSpearman Correlation Coefficients:")
print(corr_matrix.round(4))

print("\n" + "=" * 100)
print("P-VALUES")
print("=" * 100)
print(pval_matrix.round(4))

print("\n" + "=" * 100)
print("SAMPLE SIZES (number of game records)")
print("=" * 100)
print(n_matrix)

# Highlight significant correlations
print("\n" + "=" * 100)
print("SIGNIFICANT CORRELATIONS (p < 0.05)")
print("=" * 100)

significant_pairs = []
for i, pos1 in enumerate(position_cols):
    for j, pos2 in enumerate(position_cols):
        if i < j:  # Only show each pair once
            pval = pval_matrix.loc[pos1, pos2]
            corr = corr_matrix.loc[pos1, pos2]
            n = n_matrix.loc[pos1, pos2]

            if not np.isnan(pval) and pval < 0.05:
                sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*"
                significant_pairs.append({
                    'Pair': f"{pos1} - {pos2}",
                    'Correlation': corr,
                    'P-value': pval,
                    'N': n,
                    'Sig': sig
                })

sig_df = pd.DataFrame(significant_pairs).sort_values('P-value')
print(sig_df.to_string(index=False))

# Export results
corr_matrix.to_csv('unified_correlation_matrix.csv')
'''pval_matrix.to_csv('correlation_pvalues.csv')
n_matrix.to_csv('correlation_sample_sizes.csv')

# Create detailed report
with open('unified_correlation_report.txt', 'w') as f:
    f.write("NFL POSITION CORRELATION ANALYSIS - UNIFIED MATRIX (CORRECTED)\n")
    f.write("=" * 100 + "\n\n")

    f.write(f"Number of game records analyzed: {len(game_df)} (2 records per game)\n")
    f.write(f"Positions: {', '.join(positions)}\n\n")

    f.write("Matrix includes:\n")
    f.write("  - Same-team correlations (e.g., QB vs WR on same team)\n")
    f.write("  - Opposing-team correlations (e.g., QB vs DST_Opp)\n")
    f.write("  - Each game generates 2 records (one from each team's perspective)\n")
    f.write("  - This ensures QB vs DST_Opp = DST_Opp vs QB (symmetry)\n\n")

    f.write("SYMMETRY VERIFICATION:\n")
    f.write(f"QB vs DST_Opp: {corr_matrix.loc['QB', 'DST_Opp']:.6f}\n")
    f.write(f"DST_Opp vs QB: {corr_matrix.loc['DST_Opp', 'QB']:.6f}\n\n")

    f.write("=" * 100 + "\n")
    f.write("CORRELATION MATRIX\n")
    f.write("=" * 100 + "\n")
    f.write(corr_matrix.to_string())

    f.write("\n\n" + "=" * 100 + "\n")
    f.write("P-VALUES\n")
    f.write("=" * 100 + "\n")
    f.write(pval_matrix.to_string())

    f.write("\n\n" + "=" * 100 + "\n")
    f.write("SAMPLE SIZES\n")
    f.write("=" * 100 + "\n")
    f.write(n_matrix.to_string())

    f.write("\n\n" + "=" * 100 + "\n")
    f.write("SIGNIFICANT CORRELATIONS (p < 0.05)\n")
    f.write("=" * 100 + "\n")
    f.write(sig_df.to_string(index=False))

print("\n" + "=" * 100)
print("Results saved to:")
print("  - unified_correlation_matrix.csv")
print("  - correlation_pvalues.csv")
print("  - correlation_sample_sizes.csv")
print("  - unified_correlation_report.txt")
print("=" * 100)'''