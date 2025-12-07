# This script reads player data and generates all possible stacking combinations
# for each game. These combinations are then exported to a single XLSX file with
# separate sheets for each stack size.

import pandas as pd
from itertools import combinations

# Import the main player DataFrame from Parameters.py
from Parameters import df

def generate_game_stacks(player_df):
    """
    Generates all possible stacking combinations for each game based on the player data.
    A stack is defined as a QB combined with one or more offensive players from the same team.

    Args:
        player_df (pd.DataFrame): The DataFrame containing player information.

    Returns:
        dict: A dictionary with keys '2-player', '3-player', and '4-player',
              each containing a list of tuples representing all possible stacks of that size.
    """
    # Create a unique game key by sorting the team and opponent names
    player_df['game_key'] = player_df.apply(
        lambda row: '-'.join(sorted([row['team'], row['opponent']])),
        axis=1
    )

    stacks_by_size = {
        '2-player': [],
        '3-player': [],
        '4-player': []
    }

    # Iterate through each unique game
    for game_key, game_group in player_df.groupby('game_key'):
        # Iterate through each unique team in the current game
        for team, team_group in game_group.groupby('team'):
            # Find the QB(s) on this team
            qbs = team_group[team_group['position'] == 'QB']['player name'].tolist()
            # Find the other offensive players (WR, RB, TE) on this team
            other_offensive_players = team_group[
                (team_group['position'] == 'WR') |
                (team_group['position'] == 'RB') |
                (team_group['position'] == 'TE')
                ]['player name'].tolist()

            # Find the opponent team's offensive players, excluding DST
            opponent_team = game_group[
                (game_group['team'] != team) &
                (game_group['position'] != 'DST')
                ]['player name'].tolist()

            # Exclude the opposing QB from the opponent's team list
            opposing_qbs = game_group[(game_group['team'] != team) & (game_group['position'] == 'QB')][
                'player name'].tolist()
            opponent_team = [p for p in opponent_team if p not in opposing_qbs]

            # If there are no QBs or other offensive players, skip this team
            if not qbs or not other_offensive_players:
                continue

            # Generate stacks for each QB
            for qb in qbs:
                # Generate 2-player stacks (QB + 1 player from same team)
                for combo in combinations(other_offensive_players, 1):
                    stack = tuple([game_key, qb] + list(combo))
                    stacks_by_size['2-player'].append(stack)

                # Generate 3-player stacks with three players from the same team
                # We need a QB and two other players from the same team
                if len(other_offensive_players) >= 2:
                    for combo in combinations(other_offensive_players, 2):
                        stack = tuple([game_key, qb] + list(combo))
                        stacks_by_size['3-player'].append(stack)

                # Generate 3-player stacks with one opponent player
                # We need a QB, one player from their team, and one from the opposing team
                if len(other_offensive_players) >= 1 and len(opponent_team) >= 1:
                    for same_team_player in combinations(other_offensive_players, 1):
                        for opponent_player in combinations(opponent_team, 1):
                            # Get the positions for the two non-QB players
                            same_team_pos = player_df[player_df['player name'] == same_team_player[0]]['position'].iloc[
                                0]
                            opponent_pos = player_df[player_df['player name'] == opponent_player[0]]['position'].iloc[0]

                            # Check to make sure we don't have the QB-RB-RB stack
                            if not (same_team_pos == 'RB' and opponent_pos == 'RB'):
                                stack = tuple([game_key, qb] + list(same_team_player) + list(opponent_player))
                                stacks_by_size['3-player'].append(stack)

                # Generate 4-player stacks with one opponent player
                # We need a QB, two players from their team, and one from the opposing team
                # Ensure there are enough players on both teams
                if len(other_offensive_players) >= 2 and len(opponent_team) >= 1:
                    for same_team_combo in combinations(other_offensive_players, 2):
                        for opponent_combo in combinations(opponent_team, 1):
                            stack = tuple([game_key] + [qb] + list(same_team_combo) + list(opponent_combo))
                            stacks_by_size['4-player'].append(stack)

    return stacks_by_size


def export_stacks_to_xlsx(stacks_dict):
    """
    Exports the generated stacks into a single XLSX file with separate sheets for each size.
    """
    print("Exporting stacks to a single XLSX file...")

    output_path = 'stacks.xlsx'

    with pd.ExcelWriter(output_path, engine='xlsxwriter') as writer:
        # Export 2-player stacks
        if stacks_dict['2-player']:
            df_2player = pd.DataFrame(stacks_dict['2-player'], columns=['Game', 'player_1', 'player_2'])
            df_2player.to_excel(writer, sheet_name='2-Player Stacks', index=False)
            print("Successfully wrote 2-player stacks to '2-Player Stacks' sheet.")

        # Export 3-player stacks (same team)
        if stacks_dict['3-player']:
            df_3player_same_team = pd.DataFrame(stacks_dict['3-player'], columns=['Game', 'QB', 'Player 1', 'Player 2'])
            df_3player_same_team.to_excel(writer, sheet_name='3-Player Stacks', index=False)
            print("Successfully wrote all 3-player stacks to '3-Player Stacks' sheet.")

        # Export 4-player stacks
        if stacks_dict['4-player']:
            df_4player = pd.DataFrame(stacks_dict['4-player'],
                                      columns=['Game', 'QB', 'Same Team Player 1', 'Same Team Player 2',
                                               'Opponent Player'])
            df_4player.to_excel(writer, sheet_name='4-Player Stacks', index=False)
            print("Successfully wrote 4-player stacks to '4-Player Stacks' sheet.")

    print(f"Process complete. Check your directory for '{output_path}'.")


if __name__ == '__main__':
    print("Generating all possible stacking combinations from Parameters.py...")
    all_game_stacks = generate_game_stacks(df.copy())

    # Export the generated stacks to a single XLSX file
    export_stacks_to_xlsx(all_game_stacks)
