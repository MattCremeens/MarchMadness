import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import pymc as pm
import numpyro
import warnings
from collections import defaultdict, Counter


warnings.filterwarnings("ignore")

DATA_PATH = "data/"
HOLDOUT_SEASON = 2025

COVID_YEARS = [2020, 2021]

# =====================================================
# 1. LOAD DATA
# =====================================================

regular = pd.read_csv(DATA_PATH + "MRegularSeasonDetailedResults.csv")
seeds = pd.read_csv(DATA_PATH + "MNCAATourneySeeds.csv")
slots = pd.read_csv(DATA_PATH + "MNCAATourneySlots.csv")
massey = pd.read_csv(DATA_PATH + "MMasseyOrdinals.csv")
teams_df = pd.read_csv(DATA_PATH + "MTeams.csv")
tourney_results = pd.read_csv(DATA_PATH + "MNCAATourneyCompactResults.csv")

team_lookup = teams_df.set_index("TeamID")["TeamName"].to_dict()

regular = regular[~regular.Season.isin(COVID_YEARS)]
seeds = seeds[~seeds.Season.isin(COVID_YEARS)]
tourney_results = tourney_results[~tourney_results.Season.isin(COVID_YEARS)]

# =====================================================
# 2. CLEAN SEEDS
# =====================================================

seeds["SeedNum"] = seeds["Seed"].str.extract(r"(\d+)").astype(int)
seeds["SeedNumSq"] = seeds["SeedNum"] ** 2

# =====================================================
# 3. MASSEY AGGREGATION
# =====================================================

massey = (
    massey.sort_values("RankingDayNum")
    .groupby(["Season", "TeamID", "SystemName"])
    .tail(1)
)

massey = (
    massey.groupby(["Season", "TeamID"])["OrdinalRank"]
    .mean()
    .reset_index()
    .rename(columns={"OrdinalRank": "MasseyRank"})
)

# =====================================================
# 4. TEAM FEATURE BUILDER
# =====================================================

def build_team_features(df):

    w = df.rename(columns={
        "WTeamID": "TeamID",
        "WScore": "PtsFor",
        "LScore": "PtsAgainst",
        "WFGA": "FGA",
        "WFGM": "FGM",
        "WFGA3": "FGA3",
        "WFGM3": "FGM3",
        "WFTA": "FTA",
        "WTO": "TO",
        "WOR": "OR",
        "WDR": "DR"
    })

    l = df.rename(columns={
        "LTeamID": "TeamID",
        "LScore": "PtsFor",
        "WScore": "PtsAgainst",
        "LFGA": "FGA",
        "LFGM": "FGM",
        "LFGA3": "FGA3",
        "LFGM3": "FGM3",
        "LFTA": "FTA",
        "LTO": "TO",
        "WOR": "OR",
        "WDR": "DR"
    })

    g = pd.concat([w, l])

    g["Poss"] = g["FGA"] - g["OR"] + g["TO"] + 0.475 * g["FTA"]

    s = g.groupby(["Season", "TeamID"]).sum(numeric_only=True).reset_index()

    s["OffEff"] = s["PtsFor"] / s["Poss"]
    s["DefEff"] = s["PtsAgainst"] / s["Poss"]
    s["Margin"] = s["PtsFor"] - s["PtsAgainst"]

    s["eFG"] = (s["FGM"] + 0.5 * s["FGM3"]) / s["FGA"]
    s["TORate"] = s["TO"] / s["Poss"]
    s["FTRate"] = s["FTA"] / s["FGA"]

    return s[[
        "Season","TeamID",
        "Margin","OffEff","DefEff",
        "eFG","TORate","FTRate"
    ]]

team_features = build_team_features(regular)

team_features = team_features.merge(
    seeds[["Season","TeamID","SeedNum","SeedNumSq"]],
    on=["Season","TeamID"],
    how="left"
)

team_features = team_features.merge(
    massey,
    on=["Season","TeamID"],
    how="left"
)

# =====================================================
# 5. BUILD TRAINING DATA
# =====================================================

tourney_results["Team1"] = np.minimum(
    tourney_results["WTeamID"],
    tourney_results["LTeamID"]
)

tourney_results["Team2"] = np.maximum(
    tourney_results["WTeamID"],
    tourney_results["LTeamID"]
)

tourney_results["MarginSigned"] = np.where(
    tourney_results["Team1"] == tourney_results["WTeamID"],
    tourney_results["WScore"] - tourney_results["LScore"],
    tourney_results["LScore"] - tourney_results["WScore"]
)

df_train = (
    tourney_results
    .merge(team_features, left_on=["Season","Team1"], right_on=["Season","TeamID"])
    .merge(team_features, left_on=["Season","Team2"], right_on=["Season","TeamID"], suffixes=("_1","_2"))
)

feature_cols = [
    "Margin","OffEff","DefEff","eFG",
    "TORate","FTRate","SeedNum","SeedNumSq","MasseyRank"
]

X_cols = [c + "_Diff" for c in feature_cols]

for c in feature_cols:
    df_train[c+"_Diff"] = df_train[c+"_1"] - df_train[c+"_2"]

# =====================================================
# 6. SCALE FEATURES
# =====================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    df_train[X_cols].fillna(0)
)

y_train = df_train["MarginSigned"].values.astype(float)

# =====================================================
# 7. TEAM INDEX
# =====================================================

team_ids = df_train[["Team1","Team2"]].stack().unique()

team_index = {t:i for i,t in enumerate(team_ids)}

t1_idx = df_train.Team1.map(team_index).values
t2_idx = df_train.Team2.map(team_index).values

# =====================================================
# 8. BAYESIAN MODEL (STABLE VERSION)
# =====================================================

with pm.Model() as model:

    # hyperpriors
    s_off = pm.HalfNormal("s_off", 1)
    s_def = pm.HalfNormal("s_def", 1)

    off_raw = pm.Normal("off_raw", 0, 1, shape=len(team_ids))
    def_raw = pm.Normal("def_raw", 0, 1, shape=len(team_ids))

    offense = pm.Deterministic("offense", off_raw * s_off)
    defense = pm.Deterministic("defense", def_raw * s_def)

    beta = pm.Normal("beta", 0, 0.5, shape=len(X_cols))
    intercept = pm.Normal("intercept", 0, 1)

    sigma = pm.HalfNormal("sigma", 5)

    mu = (
        intercept
        + (offense[t1_idx] - defense[t2_idx])
        - (offense[t2_idx] - defense[t1_idx])
        + pm.math.dot(X_train_scaled, beta)
    )

    pm.Normal("obs", mu=mu, sigma=sigma, observed=y_train)

    trace = pm.sample(
        draws=2000,
        tune=3000,
        chains=4,
        target_accept=0.99,
        nuts_sampler="numpyro",
        random_seed=42
    )

# =====================================================
# 9. POSTERIOR EXTRACTION
# =====================================================

post = trace.posterior.stack(sample=("chain","draw"))

draw_indices = np.random.choice(
    range(post.sample.size),
    1000,
    replace=False
)

off_f = post["offense"].values[:,draw_indices]
def_f = post["defense"].values[:,draw_indices]
beta_f = post["beta"].values[:,draw_indices]
int_f = post["intercept"].values[draw_indices]
sig_f = post["sigma"].values[draw_indices]

# =====================================================
# 10. HOLDOUT DATA
# =====================================================

holdout_data = (
    team_features[team_features.Season == HOLDOUT_SEASON]
    .set_index("TeamID")[feature_cols]
    .fillna(0)
)

# =====================================================
# 11. GAME SIMULATOR
# =====================================================

def simulate_game(t1, t2, d_idx):

    idx1 = team_index.get(t1)
    idx2 = team_index.get(t2)

    if idx1 is None or idx2 is None:
        return t1

    diff_df = pd.DataFrame(
        [(holdout_data.loc[t1] - holdout_data.loc[t2]).values],
        columns=X_cols
    )

    x_scaled = scaler.transform(diff_df)[0]

    mu = (
        int_f[d_idx]
        + (off_f[idx1,d_idx] - def_f[idx2,d_idx])
        - (off_f[idx2,d_idx] - def_f[idx1,d_idx])
        + np.dot(x_scaled, beta_f[:,d_idx])
    )

    return t1 if np.random.normal(mu, sig_f[d_idx]) > 0 else t2


# =====================================================
# 12. PRINTABLE BRACKET SIMULATION
# =====================================================

ROUND_NAMES = {
    "R1": "Round of 64",
    "R2": "Round of 32",
    "R3": "Sweet 16",
    "R4": "Elite 8",
    "R5": "Final Four",
    "R6": "Championship"
}


def resolve_slot(slot, season, d_idx, slots_df, seed_map, winners):

    # If this is a seed, return the team
    if slot in seed_map:
        return seed_map[slot]

    # If we already computed this winner, return it
    if slot in winners:
        return winners[slot]

    row = slots_df[slots_df.Slot == slot]

    # If slot doesn't exist (play-in edge cases), stop recursion
    if row.empty:
        return None

    strong = row.StrongSeed.values[0]
    weak = row.WeakSeed.values[0]

    t1 = resolve_slot(strong, season, d_idx, slots_df, seed_map, winners)
    t2 = resolve_slot(weak, season, d_idx, slots_df, seed_map, winners)

    if t1 is None or t2 is None:
        return None

    winner = simulate_game(t1, t2, d_idx)

    winners[slot] = winner

    return winner


def print_bracket(season, draw_index=0):

    print("\n" + "="*50)
    print(f"SIMULATED {season} TOURNAMENT BRACKET")
    print("="*50)

    season_slots = slots[slots.Season == season]
    tourney_slots = season_slots[season_slots.Slot.str.startswith("R")]

    season_seeds = seeds[seeds.Season == season].copy()

    # remove play-in suffixes like "a" and "b"
    season_seeds["SeedBase"] = season_seeds["Seed"].str.replace(r"[ab]$", "", regex=True)

    seed_map = (
        season_seeds
        .groupby("SeedBase")["TeamID"]
        .first()
        .to_dict()
    )

    winners = {}

    # resolve entire bracket
    resolve_slot("R6CH", season, draw_index, tourney_slots, seed_map, winners)

    # print by round
    for r in ["R1","R2","R3","R4","R5","R6"]:

        round_games = tourney_slots[tourney_slots.Slot.str.startswith(r)]

        print("\n" + "-"*40)
        print(ROUND_NAMES[r])
        print("-"*40)

        for _,row in round_games.iterrows():

            strong = row.StrongSeed
            weak = row.WeakSeed

            t1 = resolve_slot(strong, season, draw_index, tourney_slots, seed_map, winners)
            t2 = resolve_slot(weak, season, draw_index, tourney_slots, seed_map, winners)

            winner = winners.get(row.Slot)

            print(
                f"{team_lookup.get(t1,t1)}  vs  "
                f"{team_lookup.get(t2,t2)}   ->   "
                f"{team_lookup.get(winner,winner)}"
            )

def simulate_many_brackets(season, n_sims=5000):

    season_slots = slots[slots.Season == season]
    tourney_slots = season_slots[season_slots.Slot.str.startswith("R")]

    season_seeds = seeds[seeds.Season == season].copy()
    season_seeds["SeedBase"] = season_seeds["Seed"].str.replace(r"[ab]$", "", regex=True)

    seed_map = (
        season_seeds
        .groupby("SeedBase")["TeamID"]
        .first()
        .to_dict()
    )

    win_counts = defaultdict(Counter)

    for sim in range(n_sims):

        d_idx = np.random.randint(0, off_f.shape[1])

        winners = {}

        def resolve(slot):

            if slot in seed_map:
                return seed_map[slot]

            row = tourney_slots[tourney_slots.Slot == slot]

            strong = row.StrongSeed.values[0]
            weak = row.WeakSeed.values[0]

            t1 = resolve(strong)
            t2 = resolve(weak)

            winner = simulate_game(t1, t2, d_idx)

            winners[slot] = winner
            win_counts[slot][winner] += 1

            return winner

        resolve("R6CH")

    return win_counts

def print_consensus_bracket(season, win_counts, n_sims):

    season_slots = slots[slots.Season == season]
    tourney_slots = season_slots[season_slots.Slot.str.startswith("R")]

    season_seeds = seeds[seeds.Season == season].copy()
    season_seeds["SeedBase"] = season_seeds["Seed"].str.replace(r"[ab]$", "", regex=True)

    seed_map = (
        season_seeds
        .groupby("SeedBase")["TeamID"]
        .first()
        .to_dict()
    )

    print("\n" + "="*50)
    print(f"CONSENSUS BRACKET ({n_sims} simulations)")
    print("="*50)

    # helper to resolve teams feeding into a slot
    def resolve_team(slot):

        if slot in seed_map:
            return seed_map[slot]

        counts = win_counts.get(slot)

        if counts:
            return counts.most_common(1)[0][0]

        row = tourney_slots[tourney_slots.Slot == slot]

        if row.empty:
            return None

        strong = row.StrongSeed.values[0]
        weak = row.WeakSeed.values[0]

        return resolve_team(strong)

    for r in ["R1","R2","R3","R4","R5","R6"]:

        print("\n" + "-"*40)
        print(ROUND_NAMES[r])
        print("-"*40)

        round_games = tourney_slots[tourney_slots.Slot.str.startswith(r)]

        for _, row in round_games.iterrows():

            strong = row.StrongSeed
            weak = row.WeakSeed

            t1 = resolve_team(strong)
            t2 = resolve_team(weak)

            counts = win_counts[row.Slot]

            if not counts:
                continue

            winner, wins = counts.most_common(1)[0]
            prob = wins / n_sims

            print(
                f"{team_lookup.get(t1,t1)} vs "
                f"{team_lookup.get(t2,t2)} "
                f"-> {team_lookup.get(winner,winner)} ({prob:.1%})"
            )

# =====================================================
# 13. EXECUTION
# =====================================================

# print_bracket(HOLDOUT_SEASON, draw_index=0)

N_SIMS = 5000

win_counts = simulate_many_brackets(HOLDOUT_SEASON, N_SIMS)

print_consensus_bracket(HOLDOUT_SEASON, win_counts, N_SIMS)