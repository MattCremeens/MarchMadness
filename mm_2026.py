import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import pymc as pm
import arviz as az
from collections import defaultdict

DATA_PATH = "data/"

# =====================================================
# 1. LOAD DATA
# =====================================================
regular = pd.read_csv(DATA_PATH + "MRegularSeasonDetailedResults.csv")
tourney = pd.read_csv(DATA_PATH + "MNCAATourneyCompactResults.csv")
seeds = pd.read_csv(DATA_PATH + "MNCAATourneySeeds.csv")
massey = pd.read_csv(DATA_PATH + "MMasseyOrdinals.csv")
teams_df = pd.read_csv(DATA_PATH + "MTeams.csv")

# =====================================================
# 2. SKIP COVID YEARS
# =====================================================
COVID_YEARS = [2020, 2021]
regular = regular[~regular.Season.isin(COVID_YEARS)]
tourney = tourney[~tourney.Season.isin(COVID_YEARS)]
seeds = seeds[~seeds.Season.isin(COVID_YEARS)]
massey = massey[~massey.Season.isin(COVID_YEARS)]

# =====================================================
# 3. AUTO-SELECT HOLDOUT_SEASON
# =====================================================
# Most recent season available in tourney data
HOLDOUT_SEASON = tourney.Season.max()
print(f"Using HOLDOUT_SEASON = {HOLDOUT_SEASON}")

# =====================================================
# 4. CLEAN SEEDS
# =====================================================
seeds["SeedNum"] = seeds["Seed"].str[1:].str.extract(r"(\d+)").astype(int)
seeds["SeedNumSq"] = seeds["SeedNum"] ** 2

# =====================================================
# 5. PROCESS MASSEY RATINGS
# =====================================================
massey = massey.sort_values("RankingDayNum")
massey = massey.groupby(["Season", "TeamID", "SystemName"]).tail(1)
massey = massey.groupby(["Season", "TeamID"])["OrdinalRank"].mean().reset_index()
massey.rename(columns={"OrdinalRank": "MasseyRank"}, inplace=True)


# =====================================================
# 6. BUILD TEAM FEATURES
# =====================================================
def build_team_features(df):
    winners = df.rename(columns={
        "WTeamID": "TeamID", "WScore": "PtsFor", "LScore": "PtsAgainst",
        "WFGA": "FGA", "WFGM": "FGM", "WFGA3": "FGA3", "WFGM3": "FGM3",
        "WFTA": "FTA", "WTO": "TO", "WOR": "OR", "WDR": "DR"
    })[["Season", "DayNum", "TeamID", "PtsFor", "PtsAgainst", "FGA", "FGM",
        "FGA3", "FGM3", "FTA", "TO", "OR", "DR"]]

    losers = df.rename(columns={
        "LTeamID": "TeamID", "LScore": "PtsFor", "WScore": "PtsAgainst",
        "LFGA": "FGA", "LFGM": "FGM", "LFGA3": "FGA3", "LFGM3": "FGM3",
        "LFTA": "FTA", "LTO": "TO", "LOR": "OR", "LDR": "DR"
    })[["Season", "DayNum", "TeamID", "PtsFor", "PtsAgainst", "FGA", "FGM",
        "FGA3", "FGM3", "FTA", "TO", "OR", "DR"]]

    all_games = pd.concat([winners, losers], ignore_index=True)
    all_games["Poss"] = all_games["FGA"] - all_games["OR"] + all_games["TO"] + 0.475 * all_games["FTA"]

    all_games = all_games.sort_values(["Season", "TeamID", "DayNum"])
    all_games["GameNum"] = all_games.groupby(["Season", "TeamID"]).cumcount()
    all_games["Weight"] = np.exp(
        -0.3 * (all_games.groupby(["Season", "TeamID"]).cumcount().max() - all_games["GameNum"]))

    weighted = all_games.groupby(["Season", "TeamID"]).apply(
        lambda g: pd.Series({
            "PtsFor_Recent": np.average(g["PtsFor"], weights=g["Weight"]),
            "PtsAgainst_Recent": np.average(g["PtsAgainst"], weights=g["Weight"])
        })
    ).reset_index()

    season_stats = all_games.groupby(["Season", "TeamID"]).sum(numeric_only=True).reset_index()
    games = all_games.groupby(["Season", "TeamID"]).size().reset_index(name="Games")
    stats = season_stats.merge(weighted, on=["Season", "TeamID"])
    stats = stats.merge(games, on=["Season", "TeamID"])

    stats["OffEff"] = stats["PtsFor"] / stats["Poss"]
    stats["DefEff"] = stats["PtsAgainst"] / stats["Poss"]
    stats["Margin"] = (stats["PtsFor"] - stats["PtsAgainst"]) / stats["Games"]
    stats["eFG"] = (stats["FGM"] + 0.5 * stats["FGM3"]) / stats["FGA"]
    stats["TORate"] = stats["TO"] / stats["Poss"]
    stats["FTRate"] = stats["FTA"] / stats["FGA"]
    stats["RecentMargin"] = stats["PtsFor_Recent"] - stats["PtsAgainst_Recent"]

    opp_stats = all_games[["Season", "TeamID", "PtsFor", "PtsAgainst"]].rename(
        columns={"TeamID": "OpponentID", "PtsFor": "OppPtsFor", "PtsAgainst": "OppPtsAgainst"}
    )
    sos = all_games.merge(opp_stats, left_on=["Season", "TeamID"], right_on=["Season", "OpponentID"])
    sos_score = sos.groupby(["Season", "TeamID"]).apply(lambda g: g["OppPtsAgainst"].mean()).reset_index(
        name="SOSDefEff")
    stats = stats.merge(sos_score, on=["Season", "TeamID"], how="left")
    return stats[[
        "Season", "TeamID", "Margin", "OffEff", "DefEff", "eFG",
        "TORate", "FTRate", "RecentMargin", "SOSDefEff"
    ]]


team_features = build_team_features(regular)

# Merge seeds and massey
team_features = team_features.merge(
    seeds[["Season", "TeamID", "SeedNum", "SeedNumSq"]],
    on=["Season", "TeamID"], how="left"
)
team_features = team_features.merge(
    massey, on=["Season", "TeamID"], how="left"
)

# =====================================================
# 7. BUILD TOURNAMENT DIFFERENCE FEATURES
# =====================================================
tourney["Team1"] = np.minimum(tourney["WTeamID"], tourney["LTeamID"])
tourney["Team2"] = np.maximum(tourney["WTeamID"], tourney["LTeamID"])
tourney["Outcome"] = (tourney["WTeamID"] == tourney["Team1"]).astype(int)

df = tourney[["Season", "Team1", "Team2", "Outcome"]]
df = df.merge(team_features, left_on=["Season", "Team1"], right_on=["Season", "TeamID"], how="left")
df = df.merge(team_features, left_on=["Season", "Team2"], right_on=["Season", "TeamID"], how="left",
              suffixes=("_1", "_2"))

feature_cols = [
    "Margin", "OffEff", "DefEff", "eFG", "TORate", "FTRate",
    "RecentMargin", "SOSDefEff", "SeedNum", "SeedNumSq", "MasseyRank"
]

for col in feature_cols:
    df[col + "_Diff"] = df[col + "_1"] - df[col + "_2"]

X_cols = [c for c in df.columns if c.endswith("_Diff")]
X_train = df[df.Season < HOLDOUT_SEASON][X_cols].fillna(0)
y_train = df[df.Season < HOLDOUT_SEASON]["Outcome"]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# =====================================================
# 8. BAYESIAN MODEL
# =====================================================
with pm.Model() as bayes_model:
    sigma_beta = pm.HalfNormal("sigma_beta", 1)
    beta = pm.Normal("beta", mu=0, sigma=sigma_beta, shape=X_train_scaled.shape[1])
    intercept = pm.Normal("intercept", 0, 1.5)
    logit_p = intercept + pm.math.dot(X_train_scaled, beta)
    p = pm.math.sigmoid(logit_p)
    outcome = pm.Bernoulli("outcome", p=p, observed=y_train)
    trace = pm.sample(3000, tune=3000, target_accept=0.92, return_inferencedata=True)

posterior = trace.posterior
beta_samples = posterior["beta"].stack(sample=("chain", "draw")).values
intercept_samples = posterior["intercept"].stack(sample=("chain", "draw")).values


def matchup_probability(X_row):
    logits = intercept_samples + np.dot(beta_samples.T, X_row)
    probs = 1 / (1 + np.exp(-logits))
    return probs.mean()


# =====================================================
# 9. BRACKET SIMULATION
# =====================================================
ROUND1_TEMPLATE = [(1, 16), (8, 9), (5, 12), (4, 13), (6, 11), (3, 14), (7, 10), (2, 15)]


def build_region_bracket(seeds_df, region):
    region_seeds = seeds_df[seeds_df.Seed.str.startswith(region)].copy()
    region_seeds["SeedNum"] = region_seeds["Seed"].str[1:].str.extract(r"(\d+)").astype(int)
    seed_map = dict(zip(region_seeds.SeedNum, region_seeds.TeamID))
    return [(seed_map[s1], seed_map[s2]) for s1, s2 in ROUND1_TEMPLATE if s1 in seed_map and s2 in seed_map]


def build_feature_diff(t1, t2):
    f1 = team_features[(team_features.Season == HOLDOUT_SEASON) & (team_features.TeamID == t1)][feature_cols]
    f2 = team_features[(team_features.Season == HOLDOUT_SEASON) & (team_features.TeamID == t2)][feature_cols]

    if f1.empty or f2.empty:
        return np.zeros(len(feature_cols))

    diff = f1.values - f2.values
    diff_df = pd.DataFrame(diff, columns=X_cols)
    return scaler.transform(diff_df)[0]


def simulate_game(team1, team2):
    x = build_feature_diff(team1, team2)
    return team1 if np.random.rand() < matchup_probability(x) else team2


def play_round(teams):
    winners = []
    for i in range(0, len(teams), 2):
        winners.append(simulate_game(teams[i], teams[i + 1]))
    return winners


def simulate_region(region_matchups):
    teams = [simulate_game(t1, t2) for t1, t2 in region_matchups]
    while len(teams) > 1:
        teams = play_round(teams)
    return teams[0]


def simulate_tournament(seeds_df):
    regions = ["W", "X", "Y", "Z"]
    region_winners = [simulate_region(build_region_bracket(seeds_df, r)) for r in regions]
    final_four = play_round(region_winners)
    champion = simulate_game(final_four[0], final_four[1])
    return champion


def simulate_many(seeds_df, n=5000):
    champions = []
    for _ in range(n):
        champions.append(simulate_tournament(seeds_df))
    return pd.Series(champions).value_counts(normalize=True)


# =====================================================
# 10. RUN SIMULATIONS
# =====================================================
champ_probs = simulate_many(seeds[seeds.Season == HOLDOUT_SEASON], n=5000)
team_lookup = teams_df.set_index("TeamID")["TeamName"].to_dict()
champ_probs_named = {team_lookup.get(tid, tid): prob for tid, prob in champ_probs.items()}

print("\nChampionship probabilities:")
for team, prob in sorted(champ_probs_named.items(), key=lambda x: -x[1]):
    print(f"{team}: {prob:.2%}")