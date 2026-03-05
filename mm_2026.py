import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
import pymc as pm
import arviz as az
import matplotlib.pyplot as plt

DATA_PATH = "data/"
HOLDOUT_SEASON = 2019  # Change for different holdout

# =====================================================
# 1. LOAD DATA
# =====================================================

regular = pd.read_csv(DATA_PATH + "MRegularSeasonDetailedResults.csv")
tourney = pd.read_csv(DATA_PATH + "MNCAATourneyCompactResults.csv")
seeds = pd.read_csv(DATA_PATH + "MNCAATourneySeeds.csv")
massey = pd.read_csv(DATA_PATH + "MMasseyOrdinals.csv")
teams = pd.read_csv(DATA_PATH + "MTeams.csv")

# =====================================================
# 2. CLEAN SEEDS
# =====================================================

seeds["SeedNum"] = seeds["Seed"].str.extract(r"(\d+)").astype(int)
seeds["SeedNumSq"] = seeds["SeedNum"] ** 2

# =====================================================
# 3. PROCESS MASSEY RATINGS
# =====================================================

massey = massey.sort_values("RankingDayNum")
massey = massey.groupby(["Season", "TeamID", "SystemName"]).tail(1)
massey = massey.groupby(["Season", "TeamID"])["OrdinalRank"].mean().reset_index()
massey.rename(columns={"OrdinalRank": "MasseyRank"}, inplace=True)


# =====================================================
# 4. BUILD TEAM FEATURES (WITH SOS & WEIGHTED RECENT FORM)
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

    # Possessions
    all_games["Poss"] = all_games["FGA"] - all_games["OR"] + all_games["TO"] + 0.475 * all_games["FTA"]

    # Weighted recent stats (last 10 games, exponential decay)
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

    # Season aggregates
    season_stats = all_games.groupby(["Season", "TeamID"]).sum(numeric_only=True).reset_index()
    games = all_games.groupby(["Season", "TeamID"]).size().reset_index(name="Games")

    stats = season_stats.merge(weighted, on=["Season", "TeamID"])
    stats = stats.merge(games, on=["Season", "TeamID"])

    # Efficiency metrics
    stats["OffEff"] = stats["PtsFor"] / stats["Poss"]
    stats["DefEff"] = stats["PtsAgainst"] / stats["Poss"]
    stats["Margin"] = (stats["PtsFor"] - stats["PtsAgainst"]) / stats["Games"]
    stats["eFG"] = (stats["FGM"] + 0.5 * stats["FGM3"]) / stats["FGA"]
    stats["TORate"] = stats["TO"] / stats["Poss"]
    stats["FTRate"] = stats["FTA"] / stats["FGA"]
    stats["RecentMargin"] = stats["PtsFor_Recent"] - stats["PtsAgainst_Recent"]

    # Strength-of-schedule (SOS) adjustment
    opp_stats = all_games[["Season", "TeamID", "PtsFor", "PtsAgainst"]].rename(
        columns={"TeamID": "OpponentID", "PtsFor": "OppPtsFor", "PtsAgainst": "OppPtsAgainst"}
    )
    sos = all_games.merge(opp_stats, left_on=["Season", "TeamID"], right_on=["Season", "OpponentID"])
    sos_score = sos.groupby(["Season", "TeamID"]).apply(
        lambda g: g["OppPtsAgainst"].mean()
    ).reset_index(name="SOSDefEff")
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
# 5. BUILD TOURNAMENT MATCHUPS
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

# Additional interaction terms
df["Seed_Massey_Interact"] = df["SeedNum_Diff"] * df["MasseyRank_Diff"]
df["OffDef_Interact"] = df["OffEff_Diff"] * df["DefEff_Diff"]
df["eFG_Interact"] = df["eFG_Diff"] * df["eFG_Diff"]
df["TORate_Interact"] = df["TORate_Diff"] * df["DefEff_Diff"]

X_cols = [c for c in df.columns if c.endswith("_Diff")] + [
    "Seed_Massey_Interact", "OffDef_Interact", "eFG_Interact", "TORate_Interact"
]

X = df[X_cols].fillna(0)
y = df["Outcome"]

# =====================================================
# 6. SEASON HOLDOUT SPLIT
# =====================================================

train = df[df["Season"] < HOLDOUT_SEASON]
test = df[df["Season"] == HOLDOUT_SEASON]

X_train = train[X_cols].fillna(0)
y_train = train["Outcome"]
X_test = test[X_cols].fillna(0)
y_test = test["Outcome"]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================================================
# 7. FREQUENTIST MODEL
# =====================================================

freq_model = LogisticRegression(max_iter=3000)
freq_model.fit(X_train_scaled, y_train)
freq_probs = freq_model.predict_proba(X_test_scaled)[:, 1]

print("\nFrequentist Holdout Results")
print("Log Loss:", log_loss(y_test, freq_probs))
print("Brier:", brier_score_loss(y_test, freq_probs))
print("AUC:", roc_auc_score(y_test, freq_probs))

# Calibration plot
prob_true, prob_pred = calibration_curve(y_test, freq_probs, n_bins=10)
plt.plot(prob_pred, prob_true, marker='o', label="Frequentist")
plt.plot([0, 1], [0, 1], '--', color='gray')
plt.xlabel("Predicted Probability")
plt.ylabel("Observed Frequency")
plt.title("Frequentist Calibration Curve")
plt.legend()
plt.show()

# =====================================================
# 8. BAYESIAN MODEL
# =====================================================

with pm.Model() as bayes_model:
    beta = pm.Normal("beta", 0, 1, shape=X_train_scaled.shape[1])
    intercept = pm.Normal("intercept", 0, 1)
    logit_p = intercept + pm.math.dot(X_train_scaled, beta)
    p = pm.math.sigmoid(logit_p)
    outcome = pm.Bernoulli("outcome", p=p, observed=y_train)
    trace = pm.sample(2000, tune=2000, target_accept=0.9, return_inferencedata=True)

print("\nBayesian Summary")
print(az.summary(trace, var_names=["intercept", "beta"]))
print("Rhat:", az.rhat(trace))

# Posterior predictive on test
beta_mean = trace.posterior["beta"].mean(dim=("chain", "draw")).values
intercept_mean = trace.posterior["intercept"].mean().values
logits = intercept_mean + np.dot(X_test_scaled, beta_mean)
bayes_probs = 1 / (1 + np.exp(-logits))

print("\nBayesian Holdout Results")
print("Log Loss:", log_loss(y_test, bayes_probs))
print("Brier:", brier_score_loss(y_test, bayes_probs))
print("AUC:", roc_auc_score(y_test, bayes_probs))

# Bayesian calibration plot
prob_true, prob_pred = calibration_curve(y_test, bayes_probs, n_bins=10)
plt.plot(prob_pred, prob_true, marker='o', label="Bayesian")
plt.plot([0, 1], [0, 1], '--', color='gray')
plt.xlabel("Predicted Probability")
plt.ylabel("Observed Frequency")
plt.title("Bayesian Calibration Curve")
plt.legend()
plt.show()


# =====================================================
# 9. SIMULATE FULL BRACKET FOR ESPN-STYLE SCORING
# =====================================================

def simulate_bracket(season, n_sim=1000):
    # Get teams in tournament
    season_teams = tourney[tourney["Season"] == season]["WTeamID"].append(
        tourney[tourney["Season"] == season]["LTeamID"]
    ).unique()

    probs_matrix = pd.DataFrame(index=season_teams, columns=season_teams, dtype=float)

    for t1 in season_teams:
        for t2 in season_teams:
            if t1 == t2:
                probs_matrix.loc[t1, t2] = np.nan
            else:
                f1 = team_features[team_features["Season"] == season][team_features["TeamID"] == t1][
                    feature_cols].values
                f2 = team_features[team_features["Season"] == season][team_features["TeamID"] == t2][
                    feature_cols].values
                if len(f1) == 0 or len(f2) == 0:
                    probs_matrix.loc[t1, t2] = 0.5
                else:
                    diff = f1 - f2
                    diff_scaled = scaler.transform(diff)
                    logits = intercept_mean + np.dot(diff_scaled, beta_mean)
                    probs_matrix.loc[t1, t2] = 1 / (1 + np.exp(-logits))[0]
    return probs_matrix

# Example usage:
# bracket_probs = simulate_bracket(2019, n_sim=1000)



import itertools
from collections import defaultdict

# =====================================================
# 9. SIMULATE TOURNAMENTS AND EXPECTED POINTS
# =====================================================

ROUND_POINTS = {1: 1, 2: 2, 3: 4, 4: 8, 5: 16, 6: 32}


def build_matchup_tree(season_df):
    """
    Builds matchup structure from dataframe that already contains:
    Team1, Team2, BayesProb / FreqProb
    """

    matchups = season_df.copy()

    # Choose probability column
    if "BayesProb" in matchups.columns:
        matchups["Prob1"] = matchups["BayesProb"]
    else:
        matchups["Prob1"] = matchups["FreqProb"]

    round_dict = defaultdict(list)

    for r in range(1, 7):
        round_dict[r] = []

    for _, row in matchups.iterrows():
        round_dict[1].append((row["Team1"], row["Team2"], row["Prob1"]))

    return round_dict


# =====================================================
# SIMULATION FUNCTIONS
# =====================================================

def get_matchup_prob(season_df, t1, t2):
    """
    Safely get probability of team1 beating team2.
    Handles reversed matchups.
    """

    row = season_df[
        ((season_df.Team1 == t1) & (season_df.Team2 == t2)) |
        ((season_df.Team1 == t2) & (season_df.Team2 == t1))
    ]

    if len(row) == 0:
        return 0.5

    prob = row["BayesProb"].values[0]

    # If teams reversed flip probability
    if row.iloc[0]["Team1"] == t2:
        prob = 1 - prob

    return prob


def simulate_round(matchups):
    winners = []

    for t1, t2, p1 in matchups:
        if np.random.rand() < p1:
            winners.append(t1)
        else:
            winners.append(t2)

    return winners


def simulate_tournament(season_df, rounds=6):
    """
    Simulates one tournament run.
    Returns dict of team -> points.
    """

    team_points = defaultdict(int)

    current_teams = list(
        set(season_df["Team1"]).union(set(season_df["Team2"]))
    )

    np.random.shuffle(current_teams)

    for r in range(1, rounds + 1):

        matchups = []

        for i in range(0, len(current_teams), 2):

            if i + 1 >= len(current_teams):
                continue

            t1 = current_teams[i]
            t2 = current_teams[i + 1]

            prob1 = get_matchup_prob(season_df, t1, t2)

            matchups.append((t1, t2, prob1))

        winners = simulate_round(matchups)

        for w in winners:
            team_points[w] += ROUND_POINTS[r]

        current_teams = winners

        if len(current_teams) <= 1:
            break

    return team_points


# =====================================================
# RUN MANY SIMULATIONS
# =====================================================

def simulate_many(season_df, n_sims=5000):

    all_points = defaultdict(list)

    for i in range(n_sims):

        sim_points = simulate_tournament(season_df)

        for team, pts in sim_points.items():
            all_points[team].append(pts)

    expected_points = {
        team: np.mean(points)
        for team, points in all_points.items()
    }

    return expected_points


# =====================================================
# TEAM NAME LOOKUP
# =====================================================

team_lookup = teams.set_index("TeamID")["TeamName"].to_dict()


# =====================================================
# PREPARE HOLDOUT DATA
# =====================================================

holdout_df = df[df["Season"] == HOLDOUT_SEASON].copy()

holdout_df["BayesProb"] = bayes_probs
holdout_df["FreqProb"] = freq_probs


# =====================================================
# RUN SIMULATIONS
# =====================================================

expected_points = simulate_many(holdout_df, n_sims=5000)


expected_points_named = {
    team_lookup.get(tid, tid): pts
    for tid, pts in expected_points.items()
}

expected_points_df = pd.DataFrame(
    list(expected_points_named.items()),
    columns=["Team", "ExpectedPoints"]
).sort_values("ExpectedPoints", ascending=False)


print("\nExpected ESPN-style points (top 10 teams):")
print(expected_points_df.head(10))


# =====================================================
# IDENTIFY VALUABLE UPSETS
# =====================================================

holdout_df["SeedDiff"] = holdout_df["SeedNum_1"] - holdout_df["SeedNum_2"]

holdout_df["UpsetFlag"] = holdout_df["SeedDiff"] < 0

holdout_df["UpsetValue"] = holdout_df["BayesProb"] * holdout_df["SeedDiff"].abs()

top_upsets = holdout_df.sort_values(
    "UpsetValue", ascending=False
).head(10)


print("\nTop 10 upset picks based on probability-weighted points:")

for _, row in top_upsets.iterrows():

    t1 = team_lookup.get(row["Team1"], row["Team1"])
    t2 = team_lookup.get(row["Team2"], row["Team2"])

    print(
        f"{t1} vs {t2} | "
        f"Prob({t1} wins)={row['BayesProb']:.2%} | "
        f"Seed diff={row['SeedDiff']}"
    )