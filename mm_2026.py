import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
import pymc as pm
import arviz as az

DATA_PATH = "data/"
HOLDOUT_SEASON = 2019   # Change this to test different years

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

# Add nonlinear seed
seeds["SeedNumSq"] = seeds["SeedNum"] ** 2

# =====================================================
# 3. PROCESS MASSEY RATINGS
# =====================================================

massey = massey.sort_values("RankingDayNum")
massey = massey.groupby(["Season","TeamID","SystemName"]).tail(1)
massey = massey.groupby(["Season","TeamID"])["OrdinalRank"].mean().reset_index()
massey.rename(columns={"OrdinalRank":"MasseyRank"}, inplace=True)

# =====================================================
# 4. BUILD TEAM FEATURES (IMPROVED)
# =====================================================

def build_team_features(df):

    winners = df.copy()
    losers = df.copy()

    winners = winners.rename(columns={
        "WTeamID":"TeamID",
        "WScore":"PtsFor",
        "LScore":"PtsAgainst",
        "WFGA":"FGA","WFGM":"FGM",
        "WFGA3":"FGA3","WFGM3":"FGM3",
        "WFTA":"FTA","WTO":"TO",
        "WOR":"OR","WDR":"DR"
    })

    losers = losers.rename(columns={
        "LTeamID":"TeamID",
        "LScore":"PtsFor",
        "WScore":"PtsAgainst",
        "LFGA":"FGA","LFGM":"FGM",
        "LFGA3":"FGA3","LFGM3":"FGM3",
        "LFTA":"FTA","LTO":"TO",
        "LOR":"OR","LDR":"DR"
    })

    winners = winners[["Season","DayNum","TeamID","PtsFor","PtsAgainst",
                       "FGA","FGM","FGA3","FGM3","FTA","TO","OR","DR"]]

    losers = losers[["Season","DayNum","TeamID","PtsFor","PtsAgainst",
                      "FGA","FGM","FGA3","FGM3","FTA","TO","OR","DR"]]

    all_games = pd.concat([winners, losers], ignore_index=True)

    # Possession approximation
    all_games["Poss"] = (
        all_games["FGA"]
        - all_games["OR"]
        + all_games["TO"]
        + 0.475 * all_games["FTA"]
    )

    # Recent form (last 10 games)
    all_games = all_games.sort_values(["Season","TeamID","DayNum"])
    all_games["GameNum"] = all_games.groupby(
        ["Season","TeamID"]
    ).cumcount()

    recent = all_games.groupby(["Season","TeamID"]).tail(10)

    season_stats = all_games.groupby(
        ["Season","TeamID"]
    ).sum(numeric_only=True).reset_index()

    recent_stats = recent.groupby(
        ["Season","TeamID"]
    ).mean(numeric_only=True).reset_index()

    stats = season_stats.merge(
        recent_stats[["Season","TeamID","PtsFor","PtsAgainst"]],
        on=["Season","TeamID"],
        suffixes=("","_Recent")
    )

    games = all_games.groupby(
        ["Season","TeamID"]
    ).size().reset_index(name="Games")

    stats = stats.merge(games, on=["Season","TeamID"])

    # Efficiency
    stats["OffEff"] = stats["PtsFor"] / stats["Poss"]
    stats["DefEff"] = stats["PtsAgainst"] / stats["Poss"]
    stats["Margin"] = (stats["PtsFor"] - stats["PtsAgainst"]) / stats["Games"]
    stats["eFG"] = (stats["FGM"] + 0.5*stats["FGM3"]) / stats["FGA"]
    stats["TORate"] = stats["TO"] / stats["Poss"]
    stats["FTRate"] = stats["FTA"] / stats["FGA"]
    stats["RecentMargin"] = (
        stats["PtsFor_Recent"] - stats["PtsAgainst_Recent"]
    )

    return stats[[
        "Season","TeamID",
        "Margin","OffEff","DefEff",
        "eFG","TORate","FTRate",
        "RecentMargin"
    ]]

team_features = build_team_features(regular)

# Merge seeds and massey
team_features = team_features.merge(
    seeds[["Season","TeamID","SeedNum","SeedNumSq"]],
    on=["Season","TeamID"], how="left"
)

team_features = team_features.merge(
    massey, on=["Season","TeamID"], how="left"
)

# =====================================================
# 5. BUILD TOURNAMENT MATCHUPS
# =====================================================

tourney["Team1"] = np.minimum(tourney["WTeamID"], tourney["LTeamID"])
tourney["Team2"] = np.maximum(tourney["WTeamID"], tourney["LTeamID"])
tourney["Outcome"] = (
    tourney["WTeamID"] == tourney["Team1"]
).astype(int)

df = tourney[["Season","Team1","Team2","Outcome"]]

df = df.merge(team_features,
              left_on=["Season","Team1"],
              right_on=["Season","TeamID"],
              how="left")

df = df.merge(team_features,
              left_on=["Season","Team2"],
              right_on=["Season","TeamID"],
              how="left",
              suffixes=("_1","_2"))

feature_cols = [
    "Margin","OffEff","DefEff",
    "eFG","TORate","FTRate",
    "RecentMargin","SeedNum",
    "SeedNumSq","MasseyRank"
]

for col in feature_cols:
    df[col+"_Diff"] = df[col+"_1"] - df[col+"_2"]

# Interaction terms
df["Seed_Massey_Interact"] = (
    df["SeedNum_Diff"] * df["MasseyRank_Diff"]
)

df["OffDef_Interact"] = (
    df["OffEff_Diff"] * df["DefEff_Diff"]
)

X_cols = [c for c in df.columns if c.endswith("_Diff")] + [
    "Seed_Massey_Interact","OffDef_Interact"
]

X = df[X_cols].fillna(0)
y = df["Outcome"]

# =====================================================
# 6. SEASON HOLDOUT SPLIT
# =====================================================

train = df[df["Season"] < HOLDOUT_SEASON]
test  = df[df["Season"] == HOLDOUT_SEASON]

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

freq_probs = freq_model.predict_proba(X_test_scaled)[:,1]

print("\nFrequentist Holdout Results")
print("Log Loss:", log_loss(y_test, freq_probs))
print("Brier:", brier_score_loss(y_test, freq_probs))
print("AUC:", roc_auc_score(y_test, freq_probs))

# =====================================================
# 8. BAYESIAN MODEL
# =====================================================

with pm.Model() as bayes_model:

    beta = pm.Normal("beta", 0, 1, shape=X_train_scaled.shape[1])
    intercept = pm.Normal("intercept", 0, 1)

    logit_p = intercept + pm.math.dot(X_train_scaled, beta)
    p = pm.math.sigmoid(logit_p)

    outcome = pm.Bernoulli("outcome", p=p, observed=y_train)

    trace = pm.sample(2000, tune=2000,
                      target_accept=0.9,
                      return_inferencedata=True)

print("\nBayesian Summary")
print(az.summary(trace, var_names=["intercept","beta"]))
print("Rhat:", az.rhat(trace))

# Posterior predictive on test
beta_mean = trace.posterior["beta"].mean(dim=("chain","draw")).values
intercept_mean = trace.posterior["intercept"].mean().values

logits = intercept_mean + np.dot(X_test_scaled, beta_mean)
bayes_probs = 1/(1+np.exp(-logits))

print("\nBayesian Holdout Results")
print("Log Loss:", log_loss(y_test, bayes_probs))
print("Brier:", brier_score_loss(y_test, bayes_probs))
print("AUC:", roc_auc_score(y_test, bayes_probs))