"""
Week 8 Final Project — Regression Analysis
Carlos Martinez | CIS 621 | Park University

Model: log(SHIPMT_VALUE) ~ log(SHIPMT_WGHT) + log(SHIPMT_DIST_GC)
                          + C(mode_group) + C(sctg_top10)
                          + hazmat + export + temp_cntl

Mode groups (per CFS PUF Data Users Guide, Appendix A-4):
  Truck (baseline) = codes 3, 4, 5
  Rail             = 6
  Air              = 11
  Parcel           = 14 (Parcel, USPS, or courier)
  Intermodal       = 15 (Truck and rail)
  Other            = 7, 8, 9, 10, 101 (water), 12 (pipeline),
                     13, 16, 17, 18, 19, 20 (other multimodal/other), 0, 2 (suppressed)
SCTG: top 10 commodities by row count + Other
"""

import os, time, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor

DATA = os.environ.get("CFS_DATA", "data/cfs_2017_puf.csv")
OUT  = os.environ.get("CFS_OUT", "output")
os.makedirs(OUT, exist_ok=True)

# ---------------- Load --------------------
print("=== Loading CFS PUF ===")
t0 = time.time()
df = pd.read_csv(
    DATA,
    usecols=["MODE","SCTG","SHIPMT_VALUE","SHIPMT_WGHT","SHIPMT_DIST_GC",
             "TEMP_CNTL_YN","EXPORT_YN","HAZMAT","WGT_FACTOR"],
    dtype={"MODE":"int16","SCTG":"object",
           "TEMP_CNTL_YN":"category","EXPORT_YN":"category","HAZMAT":"category"},
)
print(f"Loaded {len(df):,} rows in {time.time()-t0:.1f}s")

# ---------------- Clean -------------------
print("\n=== Cleaning ===")
n0 = len(df)
df = df[(df.SHIPMT_VALUE>0) & (df.SHIPMT_WGHT>0) & (df.SHIPMT_DIST_GC>0)].copy()
print(f"Dropped {n0-len(df):,} rows with non-positive value/weight/distance")

# ---------------- Recodes -----------------
def mode_group(m):
    if m in (3,4,5): return "Truck"
    if m == 6:       return "Rail"
    if m == 11:      return "Air"
    if m == 14:      return "Parcel"      # USPS, parcel, courier
    if m == 15:      return "Intermodal"  # Truck and rail
    return "Other"                        # water, pipeline, other multimodal, suppressed
df["mode_group"] = df["MODE"].map(mode_group).astype("category")
df["mode_group"] = df["mode_group"].cat.set_categories(
    ["Truck","Rail","Air","Parcel","Intermodal","Other"], ordered=False)
print("\nMode group counts:")
print(df["mode_group"].value_counts())

top10 = df["SCTG"].value_counts().head(10).index.tolist()
df["sctg_top10"] = np.where(df["SCTG"].isin(top10), df["SCTG"], "Other")
df["sctg_top10"] = df["sctg_top10"].astype("category")
print(f"\nTop-10 SCTG: {top10}")

df["hazmat"]   = (df["HAZMAT"].isin(["H","P"])).astype("int8")
df["export"]   = (df["EXPORT_YN"]=="Y").astype("int8")
df["temp_cntl"] = (df["TEMP_CNTL_YN"]=="Y").astype("int8")

# ---------------- Logs --------------------
df["lvalue"] = np.log(df["SHIPMT_VALUE"])
df["lwght"]  = np.log(df["SHIPMT_WGHT"])
df["ldist"]  = np.log(df["SHIPMT_DIST_GC"])

# ---------------- Descriptives ------------
print("\n=== Descriptive Statistics ===")
desc = df[["SHIPMT_VALUE","SHIPMT_WGHT","SHIPMT_DIST_GC"]].describe(
    percentiles=[.1,.25,.5,.75,.9]).round(2)
print(desc.to_string())
desc.to_csv(os.path.join(OUT,"descriptive_stats.csv"))

mode_means = df.groupby("mode_group", observed=True).agg(
    n=("SHIPMT_VALUE","size"),
    mean_value=("SHIPMT_VALUE","mean"),
    median_value=("SHIPMT_VALUE","median"),
    mean_wght=("SHIPMT_WGHT","mean"),
    mean_dist=("SHIPMT_DIST_GC","mean"),
).round(2)
print("\nBy mode group:")
print(mode_means.to_string())
mode_means.to_csv(os.path.join(OUT,"mode_group_summary.csv"))

# ---------------- Distribution charts -----
print("\n=== Distribution charts ===")
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col, title in zip(
    axes[0],
    ["SHIPMT_VALUE","SHIPMT_WGHT","SHIPMT_DIST_GC"],
    ["Shipment Value ($)","Shipment Weight (lb)","Shipment Distance (mi)"]):
    samp = df[col].sample(min(500_000, len(df)), random_state=1)
    ax.hist(samp, bins=80)
    ax.set_title(f"Raw: {title}")
    ax.set_yscale("log")
for ax, col, title in zip(
    axes[1],
    ["lvalue","lwght","ldist"],
    ["log(Value)","log(Weight)","log(Distance)"]):
    samp = df[col].sample(min(500_000, len(df)), random_state=1)
    ax.hist(samp, bins=80)
    ax.set_title(f"Log: {title}")
plt.tight_layout()
plt.savefig(os.path.join(OUT,"fig_distributions.png"), dpi=120)
plt.close()
print("Saved fig_distributions.png")

# ---------------- Correlation -------------
print("\n=== Correlation matrix (Pearson on logs) ===")
corr = df[["lvalue","lwght","ldist"]].corr().round(3)
print(corr.to_string())
corr.to_csv(os.path.join(OUT,"correlation_matrix.csv"))

# ---------------- OLS ---------------------
print("\n=== Fitting OLS ===")
t0 = time.time()
formula = ("lvalue ~ lwght + ldist + C(mode_group, Treatment('Truck'))"
           " + C(sctg_top10, Treatment('Other'))"
           " + hazmat + export + temp_cntl")
model = smf.ols(formula, data=df).fit()
print(f"Fit in {time.time()-t0:.1f}s")
print(model.summary())

with open(os.path.join(OUT,"ols_summary.txt"),"w") as f:
    f.write(str(model.summary()))

# Coefficient table with 95% CI
ci = model.conf_int(0.05)
ci.columns = ["ci_low","ci_high"]
coefs = pd.DataFrame({
    "coef": model.params,
    "std_err": model.bse,
    "t": model.tvalues,
    "p": model.pvalues,
}).join(ci).round(4)
coefs.to_csv(os.path.join(OUT,"coefficients.csv"))
print("\nCoefficients with 95% CI saved.")

# Cohen's f^2
f2 = model.rsquared / (1 - model.rsquared)
print(f"\nR^2       = {model.rsquared:.4f}")
print(f"Adj R^2   = {model.rsquared_adj:.4f}")
print(f"Cohen's f^2 = {f2:.4f}  (>= 0.35 = large effect)")
print(f"F          = {model.fvalue:.2f} on df_model={int(model.df_model)}, "
      f"df_resid={int(model.df_resid):,}")
print(f"N          = {int(model.nobs):,}")

# ---------------- Diagnostics -------------
print("\n=== Diagnostic plots ===")
samp_idx = np.random.RandomState(1).choice(len(df), 50_000, replace=False)
fitted = model.fittedvalues.iloc[samp_idx]
resid  = model.resid.iloc[samp_idx]
actual = df["lvalue"].iloc[samp_idx]

fig, axes = plt.subplots(2, 2, figsize=(13, 11))
axes[0,0].scatter(fitted, resid, s=2, alpha=0.2)
axes[0,0].axhline(0, color="red", linewidth=1)
axes[0,0].set_xlabel("Fitted log(Value)"); axes[0,0].set_ylabel("Residual")
axes[0,0].set_title("Residuals vs Fitted (50k sample)")

sm.qqplot(resid, line="45", ax=axes[0,1])
axes[0,1].set_title("Q-Q Plot of Residuals (50k sample)")

axes[1,0].scatter(actual, fitted, s=2, alpha=0.2)
mn, mx = actual.min(), actual.max()
axes[1,0].plot([mn,mx],[mn,mx], color="red", linewidth=1)
axes[1,0].set_xlabel("Actual log(Value)"); axes[1,0].set_ylabel("Predicted log(Value)")
axes[1,0].set_title("Predicted vs Actual (50k sample)")

axes[1,1].hist(resid, bins=60)
axes[1,1].set_title("Residual distribution (50k sample)")
plt.tight_layout()
plt.savefig(os.path.join(OUT,"fig_diagnostics.png"), dpi=120)
plt.close()
print("Saved fig_diagnostics.png")

# Coefficient forest plot for the mode dummies
mode_rows = coefs.index[coefs.index.str.contains("mode_group")]
mode_table = coefs.loc[mode_rows].copy()
mode_table.index = mode_table.index.str.extract(r"\[T\.(.+)\]")[0].values

plt.figure(figsize=(8,5))
y = np.arange(len(mode_table))
plt.errorbar(mode_table["coef"], y,
             xerr=[mode_table["coef"]-mode_table["ci_low"],
                   mode_table["ci_high"]-mode_table["coef"]],
             fmt="o", capsize=4)
plt.axvline(0, color="red", linewidth=1, linestyle="--")
plt.yticks(y, mode_table.index)
plt.xlabel("Coefficient on log(Value), relative to Truck baseline")
plt.title("Mode effect on shipment value, controlling for weight, distance, commodity")
plt.tight_layout()
plt.savefig(os.path.join(OUT,"fig_mode_coefficients.png"), dpi=120)
plt.close()
print("Saved fig_mode_coefficients.png")

# VIF on continuous predictors only (categoricals expand to many cols)
print("\n=== VIF on continuous predictors ===")
X = df[["lwght","ldist"]].sample(200_000, random_state=1)
X = sm.add_constant(X)
vif = pd.Series({col: variance_inflation_factor(X.values, i)
                 for i, col in enumerate(X.columns)})
print(vif.round(3).to_string())
vif.to_csv(os.path.join(OUT,"vif.csv"))

# Save key stats as json for quick reuse in writeup
stats = {
    "n_obs": int(model.nobs),
    "r2": float(model.rsquared),
    "adj_r2": float(model.rsquared_adj),
    "cohen_f2": float(f2),
    "f_stat": float(model.fvalue),
    "df_model": int(model.df_model),
    "df_resid": int(model.df_resid),
    "log_value_lwght_coef": float(model.params["lwght"]),
    "log_value_ldist_coef": float(model.params["ldist"]),
    "rail_coef": float(model.params.get(
        "C(mode_group, Treatment('Truck'))[T.Rail]", np.nan)),
    "air_coef": float(model.params.get(
        "C(mode_group, Treatment('Truck'))[T.Air]", np.nan)),
    "parcel_coef": float(model.params.get(
        "C(mode_group, Treatment('Truck'))[T.Parcel]", np.nan)),
    "intermodal_coef": float(model.params.get(
        "C(mode_group, Treatment('Truck'))[T.Intermodal]", np.nan)),
    "other_coef": float(model.params.get(
        "C(mode_group, Treatment('Truck'))[T.Other]", np.nan)),
}
with open(os.path.join(OUT,"key_stats.json"),"w") as f:
    json.dump(stats, f, indent=2)
print("\nSaved key_stats.json")
print("\n=== DONE ===")
