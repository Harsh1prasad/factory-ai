import pandas as pd
import numpy as np

# ===============================
# 1. LOAD DATA
# ===============================
file_path = "data/train_FD001.txt"
cols = ["engine_id", "cycle"] + [f"s{i}" for i in range(1, 22)]

df = pd.read_csv(file_path, sep=" ", header=None, names=cols)
df = df.dropna(axis=1)
df = df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)

# ===============================
# 2. CREATE LABELS ON RAW DATA
# ===============================
df["max_cycle"] = df.groupby("engine_id")["cycle"].transform("max")
df["RUL"] = df["max_cycle"] - df["cycle"]

# 50-cycle prediction window
# Define failure as bottom 20% of RUL (relative threshold)
rul_threshold = df["RUL"].quantile(0.2)
df["failure_24h"] = (df["RUL"] <= rul_threshold).astype(int)


print("LABELS BEFORE FEATURE ENGINEERING")
print(df["failure_24h"].value_counts())


df.drop(columns=["max_cycle"], inplace=True)

# ===============================
# 3. FEATURE ENGINEERING (COPY)
# ===============================
feat_df = df.copy()

sensor_cols = [c for c in feat_df.columns if c.startswith("s")]

feat_df[sensor_cols] = (
    feat_df.groupby("engine_id")[sensor_cols]
           .apply(lambda x: x.interpolate())
           .reset_index(drop=True)
)

# Lag features
for lag in [1, 2]:
    for col in ["s2", "s7", "s11"]:
        feat_df[f"{col}_lag_{lag}"] = feat_df.groupby("engine_id")[col].shift(lag)

# Rolling features
for window in [4, 8]:
    for col in ["s2", "s7", "s11"]:
        feat_df[f"{col}_roll_mean_{window}"] = (
            feat_df.groupby("engine_id")[col]
                   .rolling(window)
                   .mean()
                   .reset_index(level=0, drop=True)
        )

        feat_df[f"{col}_roll_std_{window}"] = (
            feat_df.groupby("engine_id")[col]
                   .rolling(window)
                   .std()
                   .reset_index(level=0, drop=True)
        )

# ===============================
# 4. DROP NaNs ONLY FROM FEATURES
# ===============================
feature_cols = [c for c in feat_df.columns if "lag" in c or "roll" in c]

feat_df = feat_df.dropna(subset=feature_cols).reset_index(drop=True)
print("LABELS AFTER FEATURE ENGINEERING")
print(feat_df["failure_24h"].value_counts())


# ===============================
# 5. SAVE FINAL DATA
# ===============================
feat_df.to_csv("data/factoryguard_week1_clean.csv", index=False)

print("Week 1 completed successfully")
print(feat_df["failure_24h"].value_counts())
