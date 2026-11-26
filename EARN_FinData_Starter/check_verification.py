
import pandas as pd

path = "outputs/eps_point_in_time_verification.csv"
df = pd.read_csv(path)

print("\n=== VERIFICATION PROGRESS ===")
print("Total records:", len(df))

print("\n=== STATUS COUNTS ===")
print(df["verification_status"].value_counts(dropna=False))

print("\n=== POINT-IN-TIME VERIFIED ===")
print(
    df["pre_announcement_verified"]
    .astype(str).str.lower().eq("true").sum()
)

print("\n=== METRIC CONSISTENCY VERIFIED ===")
print(
    df["metric_consistency_verified"]
    .astype(str).str.lower().eq("true").sum()
)

print("\n=== VERIFIED BY STOCK ===")
verified = (
    df["pre_announcement_verified"]
    .astype(str).str.lower().eq("true")
)

print(df.assign(verified=verified)
      .groupby("symbol")["verified"]
      .agg(["sum", "count"]))

print("\n=== STILL PENDING ===")
print(df.loc[~verified,
             ["symbol", "event_date", "verification_status"]]
      .head(15).to_string(index=False))
