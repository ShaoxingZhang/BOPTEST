from pathlib import Path
import numpy as np
import pandas as pd


# ============================================================
# Re-price simple_hydronic simulation results using TOU tariff
#
# TOU tariff:
#   Super Peak: 14:00-19:00, 0.12727 $/kWh
#   Peak:       06:00-14:00 and 19:00-22:00, 0.02868 $/kWh
#   Off Peak:   22:00-06:00, 0.01584 $/kWh
#
# This script does NOT rerun BOPTEST.
# It only recalculates bills from existing detail CSV files.
# ============================================================

SCRIPT_DIR = Path("/home/asus/rl_project")

STEP = 900  # seconds

INPUT_FILES = [
    SCRIPT_DIR / "simple_hydronic_9_2C_jun_aug_nohvac_vs_freecooling_detail.csv",
    SCRIPT_DIR / "simple_hydronic_9_2D_jun_aug_default_baseline_detail.csv",
]

OUT_COMBINED_DETAIL = SCRIPT_DIR / "simple_hydronic_tou_repriced_combined_detail.csv"
OUT_SUMMARY = SCRIPT_DIR / "simple_hydronic_tou_repriced_summary.csv"
OUT_MONTHLY = SCRIPT_DIR / "simple_hydronic_tou_repriced_monthly.csv"
OUT_DAILY = SCRIPT_DIR / "simple_hydronic_tou_repriced_daily.csv"


def get_tou_period_and_price(hour):
    """
    hour: 0.0 - 24.0
    """
    if 14.0 <= hour < 19.0:
        return "super_peak", 0.12727

    if (6.0 <= hour < 14.0) or (19.0 <= hour < 22.0):
        return "peak", 0.02868

    return "off_peak", 0.01584


def add_calendar_fields(df):
    """
    Use existing fields if available.
    Otherwise derive hour/day from BOPTEST time_s.
    """
    if "hour_of_day" not in df.columns:
        df["hour_of_day"] = (df["time_s"] % 86400) / 3600.0

    if "day_of_year" not in df.columns:
        df["day_of_year"] = np.floor(df["time_s"] / 86400).astype(int) + 1

    # Non-leap year month mapping
    month_days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    cum_days = np.cumsum([0] + month_days)

    def month_from_doy(doy):
        for m in range(1, 13):
            if cum_days[m - 1] < doy <= cum_days[m]:
                return m
        return 12

    def day_from_doy(doy):
        m = month_from_doy(doy)
        return int(doy - cum_days[m - 1])

    if "month" not in df.columns:
        df["month"] = df["day_of_year"].apply(month_from_doy)

    if "day_of_month" not in df.columns:
        df["day_of_month"] = df["day_of_year"].apply(day_from_doy)

    return df


def get_energy_column(df):
    """
    Prefer existing step energy column.
    Fallback to power integration.
    """
    if "total_energy_kWh" in df.columns:
        return "total_energy_kWh"

    if "energy_kWh" in df.columns:
        return "energy_kWh"

    if "total_hvac_power_W" in df.columns:
        df["total_energy_kWh"] = df["total_hvac_power_W"] * STEP / 3600.0 / 1000.0
        return "total_energy_kWh"

    raise ValueError("No energy or power column found.")


def normalize_mode_column(df, file_path):
    if "mode" in df.columns:
        return df

    if "case" in df.columns:
        df["mode"] = df["case"].astype(str)
        return df

    df["mode"] = file_path.stem
    return df


def reprice_file(file_path):
    if not file_path.exists():
        print(f"[SKIP] File not found: {file_path}")
        return None

    print(f"\nReading: {file_path}")
    df = pd.read_csv(file_path)

    df = normalize_mode_column(df, file_path)
    df = add_calendar_fields(df)

    energy_col = get_energy_column(df)

    periods = []
    prices = []

    for h in df["hour_of_day"].values:
        period, price = get_tou_period_and_price(float(h))
        periods.append(period)
        prices.append(price)

    df["tou_period"] = periods
    df["tou_price"] = prices
    df["tou_cost"] = df[energy_col] * df["tou_price"]

    df["source_file"] = file_path.name
    df["energy_for_billing_kWh"] = df[energy_col]

    out_path = file_path.with_name(file_path.stem + "_tou_repriced.csv")
    df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"Saved repriced detail: {out_path}")
    print(f"Energy column used: {energy_col}")
    print(f"Total energy kWh: {df['energy_for_billing_kWh'].sum():.2f}")
    print(f"TOU cost: {df['tou_cost'].sum():.2f}")

    return df


def make_summary(df):
    rows = []

    group_cols = ["source_file", "mode"]

    for keys, g in df.groupby(group_cols):
        source_file, mode = keys

        total_energy = g["energy_for_billing_kWh"].sum()
        total_cost = g["tou_cost"].sum()

        row = {
            "source_file": source_file,
            "mode": mode,
            "n_steps": len(g),
            "duration_hours": len(g) * STEP / 3600.0,
            "total_energy_kWh": total_energy,
            "tou_total_cost": total_cost,
            "tou_avg_price": total_cost / total_energy if total_energy > 0 else np.nan,

            "off_peak_energy_kWh": g.loc[g["tou_period"] == "off_peak", "energy_for_billing_kWh"].sum(),
            "peak_energy_kWh": g.loc[g["tou_period"] == "peak", "energy_for_billing_kWh"].sum(),
            "super_peak_energy_kWh": g.loc[g["tou_period"] == "super_peak", "energy_for_billing_kWh"].sum(),

            "off_peak_cost": g.loc[g["tou_period"] == "off_peak", "tou_cost"].sum(),
            "peak_cost": g.loc[g["tou_period"] == "peak", "tou_cost"].sum(),
            "super_peak_cost": g.loc[g["tou_period"] == "super_peak", "tou_cost"].sum(),

            "off_peak_hours": (g["tou_period"] == "off_peak").sum() * STEP / 3600.0,
            "peak_hours": (g["tou_period"] == "peak").sum() * STEP / 3600.0,
            "super_peak_hours": (g["tou_period"] == "super_peak").sum() * STEP / 3600.0,
        }

        # Keep comfort columns if available.
        for col in [
            "zone_temp_avg_C",
            "zone_temp_max_C",
            "TZon_North_C",
            "TZon_South_C",
            "comfort_violation",
            "exceed_upper",
            "occupied",
        ]:
            if col in g.columns:
                if col in ["comfort_violation", "exceed_upper", "occupied"]:
                    row[f"{col}_hours"] = g[col].sum() * STEP / 3600.0
                else:
                    row[f"{col}_mean"] = g[col].mean()
                    row[f"{col}_max"] = g[col].max()

        rows.append(row)

    return pd.DataFrame(rows)


def make_monthly(df):
    rows = []

    for keys, g in df.groupby(["source_file", "mode", "month"]):
        source_file, mode, month = keys
        total_energy = g["energy_for_billing_kWh"].sum()
        total_cost = g["tou_cost"].sum()

        rows.append({
            "source_file": source_file,
            "mode": mode,
            "month": int(month),
            "total_energy_kWh": total_energy,
            "tou_total_cost": total_cost,
            "tou_avg_price": total_cost / total_energy if total_energy > 0 else np.nan,
            "off_peak_energy_kWh": g.loc[g["tou_period"] == "off_peak", "energy_for_billing_kWh"].sum(),
            "peak_energy_kWh": g.loc[g["tou_period"] == "peak", "energy_for_billing_kWh"].sum(),
            "super_peak_energy_kWh": g.loc[g["tou_period"] == "super_peak", "energy_for_billing_kWh"].sum(),
            "off_peak_cost": g.loc[g["tou_period"] == "off_peak", "tou_cost"].sum(),
            "peak_cost": g.loc[g["tou_period"] == "peak", "tou_cost"].sum(),
            "super_peak_cost": g.loc[g["tou_period"] == "super_peak", "tou_cost"].sum(),
        })

    return pd.DataFrame(rows)


def make_daily(df):
    rows = []

    for keys, g in df.groupby(["source_file", "mode", "month", "day_of_month"]):
        source_file, mode, month, day = keys
        total_energy = g["energy_for_billing_kWh"].sum()
        total_cost = g["tou_cost"].sum()

        rows.append({
            "source_file": source_file,
            "mode": mode,
            "month": int(month),
            "day_of_month": int(day),
            "total_energy_kWh": total_energy,
            "tou_total_cost": total_cost,
            "tou_avg_price": total_cost / total_energy if total_energy > 0 else np.nan,
            "off_peak_energy_kWh": g.loc[g["tou_period"] == "off_peak", "energy_for_billing_kWh"].sum(),
            "peak_energy_kWh": g.loc[g["tou_period"] == "peak", "energy_for_billing_kWh"].sum(),
            "super_peak_energy_kWh": g.loc[g["tou_period"] == "super_peak", "energy_for_billing_kWh"].sum(),
            "off_peak_cost": g.loc[g["tou_period"] == "off_peak", "tou_cost"].sum(),
            "peak_cost": g.loc[g["tou_period"] == "peak", "tou_cost"].sum(),
            "super_peak_cost": g.loc[g["tou_period"] == "super_peak", "tou_cost"].sum(),
        })

    return pd.DataFrame(rows)


def main():
    all_dfs = []

    for f in INPUT_FILES:
        df = reprice_file(f)
        if df is not None:
            all_dfs.append(df)

    if not all_dfs:
        raise RuntimeError("No input files were processed.")

    combined = pd.concat(all_dfs, ignore_index=True)

    # Filter out possible boundary row such as Sep 1 00:00 if needed.
    # For Jun-Aug comparison, keep months 6, 7, 8.
    combined_jja = combined[combined["month"].isin([6, 7, 8])].copy()

    summary = make_summary(combined_jja)
    monthly = make_monthly(combined_jja)
    daily = make_daily(combined_jja)

    combined_jja.to_csv(OUT_COMBINED_DETAIL, index=False, encoding="utf-8-sig")
    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    monthly.to_csv(OUT_MONTHLY, index=False, encoding="utf-8-sig")
    daily.to_csv(OUT_DAILY, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("TOU repricing finished.")
    print("Saved:")
    print(OUT_COMBINED_DETAIL)
    print(OUT_SUMMARY)
    print(OUT_MONTHLY)
    print(OUT_DAILY)
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 300)

    show_cols = [
        "source_file",
        "mode",
        "total_energy_kWh",
        "tou_total_cost",
        "tou_avg_price",
        "off_peak_energy_kWh",
        "peak_energy_kWh",
        "super_peak_energy_kWh",
        "off_peak_cost",
        "peak_cost",
        "super_peak_cost",
    ]

    print("\nSummary:")
    print(summary[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()