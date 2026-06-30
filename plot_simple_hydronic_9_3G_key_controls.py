from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 9-3G: Key control signal comparison
#
# Compare:
#   official_default_baseline
#   SAC_9_3D_ep010  or SAC_9_3C
#
# Purpose:
#   Show which control signals caused energy/cost savings.
# ============================================================

SCRIPT_DIR = Path("/home/asus/rl_project")

DETAIL_DIR = (
    SCRIPT_DIR
    / "eval_9_3F_unified_comparison"
    / "details"
)

OUT_DIR = SCRIPT_DIR / "plot_9_3G_key_controls"
OUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW = "JJA_Jun01_Aug31_92d"

BASELINE_STRATEGY = "official_default_baseline"

# Change this to "SAC_9_3C" if you want comfort-prioritized policy.
BEST_STRATEGY = "SAC_9_3D_ep010"


BASELINE_FILE = DETAIL_DIR / f"detail__{WINDOW}__{BASELINE_STRATEGY}.csv"
BEST_FILE = DETAIL_DIR / f"detail__{WINDOW}__{BEST_STRATEGY}.csv"

OUT_DAILY = OUT_DIR / f"key_control_daily_compare__{BEST_STRATEGY}_vs_baseline.csv"
OUT_HOURLY = OUT_DIR / f"key_control_hourly_profile__{BEST_STRATEGY}_vs_baseline.csv"
OUT_TOU = OUT_DIR / f"key_control_by_tou_period__{BEST_STRATEGY}_vs_baseline.csv"


def load_detail(path, strategy_name):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    df = pd.read_csv(path)

    df["strategy_short"] = strategy_name

    if "elapsed_day" not in df.columns:
        df["elapsed_day"] = (df["boptest_step"] // 96) + 1

    if "hour_of_day" not in df.columns:
        df["hour_of_day"] = (df["time_s"] % 86400) / 3600.0

    # Proxy control signals for baseline and RL outputs.
    df["cooling_on_proxy"] = (df["cooling_power_W"] > 1.0).astype(int)
    df["fan_on_proxy"] = (df["fan_power_W"] > 1.0).astype(int)
    df["heating_on_proxy"] = (df["heating_power_W"] > 1.0).astype(int)

    # Cumulative cost and energy.
    df["cum_cost"] = df["step_electricity_cost_$"].cumsum()
    df["cum_energy_kWh"] = df["energy_kWh"].cumsum()

    # Some RL-only action columns may not exist for baseline or may be NaN.
    for col in [
        "mechanical_cooling_on",
        "fan_ratio",
        "tzmax_c",
        "tprocoo_c",
    ]:
        if col not in df.columns:
            df[col] = np.nan

    return df


def summarize_daily(df):
    group_cols = ["strategy_short", "elapsed_day"]

    agg = {
        "step_electricity_cost_$": "sum",
        "energy_kWh": "sum",
        "cooling_power_W": "mean",
        "heating_power_W": "mean",
        "fan_power_W": "mean",
        "total_hvac_power_W": "mean",

        "cooling_on_proxy": "mean",
        "fan_on_proxy": "mean",
        "heating_on_proxy": "mean",

        "zone_temp_avg_C": "mean",
        "zone_temp_max_C": "max",
        "TZon_North_C": "mean",
        "TZon_South_C": "mean",

        "comfort_violation_K2": "sum",

        "mechanical_cooling_on": "mean",
        "fan_ratio": "mean",
        "tzmax_c": "mean",
        "tprocoo_c": "mean",

        "TProCoo_supply_C": "mean",
        "TAhuSup_North_C": "mean",
        "TAhuSup_South_C": "mean",
        "tou_price_$_per_kWh": "mean",
    }

    existing_agg = {k: v for k, v in agg.items() if k in df.columns}

    out = df.groupby(group_cols).agg(existing_agg).reset_index()
    out = out.rename(columns={
        "step_electricity_cost_$": "daily_cost",
        "energy_kWh": "daily_energy_kWh",
        "comfort_violation_K2": "daily_comfort_violation_K2",
    })

    return out


def summarize_hourly(df):
    group_cols = ["strategy_short", "hour_of_day"]

    agg = {
        "step_electricity_cost_$": "mean",
        "energy_kWh": "mean",
        "cooling_power_W": "mean",
        "heating_power_W": "mean",
        "fan_power_W": "mean",
        "total_hvac_power_W": "mean",

        "cooling_on_proxy": "mean",
        "fan_on_proxy": "mean",
        "heating_on_proxy": "mean",

        "zone_temp_avg_C": "mean",
        "zone_temp_max_C": "mean",

        "mechanical_cooling_on": "mean",
        "fan_ratio": "mean",
        "tzmax_c": "mean",
        "tprocoo_c": "mean",

        "TProCoo_supply_C": "mean",
        "TAhuSup_North_C": "mean",
        "TAhuSup_South_C": "mean",
        "tou_price_$_per_kWh": "mean",
    }

    existing_agg = {k: v for k, v in agg.items() if k in df.columns}

    return df.groupby(group_cols).agg(existing_agg).reset_index()


def summarize_by_tou(df):
    group_cols = ["strategy_short", "tou_period"]

    agg = {
        "step_electricity_cost_$": "sum",
        "energy_kWh": "sum",
        "cooling_power_W": "mean",
        "heating_power_W": "mean",
        "fan_power_W": "mean",
        "total_hvac_power_W": "mean",

        "cooling_on_proxy": "mean",
        "fan_on_proxy": "mean",
        "heating_on_proxy": "mean",

        "zone_temp_avg_C": "mean",
        "zone_temp_max_C": "max",

        "mechanical_cooling_on": "mean",
        "fan_ratio": "mean",
        "tzmax_c": "mean",
        "tprocoo_c": "mean",

        "TProCoo_supply_C": "mean",
        "TAhuSup_North_C": "mean",
        "TAhuSup_South_C": "mean",
    }

    existing_agg = {k: v for k, v in agg.items() if k in df.columns}

    out = df.groupby(group_cols).agg(existing_agg).reset_index()
    out = out.rename(columns={
        "step_electricity_cost_$": "tou_period_cost",
        "energy_kWh": "tou_period_energy_kWh",
    })

    return out


def plot_daily_lines(daily, y, ylabel, filename):
    plt.figure(figsize=(10, 4.5), dpi=160)

    for strategy, g in daily.groupby("strategy_short"):
        plt.plot(g["elapsed_day"], g[y], label=strategy, linewidth=1.6)

    plt.xlabel("Day in Jun-Aug period")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    out = OUT_DIR / filename
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


def plot_hourly_lines(hourly, y, ylabel, filename):
    plt.figure(figsize=(8.5, 4.5), dpi=160)

    for strategy, g in hourly.groupby("strategy_short"):
        plt.plot(g["hour_of_day"], g[y], marker="o", markersize=3, label=strategy, linewidth=1.6)

    # TOU background vertical markers
    plt.axvline(6, linestyle="--", linewidth=1)
    plt.axvline(14, linestyle="--", linewidth=1)
    plt.axvline(19, linestyle="--", linewidth=1)
    plt.axvline(22, linestyle="--", linewidth=1)

    plt.xlabel("Hour of day")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    out = OUT_DIR / filename
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


def plot_bar_by_tou(tou, y, ylabel, filename):
    pivot = tou.pivot(index="tou_period", columns="strategy_short", values=y)

    order = ["off_peak", "peak", "super_peak"]
    pivot = pivot.reindex(order)

    ax = pivot.plot(kind="bar", figsize=(8, 4.8), rot=0)
    ax.set_xlabel("TOU period")
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()

    out = OUT_DIR / filename
    plt.savefig(out, bbox_inches="tight", dpi=160)
    plt.close()
    print("Saved:", out)


def main():
    print("Baseline file:", BASELINE_FILE)
    print("Best file:", BEST_FILE)

    baseline = load_detail(BASELINE_FILE, BASELINE_STRATEGY)
    best = load_detail(BEST_FILE, BEST_STRATEGY)

    df = pd.concat([baseline, best], ignore_index=True)

    daily = summarize_daily(df)
    hourly = summarize_hourly(df)
    tou = summarize_by_tou(df)

    daily.to_csv(OUT_DAILY, index=False, encoding="utf-8-sig")
    hourly.to_csv(OUT_HOURLY, index=False, encoding="utf-8-sig")
    tou.to_csv(OUT_TOU, index=False, encoding="utf-8-sig")

    print("Saved:", OUT_DAILY)
    print("Saved:", OUT_HOURLY)
    print("Saved:", OUT_TOU)

    # Daily trend plots
    plot_daily_lines(
        daily,
        y="daily_cost",
        ylabel="Daily TOU electricity cost",
        filename=f"daily_cost__{BEST_STRATEGY}_vs_baseline.png",
    )

    plot_daily_lines(
        daily,
        y="daily_energy_kWh",
        ylabel="Daily energy consumption (kWh)",
        filename=f"daily_energy__{BEST_STRATEGY}_vs_baseline.png",
    )

    plot_daily_lines(
        daily,
        y="total_hvac_power_W",
        ylabel="Daily mean HVAC power (W)",
        filename=f"daily_mean_power__{BEST_STRATEGY}_vs_baseline.png",
    )

    plot_daily_lines(
        daily,
        y="zone_temp_avg_C",
        ylabel="Daily mean zone temperature (C)",
        filename=f"daily_zone_temp__{BEST_STRATEGY}_vs_baseline.png",
    )

    plot_daily_lines(
        daily,
        y="cooling_on_proxy",
        ylabel="Daily cooling-on ratio / proxy",
        filename=f"daily_cooling_on_proxy__{BEST_STRATEGY}_vs_baseline.png",
    )

    plot_daily_lines(
        daily,
        y="fan_on_proxy",
        ylabel="Daily fan-on ratio / proxy",
        filename=f"daily_fan_on_proxy__{BEST_STRATEGY}_vs_baseline.png",
    )

    # RL-only daily actions
    plot_daily_lines(
        daily,
        y="tzmax_c",
        ylabel="RL zone cooling upper setpoint TzMax (C)",
        filename=f"daily_rl_tzmax__{BEST_STRATEGY}.png",
    )

    plot_daily_lines(
        daily,
        y="tprocoo_c",
        ylabel="RL cooling supply setpoint TProCoo (C)",
        filename=f"daily_rl_tprocoo__{BEST_STRATEGY}.png",
    )

    plot_daily_lines(
        daily,
        y="fan_ratio",
        ylabel="RL AHU fan ratio",
        filename=f"daily_rl_fan_ratio__{BEST_STRATEGY}.png",
    )

    plot_daily_lines(
        daily,
        y="mechanical_cooling_on",
        ylabel="RL mechanical cooling-on ratio",
        filename=f"daily_rl_mechanical_cooling__{BEST_STRATEGY}.png",
    )

    # Hourly profiles
    plot_hourly_lines(
        hourly,
        y="total_hvac_power_W",
        ylabel="Mean HVAC power by hour (W)",
        filename=f"hourly_power_profile__{BEST_STRATEGY}_vs_baseline.png",
    )

    plot_hourly_lines(
        hourly,
        y="cooling_power_W",
        ylabel="Mean cooling power by hour (W)",
        filename=f"hourly_cooling_power__{BEST_STRATEGY}_vs_baseline.png",
    )

    plot_hourly_lines(
        hourly,
        y="fan_power_W",
        ylabel="Mean fan power by hour (W)",
        filename=f"hourly_fan_power__{BEST_STRATEGY}_vs_baseline.png",
    )

    plot_hourly_lines(
        hourly,
        y="zone_temp_avg_C",
        ylabel="Mean zone temperature by hour (C)",
        filename=f"hourly_zone_temp__{BEST_STRATEGY}_vs_baseline.png",
    )

    plot_hourly_lines(
        hourly,
        y="tzmax_c",
        ylabel="RL TzMax by hour (C)",
        filename=f"hourly_rl_tzmax__{BEST_STRATEGY}.png",
    )

    plot_hourly_lines(
        hourly,
        y="tprocoo_c",
        ylabel="RL TProCoo by hour (C)",
        filename=f"hourly_rl_tprocoo__{BEST_STRATEGY}.png",
    )

    plot_hourly_lines(
        hourly,
        y="fan_ratio",
        ylabel="RL fan ratio by hour",
        filename=f"hourly_rl_fan_ratio__{BEST_STRATEGY}.png",
    )

    plot_hourly_lines(
        hourly,
        y="mechanical_cooling_on",
        ylabel="RL mechanical cooling-on ratio by hour",
        filename=f"hourly_rl_mechanical_cooling__{BEST_STRATEGY}.png",
    )

    # TOU bar plots
    plot_bar_by_tou(
        tou,
        y="tou_period_energy_kWh",
        ylabel="Energy by TOU period (kWh)",
        filename=f"tou_energy__{BEST_STRATEGY}_vs_baseline.png",
    )

    plot_bar_by_tou(
        tou,
        y="tou_period_cost",
        ylabel="Cost by TOU period",
        filename=f"tou_cost__{BEST_STRATEGY}_vs_baseline.png",
    )

    plot_bar_by_tou(
        tou,
        y="cooling_power_W",
        ylabel="Mean cooling power by TOU period (W)",
        filename=f"tou_cooling_power__{BEST_STRATEGY}_vs_baseline.png",
    )

    plot_bar_by_tou(
        tou,
        y="fan_power_W",
        ylabel="Mean fan power by TOU period (W)",
        filename=f"tou_fan_power__{BEST_STRATEGY}_vs_baseline.png",
    )

    print("\n====================================================")
    print("9-3G key control comparison finished.")
    print("Output directory:")
    print(OUT_DIR)
    print("====================================================")

    print("\nTOU period summary:")
    print(tou.to_string(index=False))

    print("\nDaily summary head:")
    print(daily.head().to_string(index=False))


if __name__ == "__main__":
    main()