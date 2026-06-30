from pathlib import Path
import time
import re
import numpy as np
import pandas as pd

import train_simple_hydronic_9_3_tou_ppo_sac as core


# ============================================================
# 9-3F: Unified strategy comparison
#
# No training.
# Only deterministic evaluation.
#
# Strategies:
#   1) Official default baseline
#   2) PPO 9-3A
#   3) SAC 9-3C
#   4) SAC 9-3D checkpoint ep010
#
# Windows:
#   - Jun-Aug
#   - June
#   - July
#   - August
#   - hottest 14-day window if rolling weather file exists
#   - mildest 14-day window if rolling weather file exists
#
# Output:
#   - detailed CSV for each strategy/window
#   - unified summary table
#   - pivot comparison table
#
# Electricity price:
#   Same strong TOU price as 9-3:
#       Super Peak: 14:00-19:00, 0.12727 $/kWh
#       Peak:       06:00-14:00 and 19:00-22:00, 0.02868 $/kWh
#       Off Peak:   22:00-06:00, 0.01584 $/kWh
#
# Comfort:
#   Same as 9-3:
#       occupied:   20-26 C
#       unoccupied: 18-30 C
# ============================================================


SCRIPT_DIR = Path("/home/asus/rl_project")

OUT_DIR = SCRIPT_DIR / "eval_9_3F_unified_comparison"
DETAIL_DIR = OUT_DIR / "details"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DETAIL_DIR.mkdir(parents=True, exist_ok=True)

OUT_SUMMARY = OUT_DIR / "simple_hydronic_9_3F_unified_summary.csv"
OUT_PIVOT = OUT_DIR / "simple_hydronic_9_3F_pivot_main_metrics.csv"
OUT_RANK = OUT_DIR / "simple_hydronic_9_3F_rank_by_window.csv"


# ============================================================
# Model paths
# ============================================================
PPO_9_3A_MODEL = SCRIPT_DIR / "simple_hydronic_9_3A_tou_ppo_only_model.zip"

SAC_9_3C_MODEL = SCRIPT_DIR / "simple_hydronic_9_3C_tou_sac_stronger_comfort_model.zip"

SAC_9_3D_EP010_MODEL = (
    SCRIPT_DIR
    / "checkpoints_9_3D_sac_50ep"
    / "simple_hydronic_9_3D_sac_checkpoint_ep010.zip"
)


# ============================================================
# Evaluation settings
# ============================================================
core.COMFORT_WEIGHT = 10.0

# If True, reset BOPTEST before every strategy evaluation.
# This is slower but much more stable.
RESET_BEFORE_EACH_RUN = True

# Use rolling 14-day window file if available.
USE_ROLLING_WEATHER_WINDOWS = True
ROLLING_WEATHER_FILE = SCRIPT_DIR / "simple_hydronic_weather_full_year_rolling_14day_windows.csv"


# ============================================================
# Candidate strategies
# ============================================================
STRATEGIES = [
    {
        "strategy": "official_default_baseline",
        "policy_type": "baseline",
        "algo": "baseline",
        "training_episodes_total": 0,
        "model_path": None,
        "note": "Official BOPTEST internal baseline controller, no override payload.",
    },
    {
        "strategy": "PPO_9_3A",
        "policy_type": "rl",
        "algo": "PPO",
        "training_episodes_total": 10,
        "model_path": PPO_9_3A_MODEL,
        "note": "PPO comfort-conservative policy.",
    },
    {
        "strategy": "SAC_9_3C",
        "policy_type": "rl",
        "algo": "SAC",
        "training_episodes_total": 20,
        "model_path": SAC_9_3C_MODEL,
        "note": "SAC comfort-prioritized policy.",
    },
    {
        "strategy": "SAC_9_3D_ep010",
        "policy_type": "rl",
        "algo": "SAC",
        "training_episodes_total": 30,
        "model_path": SAC_9_3D_EP010_MODEL,
        "note": "SAC economic-prioritized Pareto checkpoint.",
    },
]


# ============================================================
# Time windows
# ============================================================
def build_eval_windows():
    """
    BOPTEST time:
        Jan 1 00:00 = 0 s
        Jun 1 00:00 = 151 * 86400
        Jul 1 00:00 = 181 * 86400
        Aug 1 00:00 = 212 * 86400
        Sep 1 00:00 = 243 * 86400
    """
    windows = [
        {
            "window": "JJA_Jun01_Aug31_92d",
            "start_time_s": 151 * 86400,
            "duration_days": 92,
            "window_type": "season",
        },
        {
            "window": "June_30d",
            "start_time_s": 151 * 86400,
            "duration_days": 30,
            "window_type": "month",
        },
        {
            "window": "July_31d",
            "start_time_s": 181 * 86400,
            "duration_days": 31,
            "window_type": "month",
        },
        {
            "window": "August_31d",
            "start_time_s": 212 * 86400,
            "duration_days": 31,
            "window_type": "month",
        },
    ]

    if USE_ROLLING_WEATHER_WINDOWS and ROLLING_WEATHER_FILE.exists():
        try:
            roll = pd.read_csv(ROLLING_WEATHER_FILE)

            # Restrict to Jun-Aug windows.
            jja_start = 151 * 86400
            jja_end = 243 * 86400

            r = roll.copy()
            r = r[
                (r["start_time_s"] >= jja_start)
                & (r["start_time_s"] + 14 * 86400 <= jja_end)
            ].copy()

            if len(r) > 0 and "hot_score" in r.columns:
                hot = r.sort_values("hot_score", ascending=False).iloc[0]
                mild = r.sort_values("hot_score", ascending=True).iloc[0]

                windows.append({
                    "window": "Hot14_auto_from_weather",
                    "start_time_s": int(hot["start_time_s"]),
                    "duration_days": 14,
                    "window_type": "rolling14_hot",
                    "hot_score": float(hot["hot_score"]),
                })

                windows.append({
                    "window": "Mild14_auto_from_weather",
                    "start_time_s": int(mild["start_time_s"]),
                    "duration_days": 14,
                    "window_type": "rolling14_mild",
                    "hot_score": float(mild["hot_score"]),
                })

                print("\n[INFO] Auto selected 14-day windows from:")
                print(ROLLING_WEATHER_FILE)
                print("Hot14 start_time_s:", int(hot["start_time_s"]), "hot_score:", float(hot["hot_score"]))
                print("Mild14 start_time_s:", int(mild["start_time_s"]), "hot_score:", float(mild["hot_score"]))

        except Exception as e:
            print("[WARN] Failed to use rolling weather windows:", e)

    else:
        # Fallback hot 14-day window from your previous exploration.
        windows.append({
            "window": "Hot14_fallback_from_18338400",
            "start_time_s": 18338400,
            "duration_days": 14,
            "window_type": "rolling14_hot_fallback",
        })

    return windows


# ============================================================
# Helpers
# ============================================================
def sanitize_name(x):
    x = str(x)
    x = re.sub(r"[^A-Za-z0-9_\-]+", "_", x)
    return x.strip("_")


def reset_boptest_if_possible(stage_name):
    print(f"\n[INFO] Reset BOPTEST before {stage_name}.")

    try:
        if core.base is not None and hasattr(core.base, "reset_boptest_services"):
            core.base.reset_boptest_services()
            time.sleep(10)
    except Exception as e:
        print("[WARN] reset_boptest_services failed:", e)

    if not core.wait_api_ready(timeout_s=120):
        raise RuntimeError("BOPTEST API is not ready after reset.")


def configure_window(start_time_s, duration_days):
    """
    Override core global constants for the selected evaluation window.
    """
    core.START_TIME_S = int(start_time_s)
    core.END_TIME_S = int(start_time_s + duration_days * 86400)
    core.N_DAYS = int(duration_days)

    core.N_BOPTEST_STEPS = core.N_DAYS * 24 * 4
    core.N_RL_STEPS_PER_EPISODE = core.N_BOPTEST_STEPS // core.ACTION_REPEAT
    core.TOTAL_TRAIN_TIMESTEPS = core.N_RL_STEPS_PER_EPISODE

    print("\n[WINDOW CONFIG]")
    print("START_TIME_S:", core.START_TIME_S)
    print("N_DAYS:", core.N_DAYS)
    print("N_BOPTEST_STEPS:", core.N_BOPTEST_STEPS)
    print("N_RL_STEPS_PER_EPISODE:", core.N_RL_STEPS_PER_EPISODE)


def load_model_for_strategy(strategy_item):
    algo = strategy_item["algo"]
    path = strategy_item["model_path"]

    if algo == "baseline":
        return None

    if path is None or not Path(path).exists():
        print(f"[SKIP] Model not found for {strategy_item['strategy']}: {path}")
        return None

    if algo == "PPO":
        return core.PPO.load(path, print_system_info=False)

    if algo == "SAC":
        return core.SAC.load(path, print_system_info=False)

    raise ValueError(f"Unknown algo: {algo}")


def make_detail_row(st, strategy_item, window_item, action_info=None, boptest_step=None, rl_step=None, sub_step=None):
    row = {
        "window": window_item["window"],
        "window_type": window_item.get("window_type", ""),
        "window_start_time_s": window_item["start_time_s"],
        "window_duration_days": window_item["duration_days"],

        "strategy": strategy_item["strategy"],
        "policy_type": strategy_item["policy_type"],
        "algo": strategy_item["algo"],
        "training_episodes_total": strategy_item["training_episodes_total"],
        "strategy_note": strategy_item.get("note", ""),

        "boptest_step": boptest_step,
        "rl_step": rl_step,
        "sub_step": sub_step,
    }

    if action_info is None:
        action_info = {}

    row.update({
        "mechanical_cooling_on": action_info.get("mechanical_cooling_on", np.nan),
        "fan_ratio": action_info.get("fan_ratio", np.nan),
        "tzmax_c": action_info.get("tzmax_c", np.nan),
        "tprocoo_c": action_info.get("tprocoo_c", np.nan),

        "raw_action_0_mech": action_info.get("raw_action_0_mech", np.nan),
        "raw_action_1_fan": action_info.get("raw_action_1_fan", np.nan),
        "raw_action_2_tzmax": action_info.get("raw_action_2_tzmax", np.nan),
        "raw_action_3_tprocoo": action_info.get("raw_action_3_tprocoo", np.nan),
    })

    row.update(st)

    # Active proxy based on AHU fan power.
    row["fan_on_proxy"] = int(row.get("fan_power_W", 0.0) > 1.0)

    return row


# ============================================================
# Baseline evaluation
# ============================================================
def evaluate_official_baseline(strategy_item, window_item):
    """
    Official default baseline:
        no override payload.
        advance_case(testid, {})
    """
    if RESET_BEFORE_EACH_RUN:
        reset_boptest_if_possible(f"{strategy_item['strategy']} | {window_item['window']}")

    testid = core.select_testcase(max_retries=1)
    print("testid =", testid)

    core.set_step(testid)

    payload = core.initialize_case(testid)

    rows = []

    for i in range(core.N_BOPTEST_STEPS):
        payload = core.advance_case(testid, {})
        st = core.extract_state(payload)

        row = make_detail_row(
            st=st,
            strategy_item=strategy_item,
            window_item=window_item,
            action_info=None,
            boptest_step=i,
            rl_step=np.nan,
            sub_step=np.nan,
        )

        rows.append(row)

        if i % 96 == 0:
            print(
                f"{strategy_item['strategy']} | {window_item['window']} | "
                f"day={i // 96 + 1:03d}, "
                f"time={row['time_s']:.0f}, "
                f"hour={row['hour_of_day']:.1f}, "
                f"Tout={row['outdoor_temp_C']:.2f}C, "
                f"TN={row['TZon_North_C']:.2f}C, "
                f"TS={row['TZon_South_C']:.2f}C, "
                f"P={row['total_hvac_power_W']:.1f}W, "
                f"price={row['tou_price_$_per_kWh']:.5f}, "
                f"cost={row['step_electricity_cost_$']:.4f}"
            )

    df = pd.DataFrame(rows)
    return df


# ============================================================
# RL evaluation
# ============================================================
def evaluate_rl_strategy(strategy_item, window_item, model):
    """
    RL deterministic evaluation:
        model.predict(obs, deterministic=True)
        one RL action is repeated for core.ACTION_REPEAT BOPTEST steps.
    """
    if RESET_BEFORE_EACH_RUN:
        reset_boptest_if_possible(f"{strategy_item['strategy']} | {window_item['window']}")

    testid = core.select_testcase(max_retries=1)
    print("testid =", testid)

    core.set_step(testid)

    inputs_meta = core.get_inputs_metadata(testid)
    payload = core.initialize_case(testid)
    obs = core.make_observation(payload)

    rows = []

    boptest_step = 0

    for rl_i in range(core.N_RL_STEPS_PER_EPISODE):
        action, _ = model.predict(obs, deterministic=True)

        mapped = core.map_action(action)
        control_payload = core.build_control_payload(mapped)
        control_payload = core.filter_payload_by_inputs(control_payload, inputs_meta)

        for sub_i in range(core.ACTION_REPEAT):
            payload = core.advance_case(testid, control_payload)
            st = core.extract_state(payload)

            row = make_detail_row(
                st=st,
                strategy_item=strategy_item,
                window_item=window_item,
                action_info=mapped,
                boptest_step=boptest_step,
                rl_step=rl_i,
                sub_step=sub_i,
            )

            rows.append(row)
            boptest_step += 1

        obs = core.make_observation(payload)

        if rl_i % 240 == 0:
            last = rows[-1]
            print(
                f"{strategy_item['strategy']} | {window_item['window']} | "
                f"rl_step={rl_i:04d}, "
                f"time={last['time_s']:.0f}, "
                f"hour={last['hour_of_day']:.1f}, "
                f"period={last['tou_period']}, "
                f"price={last['tou_price_$_per_kWh']:.5f}, "
                f"TN={last['TZon_North_C']:.2f}, "
                f"TS={last['TZon_South_C']:.2f}, "
                f"P={last['total_hvac_power_W']:.1f}, "
                f"cost={last['step_electricity_cost_$']:.4f}, "
                f"mech={last['mechanical_cooling_on']:.0f}, "
                f"fan={last['fan_ratio']:.2f}, "
                f"TzMax={last['tzmax_c']:.2f}, "
                f"TProCoo={last['tprocoo_c']:.2f}"
            )

    df = pd.DataFrame(rows)
    return df


# ============================================================
# Summary
# ============================================================
def summarize_detail(df):
    strategy = df["strategy"].iloc[0]
    window = df["window"].iloc[0]

    occ = df[df["occupied"] == 1]
    unocc = df[df["occupied"] == 0]
    off = df[df["tou_period"] == "off_peak"]
    peak = df[df["tou_period"] == "peak"]
    super_peak = df[df["tou_period"] == "super_peak"]
    fan_on = df[df["fan_on_proxy"] == 1]

    dt_h = core.BOPTEST_STEP / 3600.0

    def s(frame, col):
        return frame[col].sum() if len(frame) and col in frame.columns else 0.0

    def m(frame, col):
        return frame[col].mean() if len(frame) and col in frame.columns else np.nan

    def mx(frame, col):
        return frame[col].max() if len(frame) and col in frame.columns else np.nan

    def mn(frame, col):
        return frame[col].min() if len(frame) and col in frame.columns else np.nan

    total_cost = s(df, "step_electricity_cost_$")
    total_energy = s(df, "energy_kWh")

    row = {
        "window": window,
        "window_type": df["window_type"].iloc[0],
        "window_start_time_s": df["window_start_time_s"].iloc[0],
        "window_duration_days": df["window_duration_days"].iloc[0],

        "strategy": strategy,
        "policy_type": df["policy_type"].iloc[0],
        "algo": df["algo"].iloc[0],
        "training_episodes_total": df["training_episodes_total"].iloc[0],
        "strategy_note": df["strategy_note"].iloc[0],

        "n_steps_15min": len(df),
        "duration_hours": len(df) * dt_h,

        "tou_total_cost": total_cost,
        "total_energy_kWh": total_energy,
        "avg_effective_price": total_cost / total_energy if total_energy > 0 else np.nan,

        "off_peak_energy_kWh": s(off, "energy_kWh"),
        "peak_energy_kWh": s(peak, "energy_kWh"),
        "super_peak_energy_kWh": s(super_peak, "energy_kWh"),

        "off_peak_cost": s(off, "step_electricity_cost_$"),
        "peak_cost": s(peak, "step_electricity_cost_$"),
        "super_peak_cost": s(super_peak, "step_electricity_cost_$"),

        "off_peak_hours": len(off) * dt_h,
        "peak_hours": len(peak) * dt_h,
        "super_peak_hours": len(super_peak) * dt_h,

        "total_comfort_violation_K2": s(df, "comfort_violation_K2"),
        "comfort_violation_hours": (df["comfort_violation_K2"] > 0).sum() * dt_h,

        "occupied_comfort_violation_K2": s(occ, "comfort_violation_K2"),
        "occupied_violation_hours": (occ["comfort_violation_K2"] > 0).sum() * dt_h if len(occ) else 0.0,
        "occupied_mean_zone_temp_C": m(occ, "zone_temp_avg_C"),
        "occupied_max_zone_temp_C": mx(occ, "zone_temp_max_C"),
        "occupied_min_zone_temp_C": mn(occ, "zone_temp_min_C"),

        "unoccupied_comfort_violation_K2": s(unocc, "comfort_violation_K2"),
        "unoccupied_violation_hours": (unocc["comfort_violation_K2"] > 0).sum() * dt_h if len(unocc) else 0.0,
        "unoccupied_mean_zone_temp_C": m(unocc, "zone_temp_avg_C"),
        "unoccupied_max_zone_temp_C": mx(unocc, "zone_temp_max_C"),
        "unoccupied_min_zone_temp_C": mn(unocc, "zone_temp_min_C"),

        # Fan-on proxy, especially useful for official baseline.
        "fan_on_hours": len(fan_on) * dt_h,
        "fan_on_violation_hours": (fan_on["comfort_violation_K2"] > 0).sum() * dt_h if len(fan_on) else 0.0,
        "fan_on_mean_zone_temp_C": m(fan_on, "zone_temp_avg_C"),
        "fan_on_max_zone_temp_C": mx(fan_on, "zone_temp_max_C"),

        "north_mean_C": m(df, "TZon_North_C"),
        "north_max_C": mx(df, "TZon_North_C"),
        "south_mean_C": m(df, "TZon_South_C"),
        "south_max_C": mx(df, "TZon_South_C"),
        "zone_mean_C": m(df, "zone_temp_avg_C"),
        "zone_max_C": mx(df, "zone_temp_max_C"),
        "zone_min_C": mn(df, "zone_temp_min_C"),

        "outdoor_mean_C": m(df, "outdoor_temp_C"),
        "outdoor_max_C": mx(df, "outdoor_temp_C"),
        "outdoor_min_C": mn(df, "outdoor_temp_C"),

        "mean_total_power_W": m(df, "total_hvac_power_W"),
        "max_total_power_W": mx(df, "total_hvac_power_W"),
        "mean_cooling_power_W": m(df, "cooling_power_W"),
        "mean_heating_power_W": m(df, "heating_power_W"),
        "mean_fan_power_W": m(df, "fan_power_W"),

        "mean_mechanical_cooling_on": m(df, "mechanical_cooling_on"),
        "mean_fan_ratio": m(df, "fan_ratio"),
        "mean_tzmax_c": m(df, "tzmax_c"),
        "mean_tprocoo_c": m(df, "tprocoo_c"),
    }

    return row


def make_pivot(summary_df):
    metrics = [
        "tou_total_cost",
        "total_energy_kWh",
        "super_peak_energy_kWh",
        "super_peak_cost",
        "occupied_violation_hours",
        "occupied_max_zone_temp_C",
        "unoccupied_violation_hours",
        "unoccupied_max_zone_temp_C",
        "fan_on_violation_hours",
        "mean_mechanical_cooling_on",
        "mean_fan_ratio",
        "mean_tzmax_c",
        "mean_tprocoo_c",
    ]

    existing_metrics = [c for c in metrics if c in summary_df.columns]

    p = summary_df.pivot_table(
        index=["window", "window_type", "window_duration_days"],
        columns="strategy",
        values=existing_metrics,
        aggfunc="first",
    )

    p.columns = [f"{metric}__{strategy}" for metric, strategy in p.columns]
    p = p.reset_index()

    # Add relative savings vs baseline if baseline exists.
    baseline_strategy = "official_default_baseline"

    for strategy in summary_df["strategy"].unique():
        if strategy == baseline_strategy:
            continue

        cost_col = f"tou_total_cost__{strategy}"
        base_cost_col = f"tou_total_cost__{baseline_strategy}"

        energy_col = f"total_energy_kWh__{strategy}"
        base_energy_col = f"total_energy_kWh__{baseline_strategy}"

        sp_col = f"super_peak_energy_kWh__{strategy}"
        base_sp_col = f"super_peak_energy_kWh__{baseline_strategy}"

        if cost_col in p.columns and base_cost_col in p.columns:
            p[f"cost_saving_pct__{strategy}_vs_baseline"] = (
                (p[cost_col] - p[base_cost_col]) / p[base_cost_col] * 100.0
            )

        if energy_col in p.columns and base_energy_col in p.columns:
            p[f"energy_saving_pct__{strategy}_vs_baseline"] = (
                (p[energy_col] - p[base_energy_col]) / p[base_energy_col] * 100.0
            )

        if sp_col in p.columns and base_sp_col in p.columns:
            p[f"super_peak_energy_saving_pct__{strategy}_vs_baseline"] = (
                (p[sp_col] - p[base_sp_col]) / p[base_sp_col] * 100.0
            )

    return p


def make_rank(summary_df):
    rows = []

    for window, g in summary_df.groupby("window"):
        temp = g.copy()

        # Main ranking: lower occupied violation first if <=20h group,
        # then lower cost. Also provide pure cost rank.
        temp["rank_by_cost"] = temp["tou_total_cost"].rank(method="min", ascending=True)

        temp["comfort_bucket"] = pd.cut(
            temp["occupied_violation_hours"],
            bins=[-0.1, 10, 20, 50, 1e9],
            labels=["<=10h", "10-20h", "20-50h", ">50h"],
        )

        temp = temp.sort_values(["comfort_bucket", "tou_total_cost"])

        for i, (_, r) in enumerate(temp.iterrows(), start=1):
            rr = r.to_dict()
            rr["rank_comfort_then_cost"] = i
            rows.append(rr)

    return pd.DataFrame(rows)


# ============================================================
# Main
# ============================================================
def main():
    print("\n====================================================")
    print("9-3F unified strategy comparison")
    print("No training. Deterministic evaluation only.")
    print("Output directory:", OUT_DIR)
    print("====================================================")

    windows = build_eval_windows()

    print("\nEvaluation windows:")
    for w in windows:
        print(w)

    print("\nStrategies:")
    for s in STRATEGIES:
        print(s["strategy"], s["algo"], s["model_path"])

    if not core.wait_api_ready(timeout_s=120):
        raise RuntimeError("BOPTEST API is not ready.")

    summary_rows = []

    for window_item in windows:
        configure_window(
            start_time_s=window_item["start_time_s"],
            duration_days=window_item["duration_days"],
        )

        for strategy_item in STRATEGIES:
            strategy_name = strategy_item["strategy"]
            window_name = window_item["window"]

            print("\n====================================================")
            print("Window:", window_name)
            print("Strategy:", strategy_name)
            print("====================================================")

            if strategy_item["policy_type"] == "baseline":
                detail_df = evaluate_official_baseline(strategy_item, window_item)

            else:
                model = load_model_for_strategy(strategy_item)
                if model is None:
                    print("[SKIP] Missing model:", strategy_name)
                    continue

                detail_df = evaluate_rl_strategy(strategy_item, window_item, model)

            detail_file = DETAIL_DIR / f"detail__{sanitize_name(window_name)}__{sanitize_name(strategy_name)}.csv"
            detail_df.to_csv(detail_file, index=False, encoding="utf-8-sig")

            summary = summarize_detail(detail_df)
            summary["detail_file"] = str(detail_file)

            summary_rows.append(summary)

            # Save partial summary after every run.
            pd.DataFrame(summary_rows).to_csv(
                OUT_SUMMARY,
                index=False,
                encoding="utf-8-sig",
            )

            print("\n[SUMMARY]")
            key_cols = [
                "window",
                "strategy",
                "tou_total_cost",
                "total_energy_kWh",
                "super_peak_energy_kWh",
                "occupied_violation_hours",
                "occupied_max_zone_temp_C",
                "unoccupied_max_zone_temp_C",
                "fan_on_violation_hours",
                "mean_mechanical_cooling_on",
                "mean_fan_ratio",
                "mean_tzmax_c",
                "mean_tprocoo_c",
            ]
            print(pd.DataFrame([summary])[key_cols].to_string(index=False))

    summary_df = pd.DataFrame(summary_rows)

    # Save final summary.
    summary_df.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")

    pivot_df = make_pivot(summary_df)
    pivot_df.to_csv(OUT_PIVOT, index=False, encoding="utf-8-sig")

    rank_df = make_rank(summary_df)
    rank_df.to_csv(OUT_RANK, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("9-3F finished.")
    print("Saved:")
    print(OUT_SUMMARY)
    print(OUT_PIVOT)
    print(OUT_RANK)
    print("Detail files saved in:")
    print(DETAIL_DIR)
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 420)

    show_cols = [
        "window",
        "strategy",
        "training_episodes_total",
        "tou_total_cost",
        "total_energy_kWh",
        "super_peak_energy_kWh",
        "occupied_violation_hours",
        "occupied_max_zone_temp_C",
        "unoccupied_max_zone_temp_C",
        "fan_on_violation_hours",
        "mean_mechanical_cooling_on",
        "mean_fan_ratio",
        "mean_tzmax_c",
        "mean_tprocoo_c",
    ]

    show_cols = [c for c in show_cols if c in summary_df.columns]

    print("\nUnified summary:")
    print(summary_df[show_cols].sort_values(["window", "tou_total_cost"]).to_string(index=False))

    print("\nRank by window:")
    rank_show = [
        "window",
        "rank_comfort_then_cost",
        "rank_by_cost",
        "strategy",
        "tou_total_cost",
        "occupied_violation_hours",
        "occupied_max_zone_temp_C",
        "super_peak_energy_kWh",
    ]
    rank_show = [c for c in rank_show if c in rank_df.columns]
    print(rank_df[rank_show].sort_values(["window", "rank_comfort_then_cost"]).to_string(index=False))


if __name__ == "__main__":
    main()