from pathlib import Path
import math
import importlib

import numpy as np
import pandas as pd

from stable_baselines3 import PPO, SAC

import train_complex_air_ppo_sat_chw as base
import train_complex_air_ppo_sat_chw_cost_v3 as v3


# ============================================================
# 8-1: 14-day evaluation for fixed, rule-based and trained RL models
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent

N_DAYS = 14
N_STEPS = N_DAYS * 24 * 4
STEP = base.STEP

OUT_DETAIL = SCRIPT_DIR / "complex_air_14days_all_policies_eval.csv"
OUT_SUMMARY = SCRIPT_DIR / "complex_air_14days_all_policies_summary.csv"
OUT_DAILY = SCRIPT_DIR / "complex_air_14days_all_policies_daily.csv"
OUT_RANKING = SCRIPT_DIR / "complex_air_14days_all_policies_ranking.csv"

# Extend base episode length for env-based RL evaluation
base.MAX_STEPS = N_STEPS
if hasattr(v3, "base"):
    v3.base.MAX_STEPS = N_STEPS


# ============================================================
# Reward weights reset to 6-6 / 7-2 baseline
# This only affects evaluation reward columns, not trained policy weights.
# ============================================================
v3.W_ELECTRICITY_COST = 1.0
v3.W_HIGH_PRICE_COST = 1.0
v3.W_OCC_HOT = 80.0
v3.W_OCC_COLD = 100.0
v3.W_UNOCC_HOT = 2.0
v3.W_UNOCC_COLD = 2.0
v3.PEAK_POWER_LIMIT_KW = 1200.0
v3.W_PEAK_POWER = 0.02
v3.W_ACTION_CHANGE = 0.10
v3.W_HIGH_PRICE_SETPOINT_SHAPING = 3.0
v3.W_LOW_PRICE_PRECOOL_SHAPING = 1.0
v3.W_OCC_ZONE_MAX_GT_26 = 30.0
v3.W_OCC_ZONE_MIN_LT_20 = 40.0


# ============================================================
# Optional imports for historical / buffer / effzone environments
# ============================================================
def try_import(module_name):
    try:
        return importlib.import_module(module_name)
    except Exception as e:
        print(f"[WARN] Cannot import {module_name}: {e}")
        return None


hist = try_import("train_complex_air_ppo_sat_chw_cost_7_2_history")
buf = try_import("train_complex_air_ppo_sat_chw_cost_7_5_history_buffer")
eff = try_import("train_complex_air_ppo_sat_chw_cost_7_6_history_effzone")

for m in [hist, buf, eff]:
    if m is not None and hasattr(m, "base"):
        m.base.MAX_STEPS = N_STEPS


# ============================================================
# Model specs
# If a model zip does not exist, it will be skipped automatically.
# ============================================================
def first_existing(paths):
    for p in paths:
        p = SCRIPT_DIR / p
        if p.exists():
            return p
    return None


MODEL_SPECS = [
    {
        "case": "6-6_PPO_cost_10ep",
        "algo": "PPO",
        "env_type": "v3",
        "paths": [
            "ppo_complex_air_sat_chw_cost_v3.zip",
            "ppo_complex_air_sat_chw_cost_6_6.zip",
        ],
    },
    {
        "case": "6-8_PPO_cost_100ep",
        "algo": "PPO",
        "env_type": "v3",
        "paths": [
            "ppo_complex_air_sat_chw_cost_v5_100ep.zip",
        ],
    },
    {
        "case": "7-2_PPO_history_10ep",
        "algo": "PPO",
        "env_type": "history",
        "paths": [
            "ppo_complex_air_sat_chw_cost_7_2_history.zip",
        ],
    },
    {
        "case": "7-3_SAC_cost_10ep",
        "algo": "SAC",
        "env_type": "v3",
        "paths": [
            "sac_complex_air_sat_chw_cost_7_3.zip",
        ],
    },
    {
        "case": "7-4_SAC_history_10ep",
        "algo": "SAC",
        "env_type": "history",
        "paths": [
            "sac_complex_air_sat_chw_cost_7_4_history.zip",
        ],
    },
    {
        "case": "7-5_PPO_history_buffer_10ep",
        "algo": "PPO",
        "env_type": "buffer",
        "paths": [
            "ppo_complex_air_sat_chw_cost_7_5_history_buffer.zip",
        ],
    },
    {
        "case": "7-5_PPO_history_buffer_200ep",
        "algo": "PPO",
        "env_type": "buffer",
        "paths": [
            "ppo_complex_air_sat_chw_cost_7_5_history_buffer_200ep.zip",
        ],
    },
    {
        "case": "7-6_PPO_history_effzone_10ep",
        "algo": "PPO",
        "env_type": "effzone",
        "paths": [
            "ppo_complex_air_sat_chw_cost_7_6_history_effzone.zip",
        ],
    },
]


# ============================================================
# Helpers
# ============================================================
def c_to_k(c):
    return c + 273.15


def k_to_c(k):
    return k - 273.15


def clip(x, lo, hi):
    return float(np.clip(x, lo, hi))


def build_control_payload(ahu_sat_c=None, chw_supply_c=None):
    payload = {}

    if ahu_sat_c is None:
        for floor in base.FLOORS:
            act_key, _ = base.AHU_SAT_KEYS[floor]
            payload[act_key] = 0
    else:
        for floor in base.FLOORS:
            act_key, u_key = base.AHU_SAT_KEYS[floor]
            payload[act_key] = 1
            payload[u_key] = base.c_to_k(ahu_sat_c)

    if chw_supply_c is None:
        payload[base.CHW_SET_ACTIVATE] = 0
    else:
        payload[base.CHW_SET_ACTIVATE] = 1
        payload[base.CHW_SET_U] = base.c_to_k(chw_supply_c)

    return payload


def detect_common_keys(testid):
    print("\nQuerying metadata and detecting keys...")
    meas_meta = base.get_measurements_metadata(testid)
    first_payload = base.initialize_case(testid)

    zone_temp_keys = base.detect_zone_temperature_keys(meas_meta, first_payload)
    power_keys = base.detect_power_keys(meas_meta, first_payload)
    cold_source_power_keys, fan_power_keys, pump_power_keys, other_power_keys = base.classify_power_keys(power_keys)
    chw_supply_temp_keys, chw_return_temp_keys = base.detect_chw_temp_keys(meas_meta)

    price_times, price_values, use_boptest_price, price_point_name = base.prepare_price_series(
        testid=testid,
        start_time_s=first_payload["time"],
    )

    print("zone_temp_keys:", len(zone_temp_keys))
    print("power_keys:", len(power_keys))
    print("cold_source_power_keys:", cold_source_power_keys)
    print("fan_power_keys:", fan_power_keys)
    print("pump_power_keys:", pump_power_keys)
    print("price_point_name:", price_point_name)

    return {
        "zone_temp_keys": zone_temp_keys,
        "power_keys": power_keys,
        "cold_source_power_keys": cold_source_power_keys,
        "fan_power_keys": fan_power_keys,
        "pump_power_keys": pump_power_keys,
        "chw_supply_temp_keys": chw_supply_temp_keys,
        "chw_return_temp_keys": chw_return_temp_keys,
        "price_times": price_times,
        "price_values": price_values,
        "use_boptest_price": use_boptest_price,
        "price_point_name": price_point_name,
    }


def extract_direct_row(payload, case_name, step_index, sat_c, chw_c, keys):
    time_s = payload["time"]
    hour = base.get_hour_of_day(time_s)
    dow = base.get_day_of_week(time_s)
    occupied = base.is_occupied_complex_air(time_s)
    lower_c, upper_c = base.get_comfort_bounds(time_s)

    zone_temps_c = [base.k_to_c(payload[k]) for k in keys["zone_temp_keys"] if k in payload]
    if len(zone_temps_c) == 0:
        zone_temps_c = [np.nan]

    hot_discomfort = sum(max(0.0, t - upper_c) ** 2 for t in zone_temps_c)
    cold_discomfort = sum(max(0.0, lower_c - t) ** 2 for t in zone_temps_c)
    total_discomfort = hot_discomfort + cold_discomfort

    total_power_w = sum(float(base.safe_get(payload, k, 0.0)) for k in keys["power_keys"])
    cold_source_power_w = sum(float(base.safe_get(payload, k, 0.0)) for k in keys["cold_source_power_keys"])
    fan_power_w = sum(float(base.safe_get(payload, k, 0.0)) for k in keys["fan_power_keys"])
    pump_power_w = sum(float(base.safe_get(payload, k, 0.0)) for k in keys["pump_power_keys"])

    energy_kwh = total_power_w * STEP / 3600.0 / 1000.0
    cold_source_energy_kwh = cold_source_power_w * STEP / 3600.0 / 1000.0
    fan_energy_kwh = fan_power_w * STEP / 3600.0 / 1000.0
    pump_energy_kwh = pump_power_w * STEP / 3600.0 / 1000.0

    price_features = base.get_price_features(time_s, keys["price_times"], keys["price_values"])
    electricity_price = price_features["electricity_price"]
    electricity_cost = energy_kwh * electricity_price

    chw_sup_temps_c = [base.k_to_c(payload[k]) for k in keys["chw_supply_temp_keys"] if k in payload]
    chw_ret_temps_c = [base.k_to_c(payload[k]) for k in keys["chw_return_temp_keys"] if k in payload]

    row = {
        "case": case_name,
        "policy_type": "direct",
        "step": step_index,
        "elapsed_day": step_index // 96 + 1,
        "elapsed_hour": step_index * STEP / 3600.0,
        "time_s": time_s,
        "day_of_week": dow,
        "hour_of_day": hour,
        "occupied": int(occupied),

        "sat_setpoint_C": sat_c,
        "chw_supply_setpoint_C": chw_c,

        "zone_temp_avg_C": float(np.nanmean(zone_temps_c)),
        "zone_temp_max_C": float(np.nanmax(zone_temps_c)),
        "zone_temp_min_C": float(np.nanmin(zone_temps_c)),

        "comfort_lower_C": lower_c,
        "comfort_upper_C": upper_c,
        "temp_discomfort_K2": total_discomfort,
        "hot_discomfort_K2": hot_discomfort,
        "cold_discomfort_K2": cold_discomfort,
        "comfort_violation": int(total_discomfort > 0),

        "total_hvac_power_W": total_power_w,
        "cold_source_power_W_sum": cold_source_power_w,
        "fan_power_W_sum": fan_power_w,
        "pump_power_W_sum": pump_power_w,

        "energy_kWh": energy_kwh,
        "cold_source_energy_kWh": cold_source_energy_kwh,
        "fan_energy_kWh": fan_energy_kwh,
        "pump_energy_kWh": pump_energy_kwh,

        "electricity_price": electricity_price,
        "electricity_cost": electricity_cost,
        "high_price_flag": price_features["high_price_flag"],
        "high_price_threshold": price_features["high_price_threshold"],
        "time_to_next_high_price_h": price_features["time_to_next_high_price_h"],

        "measured_chw_supply_temp_C": np.nan if len(chw_sup_temps_c) == 0 else float(np.mean(chw_sup_temps_c)),
        "measured_chw_return_temp_C": np.nan if len(chw_ret_temps_c) == 0 else float(np.mean(chw_ret_temps_c)),

        "shield_applied": 0,
        "shield_reason": "none",
        "reward": np.nan,
    }

    return row


# ============================================================
# Direct policies: fixed and simple rule-based
# ============================================================
def fixed_policy(sat_c, chw_c):
    def _policy(payload, current_sat, current_chw, keys):
        return sat_c, chw_c
    return _policy


def rule_based_policy(payload, current_sat, current_chw, keys):
    """
    Simple engineering rule-based baseline.
    You can replace this part with your previous 6-2 rule logic if needed.
    """
    time_s = payload["time"]
    occupied = base.is_occupied_complex_air(time_s)

    zone_temps_c = [base.k_to_c(payload[k]) for k in keys["zone_temp_keys"] if k in payload]
    zone_max = max(zone_temps_c)
    zone_min = min(zone_temps_c)
    zone_avg = float(np.mean(zone_temps_c))

    price_features = base.get_price_features(time_s, keys["price_times"], keys["price_values"])
    high_price = price_features["high_price_flag"] == 1
    time_to_peak_h = price_features["time_to_next_high_price_h"]

    sat = current_sat
    chw = current_chw

    if not occupied:
        # Non-occupied: relaxed cooling
        sat = min(20.0, sat + 0.5)
        chw = min(15.0, chw + 0.5)
    else:
        # Comfort protection first
        if zone_max > 25.8:
            sat -= 0.5
            chw -= 0.5
        elif zone_min < 20.4:
            sat += 0.5
            chw += 0.5
        else:
            # Demand response logic
            if high_price and zone_max < 25.3 and zone_min > 20.6:
                sat += 0.5
                chw += 0.5
            elif (not high_price) and time_to_peak_h <= 4.0 and zone_avg > 22.8 and zone_min > 20.5:
                sat -= 0.5
                chw -= 0.5
            else:
                # Mild drift to efficient static region
                if sat < 18.0:
                    sat += 0.25
                elif sat > 18.5:
                    sat -= 0.25

                if chw < 14.0:
                    chw += 0.25
                elif chw > 14.5:
                    chw -= 0.25

    sat = clip(sat, 16.0, 20.0)
    chw = clip(chw, 12.0, 15.0)

    return sat, chw


def run_direct_case(testid, case_name, policy_func, keys, init_sat=18.0, init_chw=14.0):
    print("\n====================================================")
    print(f"Running direct 14-day case: {case_name}")
    print("====================================================")

    payload = base.initialize_case(testid)
    current_sat = init_sat
    current_chw = init_chw

    rows = []

    for i in range(N_STEPS):
        current_sat, current_chw = policy_func(payload, current_sat, current_chw, keys)
        control_payload = build_control_payload(current_sat, current_chw)
        payload = base.advance_case(testid, control_payload)

        row = extract_direct_row(
            payload=payload,
            case_name=case_name,
            step_index=i,
            sat_c=current_sat,
            chw_c=current_chw,
            keys=keys,
        )
        rows.append(row)

        if i % 96 == 0:
            print(
                f"day {row['elapsed_day']:02d}, "
                f"dow={row['day_of_week']}, hour={row['hour_of_day']:.1f}, "
                f"occ={row['occupied']}, price={row['electricity_price']:.4f}, "
                f"SAT={current_sat:.2f}, CHW={current_chw:.2f}, "
                f"Tz_max={row['zone_temp_max_C']:.2f}, "
                f"Tz_min={row['zone_temp_min_C']:.2f}, "
                f"Ptot={row['total_hvac_power_W']:.1f}"
            )

        if i > 0 and i % (96 * 2) == 0:
            pd.DataFrame(rows).to_csv(SCRIPT_DIR / f"tmp_{case_name}_14days.csv", index=False, encoding="utf-8-sig")

    return rows


# ============================================================
# RL environments
# ============================================================
def make_rl_env(env_type):
    if env_type == "v3":
        env = v3.ComplexAirCostPPOEnv()
    elif env_type == "history":
        if hist is None:
            raise RuntimeError("History env module is not available.")
        env = hist.ComplexAirCostPPOEnvHistory()
    elif env_type == "buffer":
        if buf is None:
            raise RuntimeError("Buffer env module is not available.")
        env = buf.ComplexAirCostPPOEnvHistoryBuffer()
    elif env_type == "effzone":
        if eff is None:
            raise RuntimeError("Effzone env module is not available.")
        env = eff.ComplexAirCostPPOEnvHistoryEffZone()
    else:
        raise ValueError(f"Unknown env_type: {env_type}")

    # Make 14-day evaluation possible even if env stores max_steps internally.
    if hasattr(env, "max_steps"):
        env.max_steps = N_STEPS
    if hasattr(env, "MAX_STEPS"):
        env.MAX_STEPS = N_STEPS

    return env


def standardize_rl_row(case_name, algo, env_type, step_index, action, reward, info):
    sat = info.get("sat_setpoint_C", info.get("ahu_sat_setpoint_C", np.nan))
    chw = info.get("chw_supply_setpoint_C", info.get("chw_setpoint_C", np.nan))

    row = {
        "case": case_name,
        "policy_type": algo,
        "env_type": env_type,
        "step": step_index,
        "elapsed_day": step_index // 96 + 1,
        "elapsed_hour": step_index * STEP / 3600.0,

        "reward": reward,
        "action_sat": float(np.asarray(action)[0]),
        "action_chw": float(np.asarray(action)[1]),

        "sat_setpoint_C": sat,
        "chw_supply_setpoint_C": chw,

        **info,
    }

    # Ensure common columns exist
    if "time_s" not in row and "time" in row:
        row["time_s"] = row["time"]

    if "energy_kWh" not in row and "total_hvac_power_W" in row:
        row["energy_kWh"] = row["total_hvac_power_W"] * STEP / 3600.0 / 1000.0

    if "electricity_cost" not in row and "energy_kWh" in row and "electricity_price" in row:
        row["electricity_cost"] = row["energy_kWh"] * row["electricity_price"]

    return row


def run_rl_model_case(spec):
    model_path = first_existing(spec["paths"])
    if model_path is None:
        print(f"[SKIP] {spec['case']}: model file not found.")
        return []

    print("\n====================================================")
    print(f"Running RL 14-day case: {spec['case']}")
    print(f"Algorithm: {spec['algo']}")
    print(f"Env type : {spec['env_type']}")
    print(f"Model    : {model_path}")
    print("====================================================")

    env = make_rl_env(spec["env_type"])

    if spec["algo"] == "PPO":
        model = PPO.load(str(model_path), env=env, device="cpu")
    elif spec["algo"] == "SAC":
        model = SAC.load(str(model_path), env=env, device="cpu")
    else:
        raise ValueError(f"Unknown algo: {spec['algo']}")

    obs, info = env.reset()
    rows = []

    for i in range(N_STEPS):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        row = standardize_rl_row(
            case_name=spec["case"],
            algo=spec["algo"],
            env_type=spec["env_type"],
            step_index=i,
            action=action,
            reward=reward,
            info=info,
        )

        rows.append(row)

        if i % 96 == 0:
            print(
                f"day {row['elapsed_day']:02d}, "
                f"dow={row.get('day_of_week', np.nan)}, "
                f"hour={row.get('hour_of_day', np.nan):.1f}, "
                f"occ={row.get('occupied', np.nan)}, "
                f"price={row.get('electricity_price', np.nan):.4f}, "
                f"SAT={row.get('sat_setpoint_C', np.nan):.2f}, "
                f"CHW={row.get('chw_supply_setpoint_C', np.nan):.2f}, "
                f"shield={row.get('shield_applied', np.nan)}, "
                f"Tz_max={row.get('zone_temp_max_C', np.nan):.2f}, "
                f"Tz_min={row.get('zone_temp_min_C', np.nan):.2f}, "
                f"Ptot={row.get('total_hvac_power_W', np.nan):.1f}"
            )

        if i > 0 and i % (96 * 2) == 0:
            pd.DataFrame(rows).to_csv(SCRIPT_DIR / f"tmp_{spec['case']}_14days.csv", index=False, encoding="utf-8-sig")

        # If an env still terminates early, continue by warning and breaking.
        if terminated or truncated:
            if i < N_STEPS - 1:
                print(f"[WARN] {spec['case']} terminated early at step {i}.")
            break

    return rows


# ============================================================
# Summary
# ============================================================
def make_summary(df):
    rows = []

    for case, g in df.groupby("case"):
        occ = g[g["occupied"] == 1] if "occupied" in g.columns else g.iloc[0:0]
        unocc = g[g["occupied"] == 0] if "occupied" in g.columns else g.iloc[0:0]
        high = g[g["high_price_flag"] == 1] if "high_price_flag" in g.columns else g.iloc[0:0]
        non_high = g[g["high_price_flag"] == 0] if "high_price_flag" in g.columns else g.iloc[0:0]

        total_energy = g["energy_kWh"].sum()
        total_cost = g["electricity_cost"].sum()

        row = {
            "case": case,
            "policy_type": g["policy_type"].iloc[0] if "policy_type" in g.columns else "",

            "total_steps": len(g),
            "duration_days": len(g) * STEP / 3600.0 / 24.0,

            "total_energy_kWh": total_energy,
            "occupied_energy_kWh": occ["energy_kWh"].sum() if len(occ) else np.nan,
            "unoccupied_energy_kWh": unocc["energy_kWh"].sum() if len(unocc) else np.nan,

            "high_price_energy_kWh": high["energy_kWh"].sum() if len(high) else np.nan,
            "non_high_price_energy_kWh": non_high["energy_kWh"].sum() if len(non_high) else np.nan,

            "total_electricity_cost": total_cost,
            "occupied_electricity_cost": occ["electricity_cost"].sum() if len(occ) else np.nan,
            "unoccupied_electricity_cost": unocc["electricity_cost"].sum() if len(unocc) else np.nan,

            "high_price_electricity_cost": high["electricity_cost"].sum() if len(high) else np.nan,
            "non_high_price_electricity_cost": non_high["electricity_cost"].sum() if len(non_high) else np.nan,

            "avg_effective_price": total_cost / total_energy if total_energy > 0 else np.nan,

            "total_cold_source_energy_kWh": g["cold_source_energy_kWh"].sum() if "cold_source_energy_kWh" in g.columns else np.nan,
            "total_fan_energy_kWh": g["fan_energy_kWh"].sum() if "fan_energy_kWh" in g.columns else np.nan,
            "total_pump_energy_kWh": g["pump_energy_kWh"].sum() if "pump_energy_kWh" in g.columns else np.nan,

            "total_discomfort": g["temp_discomfort_K2"].sum() if "temp_discomfort_K2" in g.columns else np.nan,
            "occupied_discomfort": occ["temp_discomfort_K2"].sum() if len(occ) and "temp_discomfort_K2" in occ.columns else np.nan,
            "occupied_hot_discomfort": occ["hot_discomfort_K2"].sum() if len(occ) and "hot_discomfort_K2" in occ.columns else np.nan,
            "occupied_cold_discomfort": occ["cold_discomfort_K2"].sum() if len(occ) and "cold_discomfort_K2" in occ.columns else np.nan,
            "occupied_violation_hours": ((occ["temp_discomfort_K2"] > 0).sum() * STEP / 3600.0) if len(occ) and "temp_discomfort_K2" in occ.columns else np.nan,

            "occupied_max_zone_temp_C": occ["zone_temp_max_C"].max() if len(occ) and "zone_temp_max_C" in occ.columns else np.nan,
            "occupied_min_zone_temp_C": occ["zone_temp_min_C"].min() if len(occ) and "zone_temp_min_C" in occ.columns else np.nan,
            "all_day_max_zone_temp_C": g["zone_temp_max_C"].max() if "zone_temp_max_C" in g.columns else np.nan,
            "all_day_min_zone_temp_C": g["zone_temp_min_C"].min() if "zone_temp_min_C" in g.columns else np.nan,

            "mean_sat_C": g["sat_setpoint_C"].mean() if "sat_setpoint_C" in g.columns else np.nan,
            "mean_chw_supply_setpoint_C": g["chw_supply_setpoint_C"].mean() if "chw_supply_setpoint_C" in g.columns else np.nan,

            "mean_sat_high_price_C": high["sat_setpoint_C"].mean() if len(high) and "sat_setpoint_C" in high.columns else np.nan,
            "mean_sat_non_high_price_C": non_high["sat_setpoint_C"].mean() if len(non_high) and "sat_setpoint_C" in non_high.columns else np.nan,
            "mean_chw_high_price_C": high["chw_supply_setpoint_C"].mean() if len(high) and "chw_supply_setpoint_C" in high.columns else np.nan,
            "mean_chw_non_high_price_C": non_high["chw_supply_setpoint_C"].mean() if len(non_high) and "chw_supply_setpoint_C" in non_high.columns else np.nan,

            "shield_applied_count": g["shield_applied"].sum() if "shield_applied" in g.columns else np.nan,
            "shield_applied_ratio": g["shield_applied"].mean() if "shield_applied" in g.columns else np.nan,
            "occupied_shield_applied_count": occ["shield_applied"].sum() if len(occ) and "shield_applied" in occ.columns else np.nan,
            "occupied_shield_applied_ratio": occ["shield_applied"].mean() if len(occ) and "shield_applied" in occ.columns else np.nan,

            "mean_total_hvac_power_W": g["total_hvac_power_W"].mean() if "total_hvac_power_W" in g.columns else np.nan,
            "max_total_hvac_power_W": g["total_hvac_power_W"].max() if "total_hvac_power_W" in g.columns else np.nan,
            "max_high_price_power_W": high["total_hvac_power_W"].max() if len(high) and "total_hvac_power_W" in high.columns else np.nan,

            "high_price_energy_ratio": high["energy_kWh"].sum() / total_energy if len(high) and total_energy > 0 else np.nan,
            "high_price_cost_ratio": high["electricity_cost"].sum() / total_cost if len(high) and total_cost > 0 else np.nan,
        }

        rows.append(row)

    summary = pd.DataFrame(rows)
    summary["rank_by_cost"] = summary["total_electricity_cost"].rank(method="min")
    summary["rank_by_energy"] = summary["total_energy_kWh"].rank(method="min")
    summary["rank_by_occupied_discomfort"] = summary["occupied_discomfort"].rank(method="min")
    return summary.sort_values("total_electricity_cost").reset_index(drop=True)


def make_daily_summary(df):
    rows = []

    for (case, day), g in df.groupby(["case", "elapsed_day"]):
        occ = g[g["occupied"] == 1] if "occupied" in g.columns else g.iloc[0:0]
        high = g[g["high_price_flag"] == 1] if "high_price_flag" in g.columns else g.iloc[0:0]

        rows.append({
            "case": case,
            "elapsed_day": day,
            "policy_type": g["policy_type"].iloc[0] if "policy_type" in g.columns else "",
            "total_energy_kWh": g["energy_kWh"].sum(),
            "total_electricity_cost": g["electricity_cost"].sum(),
            "high_price_energy_kWh": high["energy_kWh"].sum() if len(high) else np.nan,
            "high_price_electricity_cost": high["electricity_cost"].sum() if len(high) else np.nan,
            "occupied_discomfort": occ["temp_discomfort_K2"].sum() if len(occ) and "temp_discomfort_K2" in occ.columns else np.nan,
            "occupied_violation_hours": ((occ["temp_discomfort_K2"] > 0).sum() * STEP / 3600.0) if len(occ) and "temp_discomfort_K2" in occ.columns else np.nan,
            "shield_applied_count": g["shield_applied"].sum() if "shield_applied" in g.columns else np.nan,
            "occupied_max_zone_temp_C": occ["zone_temp_max_C"].max() if len(occ) and "zone_temp_max_C" in occ.columns else np.nan,
            "occupied_min_zone_temp_C": occ["zone_temp_min_C"].min() if len(occ) and "zone_temp_min_C" in occ.columns else np.nan,
            "mean_sat_C": g["sat_setpoint_C"].mean() if "sat_setpoint_C" in g.columns else np.nan,
            "mean_chw_supply_setpoint_C": g["chw_supply_setpoint_C"].mean() if "chw_supply_setpoint_C" in g.columns else np.nan,
        })

    return pd.DataFrame(rows)


# ============================================================
# Main
# ============================================================
def main():
    print("\n====================================================")
    print("8-1: 14-day evaluation for fixed, rule-based and RL models")
    print("====================================================")
    print("N_DAYS =", N_DAYS)
    print("N_STEPS =", N_STEPS)

    if base.RESET_BOPTEST_BEFORE_SELECT:
        base.reset_boptest_services()

    if not base.wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready.")

    all_rows = []

    # --------------------------------------------------------
    # Direct baselines
    # --------------------------------------------------------
    print("\nSelecting testcase for direct baselines...")
    testid = base.select_testcase(max_retries=2)
    base.set_step(testid)
    base.set_scenario(testid)
    keys = detect_common_keys(testid)

    direct_cases = [
        ("fixed_SAT18_CHW14", fixed_policy(18.0, 14.0)),
        ("fixed_SAT18_CHW12", fixed_policy(18.0, 12.0)),
        ("fixed_SAT20_CHW15", fixed_policy(20.0, 15.0)),
        ("rule_based_simple", rule_based_policy),
    ]

    for case_name, policy_func in direct_cases:
        rows = run_direct_case(
            testid=testid,
            case_name=case_name,
            policy_func=policy_func,
            keys=keys,
            init_sat=18.0,
            init_chw=14.0,
        )
        all_rows.extend(rows)
        pd.DataFrame(all_rows).to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")

    # --------------------------------------------------------
    # RL model cases
    # --------------------------------------------------------
    for spec in MODEL_SPECS:
        try:
            rows = run_rl_model_case(spec)
            all_rows.extend(rows)
            pd.DataFrame(all_rows).to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")
        except Exception as e:
            print(f"[ERROR] Failed to run {spec['case']}: {e}")

    # --------------------------------------------------------
    # Save summaries
    # --------------------------------------------------------
    df = pd.DataFrame(all_rows)
    summary = make_summary(df)
    daily = make_daily_summary(df)

    ranking_cols = [
        "case",
        "policy_type",
        "total_energy_kWh",
        "total_electricity_cost",
        "high_price_energy_kWh",
        "high_price_electricity_cost",
        "avg_effective_price",
        "total_cold_source_energy_kWh",
        "total_fan_energy_kWh",
        "occupied_discomfort",
        "occupied_violation_hours",
        "shield_applied_count",
        "occupied_shield_applied_ratio",
        "mean_sat_C",
        "mean_chw_supply_setpoint_C",
        "mean_sat_high_price_C",
        "mean_sat_non_high_price_C",
        "mean_chw_high_price_C",
        "mean_chw_non_high_price_C",
        "rank_by_cost",
        "rank_by_energy",
        "rank_by_occupied_discomfort",
    ]
    ranking_cols = [c for c in ranking_cols if c in summary.columns]
    ranking = summary[ranking_cols].copy().sort_values("total_electricity_cost")

    df.to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")
    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    daily.to_csv(OUT_DAILY, index=False, encoding="utf-8-sig")
    ranking.to_csv(OUT_RANKING, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("14-day evaluation finished.")
    print("Saved files:")
    print(OUT_DETAIL)
    print(OUT_SUMMARY)
    print(OUT_DAILY)
    print(OUT_RANKING)
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 320)
    print("\nRanking by total electricity cost:")
    print(ranking)


if __name__ == "__main__":
    main()