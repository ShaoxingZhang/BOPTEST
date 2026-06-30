from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

import train_complex_air_ppo_sat_chw as base


# ============================================================
# 8-3: Occupancy-aware fixed setpoint scan
#
# Purpose:
#   Compare all-day fixed SAT18+CHW14 with segmented fixed schedules:
#       occupied        : SAT_occ, CHW_occ
#       unoccupied_far  : SAT_unocc, CHW_unocc
#       recovery        : SAT_rec, CHW_rec
#
# Evaluation:
#   3 days, 15-min control step, same BOPTEST complex_air case.
#
# Main question:
#   If the fixed baseline also uses unoccupied relaxation,
#   can it beat all-day fixed SAT18+CHW14?
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

N_DAYS = 3
N_STEPS = N_DAYS * 24 * 4
STEP = base.STEP

# Whether to delete old outputs and rerun all cases
OVERWRITE_OUTPUTS = True

OUT_DETAIL = SCRIPT_DIR / "scan_8_3_occupancy_fixed_detail.csv"
OUT_SUMMARY = SCRIPT_DIR / "scan_8_3_occupancy_fixed_summary.csv"
OUT_RANKING = SCRIPT_DIR / "scan_8_3_occupancy_fixed_ranking.csv"
OUT_DAILY = SCRIPT_DIR / "scan_8_3_occupancy_fixed_daily.csv"


# ============================================================
# Scan grid
# ============================================================
# Normal occupied operation
SAT_OCC_LIST = [17.0, 18.0, 19.0]
CHW_OCC_LIST = [13.0, 14.0, 15.0]

# Relaxed unoccupied operation
SAT_UNOCC_LIST = [20.0, 22.0, 24.0, 26.0]
CHW_UNOCC_LIST = [15.0, 17.0, 19.0, 20.0]

# Recovery is fixed in this first scan.
# Later you can scan SAT_REC / CHW_REC / RECOVERY_HOURS in 8-4.
SAT_REC_C = 18.0
CHW_REC_C = 14.0
RECOVERY_HOURS = 2.5

# Comfort evaluation bounds
OCC_LOWER_C = 20.0
OCC_UPPER_C = 26.0

UNOCC_LOWER_C = 18.0
UNOCC_UPPER_C = 30.0

# Additional recovery guard diagnostic
RECOVERY_GUARD_C = 25.5


print("\n====================================================")
print("8-3: Occupancy-aware fixed setpoint scan")
print("N_DAYS =", N_DAYS)
print("N_STEPS =", N_STEPS)
print("Control step =", STEP, "s")
print("Occupied SAT list:", SAT_OCC_LIST)
print("Occupied CHW list:", CHW_OCC_LIST)
print("Unoccupied SAT list:", SAT_UNOCC_LIST)
print("Unoccupied CHW list:", CHW_UNOCC_LIST)
print("Recovery fixed: SAT =", SAT_REC_C, "CHW =", CHW_REC_C, "hours =", RECOVERY_HOURS)
print("Total segmented combinations =", len(SAT_OCC_LIST) * len(CHW_OCC_LIST) * len(SAT_UNOCC_LIST) * len(CHW_UNOCC_LIST))
print("====================================================")


# ============================================================
# Utility functions
# ============================================================
def safe_case_name(x):
    return str(x).replace(".", "p")


def c_to_k(c):
    return c + 273.15


def get_eval_comfort_bounds(time_s):
    if base.is_occupied_complex_air(time_s):
        return OCC_LOWER_C, OCC_UPPER_C
    return UNOCC_LOWER_C, UNOCC_UPPER_C


def get_time_to_next_occupied_h(time_s, max_search_days=7):
    """
    Search forward with 15-min resolution.
    Returns 0 if currently occupied.
    """
    if base.is_occupied_complex_air(time_s):
        return 0.0

    max_steps = max_search_days * 24 * 4
    for i in range(1, max_steps + 1):
        t = time_s + i * STEP
        if base.is_occupied_complex_air(t):
            return i * STEP / 3600.0

    return 999.0


def get_operation_mode(time_s, recovery_hours=RECOVERY_HOURS):
    occupied = base.is_occupied_complex_air(time_s)
    t_next_occ_h = get_time_to_next_occupied_h(time_s)

    if occupied:
        return "occupied", t_next_occ_h

    if t_next_occ_h <= recovery_hours:
        return "recovery", t_next_occ_h

    return "unoccupied_far", t_next_occ_h


def build_control_payload(ahu_sat_c, chw_supply_c):
    payload = {}

    for floor in base.FLOORS:
        act_key, u_key = base.AHU_SAT_KEYS[floor]
        payload[act_key] = 1
        payload[u_key] = base.c_to_k(ahu_sat_c)

    payload[base.CHW_SET_ACTIVATE] = 1
    payload[base.CHW_SET_U] = base.c_to_k(chw_supply_c)

    return payload


def detect_keys(testid):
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
        "price_point_name": price_point_name,
    }


def extract_row(payload, case_name, step_i, sat_c, chw_c, mode_for_action, time_to_next_occupied_h, params, keys):
    time_s = payload["time"]
    hour = base.get_hour_of_day(time_s)
    dow = base.get_day_of_week(time_s)

    occupied = base.is_occupied_complex_air(time_s)
    lower_c, upper_c = get_eval_comfort_bounds(time_s)

    mode_after, time_to_next_occupied_after_h = get_operation_mode(time_s)

    zone_temps_c = [
        base.k_to_c(payload[k])
        for k in keys["zone_temp_keys"]
        if k in payload
    ]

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

    price_features = base.get_price_features(
        time_s,
        keys["price_times"],
        keys["price_values"],
    )

    electricity_price = price_features["electricity_price"]
    electricity_cost = energy_kwh * electricity_price

    chw_sup_temps_c = [
        base.k_to_c(payload[k])
        for k in keys["chw_supply_temp_keys"]
        if k in payload
    ]

    chw_ret_temps_c = [
        base.k_to_c(payload[k])
        for k in keys["chw_return_temp_keys"]
        if k in payload
    ]

    recovery_guard_violation = int(
        mode_after == "recovery" and np.nanmax(zone_temps_c) > RECOVERY_GUARD_C
    )

    row = {
        "case": case_name,
        "policy_type": params["policy_type"],

        "step": step_i,
        "elapsed_day": step_i // 96 + 1,
        "elapsed_hour": step_i * STEP / 3600.0,

        "time_s": time_s,
        "day_of_week": dow,
        "hour_of_day": hour,

        "mode_for_action": mode_for_action,
        "mode_after": mode_after,
        "occupied": int(occupied),
        "time_to_next_occupied_h": time_to_next_occupied_h,
        "time_to_next_occupied_after_h": time_to_next_occupied_after_h,

        "sat_setpoint_C": sat_c,
        "chw_supply_setpoint_C": chw_c,

        "sat_occ_C": params.get("sat_occ_C", np.nan),
        "chw_occ_C": params.get("chw_occ_C", np.nan),
        "sat_unocc_C": params.get("sat_unocc_C", np.nan),
        "chw_unocc_C": params.get("chw_unocc_C", np.nan),
        "sat_rec_C": params.get("sat_rec_C", np.nan),
        "chw_rec_C": params.get("chw_rec_C", np.nan),
        "recovery_hours": params.get("recovery_hours", np.nan),

        "zone_temp_avg_C": float(np.nanmean(zone_temps_c)),
        "zone_temp_max_C": float(np.nanmax(zone_temps_c)),
        "zone_temp_min_C": float(np.nanmin(zone_temps_c)),

        "comfort_lower_C": lower_c,
        "comfort_upper_C": upper_c,
        "temp_discomfort_K2": total_discomfort,
        "hot_discomfort_K2": hot_discomfort,
        "cold_discomfort_K2": cold_discomfort,
        "comfort_violation": int(total_discomfort > 0),

        "recovery_guard_violation": recovery_guard_violation,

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
    }

    return row


# ============================================================
# Policy definitions
# ============================================================
def all_day_fixed_policy(sat_c, chw_c):
    params = {
        "policy_type": "all_day_fixed",
        "sat_occ_C": sat_c,
        "chw_occ_C": chw_c,
        "sat_unocc_C": sat_c,
        "chw_unocc_C": chw_c,
        "sat_rec_C": sat_c,
        "chw_rec_C": chw_c,
        "recovery_hours": 0.0,
    }

    case_name = f"all_day_fixed_SAT{safe_case_name(sat_c)}_CHW{safe_case_name(chw_c)}"

    def policy(payload):
        time_s = payload["time"]
        mode, t_next_occ_h = get_operation_mode(time_s)
        return sat_c, chw_c, mode, t_next_occ_h

    return case_name, policy, params


def segmented_fixed_policy(sat_occ, chw_occ, sat_unocc, chw_unocc, sat_rec=SAT_REC_C, chw_rec=CHW_REC_C, recovery_hours=RECOVERY_HOURS):
    params = {
        "policy_type": "segmented_fixed",
        "sat_occ_C": sat_occ,
        "chw_occ_C": chw_occ,
        "sat_unocc_C": sat_unocc,
        "chw_unocc_C": chw_unocc,
        "sat_rec_C": sat_rec,
        "chw_rec_C": chw_rec,
        "recovery_hours": recovery_hours,
    }

    case_name = (
        f"seg_occSAT{safe_case_name(sat_occ)}_occCHW{safe_case_name(chw_occ)}"
        f"_unoccSAT{safe_case_name(sat_unocc)}_unoccCHW{safe_case_name(chw_unocc)}"
        f"_recSAT{safe_case_name(sat_rec)}_recCHW{safe_case_name(chw_rec)}"
        f"_rech{safe_case_name(recovery_hours)}"
    )

    def policy(payload):
        time_s = payload["time"]
        mode, t_next_occ_h = get_operation_mode(time_s, recovery_hours=recovery_hours)

        if mode == "occupied":
            return sat_occ, chw_occ, mode, t_next_occ_h

        if mode == "recovery":
            return sat_rec, chw_rec, mode, t_next_occ_h

        return sat_unocc, chw_unocc, mode, t_next_occ_h

    return case_name, policy, params


# ============================================================
# Running one case
# ============================================================
def run_case(testid, case_name, policy, params, keys):
    payload = base.initialize_case(testid)

    rows = []

    for i in range(N_STEPS):
        sat_c, chw_c, mode_for_action, time_to_next_occupied_h = policy(payload)

        control_payload = build_control_payload(sat_c, chw_c)
        payload = base.advance_case(testid, control_payload)

        row = extract_row(
            payload=payload,
            case_name=case_name,
            step_i=i,
            sat_c=sat_c,
            chw_c=chw_c,
            mode_for_action=mode_for_action,
            time_to_next_occupied_h=time_to_next_occupied_h,
            params=params,
            keys=keys,
        )

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# Summary
# ============================================================
def summarize_case(df_case):
    g = df_case.copy()

    occ = g[g["occupied"] == 1]
    unocc = g[g["occupied"] == 0]

    unocc_far = g[g["mode_after"] == "unoccupied_far"]
    recovery = g[g["mode_after"] == "recovery"]
    high = g[g["high_price_flag"] == 1]
    non_high = g[g["high_price_flag"] == 0]

    total_energy = g["energy_kWh"].sum()
    total_cost = g["electricity_cost"].sum()

    def safe_sum(frame, col):
        return frame[col].sum() if len(frame) and col in frame.columns else 0.0

    def safe_mean(frame, col):
        return frame[col].mean() if len(frame) and col in frame.columns else np.nan

    def safe_max(frame, col):
        return frame[col].max() if len(frame) and col in frame.columns else np.nan

    def safe_min(frame, col):
        return frame[col].min() if len(frame) and col in frame.columns else np.nan

    summary = {
        "case": g["case"].iloc[0],
        "policy_type": g["policy_type"].iloc[0],

        "sat_occ_C": g["sat_occ_C"].iloc[0],
        "chw_occ_C": g["chw_occ_C"].iloc[0],
        "sat_unocc_C": g["sat_unocc_C"].iloc[0],
        "chw_unocc_C": g["chw_unocc_C"].iloc[0],
        "sat_rec_C": g["sat_rec_C"].iloc[0],
        "chw_rec_C": g["chw_rec_C"].iloc[0],
        "recovery_hours": g["recovery_hours"].iloc[0],

        "total_steps": len(g),
        "duration_days": len(g) * STEP / 3600.0 / 24.0,

        "occupied_steps": len(occ),
        "unoccupied_steps": len(unocc),
        "unoccupied_far_steps": len(unocc_far),
        "recovery_steps": len(recovery),

        "total_energy_kWh": total_energy,
        "occupied_energy_kWh": safe_sum(occ, "energy_kWh"),
        "unoccupied_energy_kWh": safe_sum(unocc, "energy_kWh"),
        "unoccupied_far_energy_kWh": safe_sum(unocc_far, "energy_kWh"),
        "recovery_energy_kWh": safe_sum(recovery, "energy_kWh"),

        "total_electricity_cost": total_cost,
        "occupied_electricity_cost": safe_sum(occ, "electricity_cost"),
        "unoccupied_electricity_cost": safe_sum(unocc, "electricity_cost"),
        "unoccupied_far_electricity_cost": safe_sum(unocc_far, "electricity_cost"),
        "recovery_electricity_cost": safe_sum(recovery, "electricity_cost"),

        "high_price_energy_kWh": safe_sum(high, "energy_kWh"),
        "high_price_electricity_cost": safe_sum(high, "electricity_cost"),
        "non_high_price_energy_kWh": safe_sum(non_high, "energy_kWh"),
        "non_high_price_electricity_cost": safe_sum(non_high, "electricity_cost"),

        "avg_effective_price": total_cost / total_energy if total_energy > 0 else np.nan,

        "total_cold_source_energy_kWh": g["cold_source_energy_kWh"].sum(),
        "total_fan_energy_kWh": g["fan_energy_kWh"].sum(),
        "total_pump_energy_kWh": g["pump_energy_kWh"].sum(),

        "occupied_discomfort": safe_sum(occ, "temp_discomfort_K2"),
        "occupied_hot_discomfort": safe_sum(occ, "hot_discomfort_K2"),
        "occupied_cold_discomfort": safe_sum(occ, "cold_discomfort_K2"),
        "occupied_violation_hours": ((occ["temp_discomfort_K2"] > 0).sum() * STEP / 3600.0) if len(occ) else 0.0,

        "unoccupied_discomfort": safe_sum(unocc, "temp_discomfort_K2"),
        "unoccupied_violation_hours": ((unocc["temp_discomfort_K2"] > 0).sum() * STEP / 3600.0) if len(unocc) else 0.0,

        "recovery_guard_violation_hours": (g["recovery_guard_violation"].sum() * STEP / 3600.0),

        "occupied_max_zone_temp_C": safe_max(occ, "zone_temp_max_C"),
        "occupied_min_zone_temp_C": safe_min(occ, "zone_temp_min_C"),
        "unoccupied_max_zone_temp_C": safe_max(unocc, "zone_temp_max_C"),
        "unoccupied_mean_zone_temp_C": safe_mean(unocc, "zone_temp_avg_C"),
        "unoccupied_far_max_zone_temp_C": safe_max(unocc_far, "zone_temp_max_C"),
        "unoccupied_far_mean_zone_temp_C": safe_mean(unocc_far, "zone_temp_avg_C"),
        "recovery_max_zone_temp_C": safe_max(recovery, "zone_temp_max_C"),

        "mean_sat_C": g["sat_setpoint_C"].mean(),
        "mean_chw_supply_setpoint_C": g["chw_supply_setpoint_C"].mean(),

        "mean_sat_occupied_C": safe_mean(occ, "sat_setpoint_C"),
        "mean_chw_occupied_C": safe_mean(occ, "chw_supply_setpoint_C"),
        "mean_sat_unoccupied_C": safe_mean(unocc, "sat_setpoint_C"),
        "mean_chw_unoccupied_C": safe_mean(unocc, "chw_supply_setpoint_C"),
        "mean_sat_unoccupied_far_C": safe_mean(unocc_far, "sat_setpoint_C"),
        "mean_chw_unoccupied_far_C": safe_mean(unocc_far, "chw_supply_setpoint_C"),
        "mean_sat_recovery_C": safe_mean(recovery, "sat_setpoint_C"),
        "mean_chw_recovery_C": safe_mean(recovery, "chw_supply_setpoint_C"),

        "mean_sat_high_price_C": safe_mean(high, "sat_setpoint_C"),
        "mean_chw_high_price_C": safe_mean(high, "chw_supply_setpoint_C"),
        "mean_sat_non_high_price_C": safe_mean(non_high, "sat_setpoint_C"),
        "mean_chw_non_high_price_C": safe_mean(non_high, "chw_supply_setpoint_C"),

        "max_total_hvac_power_W": g["total_hvac_power_W"].max(),
        "mean_total_hvac_power_W": g["total_hvac_power_W"].mean(),

        "high_price_energy_ratio": safe_sum(high, "energy_kWh") / total_energy if total_energy > 0 else np.nan,
        "high_price_cost_ratio": safe_sum(high, "electricity_cost") / total_cost if total_cost > 0 else np.nan,
    }

    return summary


def summarize_daily(df_case):
    rows = []

    for day, g in df_case.groupby("elapsed_day"):
        occ = g[g["occupied"] == 1]
        unocc = g[g["occupied"] == 0]
        high = g[g["high_price_flag"] == 1]

        rows.append({
            "case": g["case"].iloc[0],
            "elapsed_day": day,
            "policy_type": g["policy_type"].iloc[0],

            "total_energy_kWh": g["energy_kWh"].sum(),
            "total_electricity_cost": g["electricity_cost"].sum(),

            "occupied_energy_kWh": occ["energy_kWh"].sum() if len(occ) else 0.0,
            "unoccupied_energy_kWh": unocc["energy_kWh"].sum() if len(unocc) else 0.0,

            "high_price_energy_kWh": high["energy_kWh"].sum() if len(high) else 0.0,
            "high_price_electricity_cost": high["electricity_cost"].sum() if len(high) else 0.0,

            "occupied_discomfort": occ["temp_discomfort_K2"].sum() if len(occ) else 0.0,
            "occupied_violation_hours": ((occ["temp_discomfort_K2"] > 0).sum() * STEP / 3600.0) if len(occ) else 0.0,

            "unoccupied_max_zone_temp_C": unocc["zone_temp_max_C"].max() if len(unocc) else np.nan,
            "occupied_max_zone_temp_C": occ["zone_temp_max_C"].max() if len(occ) else np.nan,

            "mean_sat_C": g["sat_setpoint_C"].mean(),
            "mean_chw_supply_setpoint_C": g["chw_supply_setpoint_C"].mean(),
        })

    return pd.DataFrame(rows)


def write_outputs_incremental(df_case, summary_rows, daily_rows):
    # Detail file append
    write_header = not OUT_DETAIL.exists()
    df_case.to_csv(
        OUT_DETAIL,
        mode="a",
        header=write_header,
        index=False,
        encoding="utf-8-sig",
    )

    summary = pd.DataFrame(summary_rows)
    summary["rank_by_cost"] = summary["total_electricity_cost"].rank(method="min")
    summary["rank_by_energy"] = summary["total_energy_kWh"].rank(method="min")
    summary["rank_by_occupied_discomfort"] = summary["occupied_discomfort"].rank(method="min")
    summary["rank_by_occupied_violation_hours"] = summary["occupied_violation_hours"].rank(method="min")

    ranking = summary.sort_values("total_electricity_cost").reset_index(drop=True)

    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    ranking.to_csv(OUT_RANKING, index=False, encoding="utf-8-sig")

    daily = pd.concat(daily_rows, ignore_index=True)
    daily.to_csv(OUT_DAILY, index=False, encoding="utf-8-sig")


# ============================================================
# Main
# ============================================================
def main():
    if OVERWRITE_OUTPUTS:
        for p in [OUT_DETAIL, OUT_SUMMARY, OUT_RANKING, OUT_DAILY]:
            if p.exists():
                p.unlink()

    if base.RESET_BOPTEST_BEFORE_SELECT:
        base.reset_boptest_services()

    if not base.wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready.")

    print("\nSelecting testcase...")
    testid = base.select_testcase(max_retries=2)
    base.set_step(testid)
    base.set_scenario(testid)

    keys = detect_keys(testid)

    # ------------------------------------------------------------
    # Build case list
    # ------------------------------------------------------------
    cases = []

    # Baseline: all-day fixed 18/14
    cases.append(all_day_fixed_policy(18.0, 14.0))

    # Optional additional all-day baselines
    cases.append(all_day_fixed_policy(18.0, 12.0))
    cases.append(all_day_fixed_policy(20.0, 15.0))

    # Segmented fixed scan
    for sat_occ, chw_occ, sat_unocc, chw_unocc in product(
        SAT_OCC_LIST,
        CHW_OCC_LIST,
        SAT_UNOCC_LIST,
        CHW_UNOCC_LIST,
    ):
        cases.append(
            segmented_fixed_policy(
                sat_occ=sat_occ,
                chw_occ=chw_occ,
                sat_unocc=sat_unocc,
                chw_unocc=chw_unocc,
                sat_rec=SAT_REC_C,
                chw_rec=CHW_REC_C,
                recovery_hours=RECOVERY_HOURS,
            )
        )

    print("\nTotal cases to run:", len(cases))
    print("Estimated BOPTEST steps:", len(cases) * N_STEPS)

    summary_rows = []
    daily_rows = []

    # ------------------------------------------------------------
    # Run all cases
    # ------------------------------------------------------------
    for idx, (case_name, policy, params) in enumerate(cases, start=1):
        print("\n----------------------------------------------------")
        print(f"[{idx}/{len(cases)}] Running case:")
        print(case_name)
        print("----------------------------------------------------")

        try:
            df_case = run_case(
                testid=testid,
                case_name=case_name,
                policy=policy,
                params=params,
                keys=keys,
            )

            summary = summarize_case(df_case)
            summary_rows.append(summary)

            df_daily = summarize_daily(df_case)
            daily_rows.append(df_daily)

            write_outputs_incremental(df_case, summary_rows, daily_rows)

            print(
                f"Done: cost={summary['total_electricity_cost']:.2f}, "
                f"energy={summary['total_energy_kWh']:.2f} kWh, "
                f"occ_discomfort={summary['occupied_discomfort']:.2f}, "
                f"occ_violation_h={summary['occupied_violation_hours']:.2f}, "
                f"unocc_meanT={summary['unoccupied_mean_zone_temp_C']:.2f} C, "
                f"unocc_maxT={summary['unoccupied_max_zone_temp_C']:.2f} C"
            )

            current_ranking = pd.DataFrame(summary_rows).sort_values("total_electricity_cost").head(10)
            print("\nCurrent top 10 by cost:")
            print(
                current_ranking[
                    [
                        "case",
                        "total_electricity_cost",
                        "total_energy_kWh",
                        "occupied_discomfort",
                        "occupied_violation_hours",
                        "unoccupied_mean_zone_temp_C",
                        "unoccupied_max_zone_temp_C",
                    ]
                ].to_string(index=False)
            )

        except Exception as e:
            print(f"[ERROR] Case failed: {case_name}")
            print(e)

    print("\n====================================================")
    print("8-3 scan finished.")
    print("Saved files:")
    print(OUT_DETAIL)
    print(OUT_SUMMARY)
    print(OUT_RANKING)
    print(OUT_DAILY)
    print("====================================================")

    if OUT_RANKING.exists():
        ranking = pd.read_csv(OUT_RANKING)
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 320)

        print("\nFinal top 20 by total electricity cost:")
        keep_cols = [
            "case",
            "policy_type",
            "sat_occ_C",
            "chw_occ_C",
            "sat_unocc_C",
            "chw_unocc_C",
            "sat_rec_C",
            "chw_rec_C",
            "total_energy_kWh",
            "total_electricity_cost",
            "high_price_electricity_cost",
            "total_cold_source_energy_kWh",
            "total_fan_energy_kWh",
            "occupied_discomfort",
            "occupied_violation_hours",
            "unoccupied_energy_kWh",
            "unoccupied_mean_zone_temp_C",
            "unoccupied_max_zone_temp_C",
        ]
        keep_cols = [c for c in keep_cols if c in ranking.columns]
        print(ranking[keep_cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()