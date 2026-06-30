from pathlib import Path
from itertools import product
import time

import numpy as np
import pandas as pd
import requests

import train_complex_air_ppo_sat_chw as base


# ============================================================
# 9-1: multizone_office_simple_hydronic fixed baseline scan
#
# 9-1A:
#   All-day fixed scan:
#       common TzMax x TProCoo
#
# 9-1B:
#   Occupied / unoccupied segmented fixed scan:
#       occupied:       TzMax_occ,   TProCoo_occ
#       unoccupied_far: TzMax_unocc, TProCoo_unocc
#       recovery:       fixed TzMax_rec, TProCoo_rec
#
# 9-1C:
#   North/South TzMax offset tuning based on top 9-1B cases
#
# Main controlled inputs:
#   bms_oveTZonSetMaxNz_u
#   bms_oveTZonSetMaxSz_u
#   bms_oveTProCoo_u
#
# Evaluation:
#   14 days, 15-min step
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

TESTCASE_NAME = "multizone_office_simple_hydronic"

# Recommended hot window start from your screening table.
# start_day_of_year ≈ 212.25, start_hour_of_day = 6
START_TIME_S = 18338400

WARMUP_PERIOD_S = 0

N_DAYS = 14
STEP = 900
N_STEPS = N_DAYS * 24 * 4

# Set False if you want to resume manually from existing output files.
OVERWRITE_OUTPUTS = True

OUT_DETAIL = SCRIPT_DIR / "simple_hydronic_9_1_fixed_scan_detail.csv"
OUT_SUMMARY = SCRIPT_DIR / "simple_hydronic_9_1_fixed_scan_summary.csv"
OUT_RANKING = SCRIPT_DIR / "simple_hydronic_9_1_fixed_scan_ranking.csv"
OUT_DAILY = SCRIPT_DIR / "simple_hydronic_9_1_fixed_scan_daily.csv"


# ============================================================
# 9-1A: all-day fixed 2D scan grid
# ============================================================
ALL_DAY_TZMAX_LIST = [24.0, 25.0, 26.0, 27.0]
ALL_DAY_TPROCOO_LIST = [8.0, 10.0, 12.0, 14.0, 16.0]


# ============================================================
# 9-1B: occupied / unoccupied segmented scan grid
# ============================================================
TZMAX_OCC_LIST = [24.0, 25.0, 26.0]
TPROCOO_OCC_LIST = [8.0, 10.0, 12.0, 14.0]

TZMAX_UNOCC_LIST = [27.0, 28.0, 29.0, 30.0]
TPROCOO_UNOCC_LIST = [14.0, 16.0, 18.0, 20.0]

# Recovery is fixed in 9-1B.
# If occupied period is about to start, use a more normal cooling setting.
RECOVERY_HOURS = 2.5
TZMAX_REC_C = 25.0
TPROCOO_REC_C = 12.0


# ============================================================
# 9-1C: north/south offset micro-tuning
# ============================================================
TOP_N_FOR_NS_OFFSET = 5

# Offset variants are applied to TzMax_Nz / TzMax_Sz.
# Negative offset means stricter/cooler zone upper limit.
NS_OFFSET_VARIANTS = [
    ("base", 0.0, 0.0, 0.0, 0.0),

    ("occ_N_1C_lower", -1.0, 0.0, 0.0, 0.0),
    ("occ_S_1C_lower", 0.0, -1.0, 0.0, 0.0),
    ("occ_N_1C_higher", 1.0, 0.0, 0.0, 0.0),
    ("occ_S_1C_higher", 0.0, 1.0, 0.0, 0.0),

    ("unocc_N_1C_lower", 0.0, 0.0, -1.0, 0.0),
    ("unocc_S_1C_lower", 0.0, 0.0, 0.0, -1.0),
    ("unocc_N_1C_higher", 0.0, 0.0, 1.0, 0.0),
    ("unocc_S_1C_higher", 0.0, 0.0, 0.0, 1.0),

    ("occ_NS_offset_Nlower_Shigher", -0.5, 0.5, 0.0, 0.0),
    ("occ_NS_offset_Nhigher_Slower", 0.5, -0.5, 0.0, 0.0),

    ("unocc_NS_offset_Nlower_Shigher", 0.0, 0.0, -0.5, 0.5),
    ("unocc_NS_offset_Nhigher_Slower", 0.0, 0.0, 0.5, -0.5),
]


# ============================================================
# Evaluation comfort bounds
# You can change occupied bounds to 21-25 if you want to be stricter.
# ============================================================
OCC_LOWER_C = 20.0
OCC_UPPER_C = 26.0

UNOCC_LOWER_C = 18.0
UNOCC_UPPER_C = 30.0

RECOVERY_GUARD_C = 25.5


# ============================================================
# API helper
# ============================================================
def get_api_url():
    for attr in ["API_URL", "BOPTEST_URL", "BASE_URL", "url"]:
        if hasattr(base, attr):
            val = getattr(base, attr)
            if isinstance(val, str) and val.startswith("http"):
                return val.rstrip("/")
    return "http://127.0.0.1:8000"


API_URL = get_api_url()


def unwrap_payload(resp_json):
    if isinstance(resp_json, dict):
        if "payload" in resp_json:
            return resp_json["payload"]
        if "result" in resp_json:
            return resp_json["result"]
    return resp_json


def request_json(method, path, json_body=None, timeout=120):
    url = f"{API_URL}{path}"
    if method.lower() == "get":
        r = requests.get(url, timeout=timeout)
    elif method.lower() == "post":
        r = requests.post(url, json=json_body, timeout=timeout)
    elif method.lower() == "put":
        r = requests.put(url, json=json_body, timeout=timeout)
    else:
        raise ValueError(method)

    r.raise_for_status()
    try:
        return r.json()
    except Exception:
        return {}


def select_testcase_simple(max_retries=2):
    for attempt in range(1, max_retries + 1):
        try:
            print(f"Selecting testcase: {TESTCASE_NAME}, attempt {attempt}/{max_retries}")
            data = request_json("post", f"/testcases/{TESTCASE_NAME}/select", timeout=300)
            payload = unwrap_payload(data)

            if isinstance(payload, dict) and "testid" in payload:
                testid = payload["testid"]
            elif isinstance(data, dict) and "testid" in data:
                testid = data["testid"]
            else:
                testid = payload

            if not isinstance(testid, str):
                raise RuntimeError(f"Cannot parse testid from response: {data}")

            print("Selected testid:", testid)
            return testid

        except Exception as e:
            print(f"[WARN] select failed: {e}")
            time.sleep(5)

    raise RuntimeError("Failed to select testcase.")


def set_step_custom(testid, step=STEP):
    try:
        base.set_step(testid)
        return
    except Exception as e:
        print("[WARN] base.set_step failed, trying direct API:", e)

    for method in ["put", "post"]:
        try:
            request_json(method, f"/step/{testid}", {"step": step}, timeout=60)
            print("Step set to", step)
            return
        except Exception as e:
            print(f"[WARN] direct {method} /step failed:", e)

    raise RuntimeError("Failed to set step.")


def set_scenario_custom(testid):
    try:
        base.set_scenario(testid)
        return
    except Exception as e:
        print("[WARN] base.set_scenario failed, continue with default scenario:", e)


def initialize_case_custom(testid, start_time_s=START_TIME_S, warmup_period_s=WARMUP_PERIOD_S):
    body = {
        "start_time": start_time_s,
        "warmup_period": warmup_period_s,
    }

    # BOPTEST usually uses PUT /initialize/{testid}.
    for method in ["put", "post"]:
        try:
            data = request_json(method, f"/initialize/{testid}", body, timeout=300)
            payload = unwrap_payload(data)
            if isinstance(payload, dict) and "time" in payload:
                return payload
            if isinstance(data, dict) and "time" in data:
                return data
        except Exception as e:
            last_error = e

    raise RuntimeError(f"Failed to initialize case: {last_error}")


def advance_case_custom(testid, control_payload):
    # Prefer existing helper if it works.
    try:
        return base.advance_case(testid, control_payload)
    except Exception:
        pass

    data = request_json("post", f"/advance/{testid}", control_payload, timeout=300)
    payload = unwrap_payload(data)
    if not isinstance(payload, dict):
        raise RuntimeError(f"Cannot parse advance payload: {data}")
    return payload


# ============================================================
# General helper
# ============================================================
def c_to_k(c):
    return float(c) + 273.15


def k_to_c(k):
    return float(k) - 273.15


def safe_case_name(x):
    return str(x).replace(".", "p").replace("-", "m")


def clip(x, lo, hi):
    return float(np.clip(x, lo, hi))


def get_time_to_next_occupied_h(time_s, max_search_days=7):
    if is_occupied_simple_hydronic(time_s):
        return 0.0

    max_steps = max_search_days * 24 * 4
    for i in range(1, max_steps + 1):
        t = time_s + i * STEP
        if is_occupied_simple_hydronic(t):
            return i * STEP / 3600.0

    return 999.0


def is_occupied_simple_hydronic(time_s):
    """
    Simple schedule based on official description:
    weekday occupied 07:00-19:00.

    Uses base.get_day_of_week and base.get_hour_of_day.
    Assumes day_of_week: 0=Mon, ..., 6=Sun.
    """
    hour = base.get_hour_of_day(time_s)
    dow = base.get_day_of_week(time_s)

    is_weekday = dow in [0, 1, 2, 3, 4]
    return bool(is_weekday and (7.0 <= hour < 19.0))


def get_operation_mode(time_s, recovery_hours=RECOVERY_HOURS):
    occupied = is_occupied_simple_hydronic(time_s)
    t_next_occ_h = get_time_to_next_occupied_h(time_s)

    if occupied:
        return "occupied", t_next_occ_h

    if t_next_occ_h <= recovery_hours:
        return "recovery", t_next_occ_h

    return "unoccupied_far", t_next_occ_h


def get_comfort_bounds(time_s):
    if is_occupied_simple_hydronic(time_s):
        return OCC_LOWER_C, OCC_UPPER_C
    return UNOCC_LOWER_C, UNOCC_UPPER_C


# ============================================================
# Inputs and key detection
# ============================================================
INPUT_KEYS = {
    "tzmax_nz": "bms_oveTZonSetMaxNz_u",
    "tzmax_sz": "bms_oveTZonSetMaxSz_u",
    "tprocoo": "bms_oveTProCoo_u",
}


def build_control_payload(tzmax_nz_c, tzmax_sz_c, tprocoo_c):
    return {
        INPUT_KEYS["tzmax_nz"]: c_to_k(tzmax_nz_c),
        INPUT_KEYS["tzmax_sz"]: c_to_k(tzmax_sz_c),
        INPUT_KEYS["tprocoo"]: c_to_k(tprocoo_c),
    }


def detect_keys(testid):
    print("\nQuerying metadata and detecting keys...")
    meas_meta = base.get_measurements_metadata(testid)
    first_payload = initialize_case_custom(testid)

    zone_temp_keys = base.detect_zone_temperature_keys(meas_meta, first_payload)
    power_keys = base.detect_power_keys(meas_meta, first_payload)
    cold_source_power_keys, fan_power_keys, pump_power_keys, other_power_keys = base.classify_power_keys(power_keys)

    try:
        price_times, price_values, use_boptest_price, price_point_name = base.prepare_price_series(
            testid=testid,
            start_time_s=first_payload["time"],
        )
    except Exception as e:
        print("[WARN] prepare_price_series failed, use fallback dynamic price:", e)
        # Fallback: simple repeating TOU, not recommended but prevents crash.
        price_times = np.arange(first_payload["time"], first_payload["time"] + 365 * 24 * 3600, STEP)
        price_values = np.ones_like(price_times, dtype=float) * 0.1
        price_point_name = "fallback_flat_price"

    print("zone_temp_keys:", len(zone_temp_keys), zone_temp_keys[:10])
    print("power_keys:", len(power_keys), power_keys[:10])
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
        "price_times": price_times,
        "price_values": price_values,
        "price_point_name": price_point_name,
    }


# ============================================================
# Case builders
# ============================================================
def all_day_case(tzmax, tprocoo):
    case_name = f"9_1A_all_TzMax{safe_case_name(tzmax)}_TProCoo{safe_case_name(tprocoo)}"

    params = {
        "phase": "9-1A_all_day_fixed",
        "policy_type": "all_day_fixed",
        "tzmax_occ_nz_C": tzmax,
        "tzmax_occ_sz_C": tzmax,
        "tprocoo_occ_C": tprocoo,
        "tzmax_unocc_nz_C": tzmax,
        "tzmax_unocc_sz_C": tzmax,
        "tprocoo_unocc_C": tprocoo,
        "tzmax_rec_nz_C": tzmax,
        "tzmax_rec_sz_C": tzmax,
        "tprocoo_rec_C": tprocoo,
        "recovery_hours": 0.0,
        "ns_offset_tag": "none",
    }

    def policy(payload):
        time_s = payload["time"]
        mode, t_next_occ_h = get_operation_mode(time_s, recovery_hours=0.0)
        return tzmax, tzmax, tprocoo, mode, t_next_occ_h

    return case_name, policy, params


def segmented_case(
    tzmax_occ,
    tprocoo_occ,
    tzmax_unocc,
    tprocoo_unocc,
    tzmax_rec=TZMAX_REC_C,
    tprocoo_rec=TPROCOO_REC_C,
    recovery_hours=RECOVERY_HOURS,
    phase="9-1B_segmented_fixed",
):
    case_name = (
        f"{phase}_occTz{safe_case_name(tzmax_occ)}_occTCoo{safe_case_name(tprocoo_occ)}"
        f"_unoccTz{safe_case_name(tzmax_unocc)}_unoccTCoo{safe_case_name(tprocoo_unocc)}"
        f"_recTz{safe_case_name(tzmax_rec)}_recTCoo{safe_case_name(tprocoo_rec)}"
        f"_rech{safe_case_name(recovery_hours)}"
    )

    params = {
        "phase": phase,
        "policy_type": "segmented_fixed",
        "tzmax_occ_nz_C": tzmax_occ,
        "tzmax_occ_sz_C": tzmax_occ,
        "tprocoo_occ_C": tprocoo_occ,
        "tzmax_unocc_nz_C": tzmax_unocc,
        "tzmax_unocc_sz_C": tzmax_unocc,
        "tprocoo_unocc_C": tprocoo_unocc,
        "tzmax_rec_nz_C": tzmax_rec,
        "tzmax_rec_sz_C": tzmax_rec,
        "tprocoo_rec_C": tprocoo_rec,
        "recovery_hours": recovery_hours,
        "ns_offset_tag": "none",
    }

    def policy(payload):
        time_s = payload["time"]
        mode, t_next_occ_h = get_operation_mode(time_s, recovery_hours=recovery_hours)

        if mode == "occupied":
            return tzmax_occ, tzmax_occ, tprocoo_occ, mode, t_next_occ_h

        if mode == "recovery":
            return tzmax_rec, tzmax_rec, tprocoo_rec, mode, t_next_occ_h

        return tzmax_unocc, tzmax_unocc, tprocoo_unocc, mode, t_next_occ_h

    return case_name, policy, params


def ns_offset_case(base_summary_row, tag, occ_nz_off, occ_sz_off, unocc_nz_off, unocc_sz_off):
    tzmax_occ = float(base_summary_row["tzmax_occ_nz_C"])
    tprocoo_occ = float(base_summary_row["tprocoo_occ_C"])
    tzmax_unocc = float(base_summary_row["tzmax_unocc_nz_C"])
    tprocoo_unocc = float(base_summary_row["tprocoo_unocc_C"])

    # Clamp to reasonable ranges.
    tzmax_occ_nz = clip(tzmax_occ + occ_nz_off, 23.0, 27.0)
    tzmax_occ_sz = clip(tzmax_occ + occ_sz_off, 23.0, 27.0)

    tzmax_unocc_nz = clip(tzmax_unocc + unocc_nz_off, 26.0, 30.0)
    tzmax_unocc_sz = clip(tzmax_unocc + unocc_sz_off, 26.0, 30.0)

    tzmax_rec_nz = TZMAX_REC_C
    tzmax_rec_sz = TZMAX_REC_C
    tprocoo_rec = TPROCOO_REC_C
    recovery_hours = RECOVERY_HOURS

    case_name = (
        f"9_1C_NS_{tag}"
        f"_occNz{safe_case_name(tzmax_occ_nz)}_occSz{safe_case_name(tzmax_occ_sz)}_TCoo{safe_case_name(tprocoo_occ)}"
        f"_unoccNz{safe_case_name(tzmax_unocc_nz)}_unoccSz{safe_case_name(tzmax_unocc_sz)}_TCoo{safe_case_name(tprocoo_unocc)}"
    )

    params = {
        "phase": "9-1C_NS_offset",
        "policy_type": "segmented_fixed_ns_offset",
        "tzmax_occ_nz_C": tzmax_occ_nz,
        "tzmax_occ_sz_C": tzmax_occ_sz,
        "tprocoo_occ_C": tprocoo_occ,
        "tzmax_unocc_nz_C": tzmax_unocc_nz,
        "tzmax_unocc_sz_C": tzmax_unocc_sz,
        "tprocoo_unocc_C": tprocoo_unocc,
        "tzmax_rec_nz_C": tzmax_rec_nz,
        "tzmax_rec_sz_C": tzmax_rec_sz,
        "tprocoo_rec_C": tprocoo_rec,
        "recovery_hours": recovery_hours,
        "ns_offset_tag": tag,
    }

    def policy(payload):
        time_s = payload["time"]
        mode, t_next_occ_h = get_operation_mode(time_s, recovery_hours=recovery_hours)

        if mode == "occupied":
            return tzmax_occ_nz, tzmax_occ_sz, tprocoo_occ, mode, t_next_occ_h

        if mode == "recovery":
            return tzmax_rec_nz, tzmax_rec_sz, tprocoo_rec, mode, t_next_occ_h

        return tzmax_unocc_nz, tzmax_unocc_sz, tprocoo_unocc, mode, t_next_occ_h

    return case_name, policy, params


# ============================================================
# Row extraction and summaries
# ============================================================
def get_zone_temps(payload, keys):
    vals = []
    for k in keys["zone_temp_keys"]:
        if k in payload:
            try:
                vals.append(k_to_c(payload[k]))
            except Exception:
                pass
    if len(vals) == 0:
        vals = [np.nan]
    return vals


def extract_row(payload, case_name, step_i, tzmax_nz_c, tzmax_sz_c, tprocoo_c, mode_for_action, t_next_occ_h, params, keys):
    time_s = payload["time"]
    hour = base.get_hour_of_day(time_s)
    dow = base.get_day_of_week(time_s)

    occupied = is_occupied_simple_hydronic(time_s)
    lower_c, upper_c = get_comfort_bounds(time_s)

    mode_after, t_next_occ_after_h = get_operation_mode(time_s, recovery_hours=params.get("recovery_hours", RECOVERY_HOURS))

    zone_temps_c = get_zone_temps(payload, keys)
    zone_avg = float(np.nanmean(zone_temps_c))
    zone_max = float(np.nanmax(zone_temps_c))
    zone_min = float(np.nanmin(zone_temps_c))

    hot_discomfort = sum(max(0.0, t - upper_c) ** 2 for t in zone_temps_c if not np.isnan(t))
    cold_discomfort = sum(max(0.0, lower_c - t) ** 2 for t in zone_temps_c if not np.isnan(t))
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

    recovery_guard_violation = int(mode_after == "recovery" and zone_max > RECOVERY_GUARD_C)

    row = {
        "case": case_name,
        "phase": params["phase"],
        "policy_type": params["policy_type"],
        "ns_offset_tag": params.get("ns_offset_tag", "none"),

        "step": step_i,
        "elapsed_day": step_i // 96 + 1,
        "elapsed_hour": step_i * STEP / 3600.0,

        "time_s": time_s,
        "day_of_week": dow,
        "hour_of_day": hour,

        "mode_for_action": mode_for_action,
        "mode_after": mode_after,
        "occupied": int(occupied),
        "time_to_next_occupied_h": t_next_occ_h,
        "time_to_next_occupied_after_h": t_next_occ_after_h,

        "tzmax_nz_setpoint_C": tzmax_nz_c,
        "tzmax_sz_setpoint_C": tzmax_sz_c,
        "tprocoo_setpoint_C": tprocoo_c,

        "tzmax_occ_nz_C": params.get("tzmax_occ_nz_C", np.nan),
        "tzmax_occ_sz_C": params.get("tzmax_occ_sz_C", np.nan),
        "tprocoo_occ_C": params.get("tprocoo_occ_C", np.nan),
        "tzmax_unocc_nz_C": params.get("tzmax_unocc_nz_C", np.nan),
        "tzmax_unocc_sz_C": params.get("tzmax_unocc_sz_C", np.nan),
        "tprocoo_unocc_C": params.get("tprocoo_unocc_C", np.nan),
        "tzmax_rec_nz_C": params.get("tzmax_rec_nz_C", np.nan),
        "tzmax_rec_sz_C": params.get("tzmax_rec_sz_C", np.nan),
        "tprocoo_rec_C": params.get("tprocoo_rec_C", np.nan),
        "recovery_hours": params.get("recovery_hours", np.nan),

        "zone_temp_avg_C": zone_avg,
        "zone_temp_max_C": zone_max,
        "zone_temp_min_C": zone_min,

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
        "mean_price_24h": price_features["mean_price_24h"],
        "max_price_24h": price_features["max_price_24h"],
    }

    # Store first two zone temperatures if possible.
    for idx, t in enumerate(zone_temps_c[:5]):
        row[f"zone_{idx+1}_temp_C"] = t

    return row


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

    def s(frame, col):
        return frame[col].sum() if len(frame) and col in frame.columns else 0.0

    def m(frame, col):
        return frame[col].mean() if len(frame) and col in frame.columns else np.nan

    def mx(frame, col):
        return frame[col].max() if len(frame) and col in frame.columns else np.nan

    def mn(frame, col):
        return frame[col].min() if len(frame) and col in frame.columns else np.nan

    return {
        "case": g["case"].iloc[0],
        "phase": g["phase"].iloc[0],
        "policy_type": g["policy_type"].iloc[0],
        "ns_offset_tag": g["ns_offset_tag"].iloc[0],

        "tzmax_occ_nz_C": g["tzmax_occ_nz_C"].iloc[0],
        "tzmax_occ_sz_C": g["tzmax_occ_sz_C"].iloc[0],
        "tprocoo_occ_C": g["tprocoo_occ_C"].iloc[0],
        "tzmax_unocc_nz_C": g["tzmax_unocc_nz_C"].iloc[0],
        "tzmax_unocc_sz_C": g["tzmax_unocc_sz_C"].iloc[0],
        "tprocoo_unocc_C": g["tprocoo_unocc_C"].iloc[0],
        "tzmax_rec_nz_C": g["tzmax_rec_nz_C"].iloc[0],
        "tzmax_rec_sz_C": g["tzmax_rec_sz_C"].iloc[0],
        "tprocoo_rec_C": g["tprocoo_rec_C"].iloc[0],
        "recovery_hours": g["recovery_hours"].iloc[0],

        "total_steps": len(g),
        "duration_days": len(g) * STEP / 3600.0 / 24.0,

        "occupied_steps": len(occ),
        "unoccupied_steps": len(unocc),
        "unoccupied_far_steps": len(unocc_far),
        "recovery_steps": len(recovery),

        "total_energy_kWh": total_energy,
        "total_electricity_cost": total_cost,
        "avg_effective_price": total_cost / total_energy if total_energy > 0 else np.nan,

        "occupied_energy_kWh": s(occ, "energy_kWh"),
        "unoccupied_energy_kWh": s(unocc, "energy_kWh"),
        "unoccupied_far_energy_kWh": s(unocc_far, "energy_kWh"),
        "recovery_energy_kWh": s(recovery, "energy_kWh"),

        "occupied_electricity_cost": s(occ, "electricity_cost"),
        "unoccupied_electricity_cost": s(unocc, "electricity_cost"),
        "unoccupied_far_electricity_cost": s(unocc_far, "electricity_cost"),
        "recovery_electricity_cost": s(recovery, "electricity_cost"),

        "high_price_energy_kWh": s(high, "energy_kWh"),
        "high_price_electricity_cost": s(high, "electricity_cost"),
        "non_high_price_energy_kWh": s(non_high, "energy_kWh"),
        "non_high_price_electricity_cost": s(non_high, "electricity_cost"),

        "total_cold_source_energy_kWh": g["cold_source_energy_kWh"].sum(),
        "total_fan_energy_kWh": g["fan_energy_kWh"].sum(),
        "total_pump_energy_kWh": g["pump_energy_kWh"].sum(),

        "occupied_discomfort": s(occ, "temp_discomfort_K2"),
        "occupied_hot_discomfort": s(occ, "hot_discomfort_K2"),
        "occupied_cold_discomfort": s(occ, "cold_discomfort_K2"),
        "occupied_violation_hours": ((occ["temp_discomfort_K2"] > 0).sum() * STEP / 3600.0) if len(occ) else 0.0,

        "unoccupied_discomfort": s(unocc, "temp_discomfort_K2"),
        "unoccupied_violation_hours": ((unocc["temp_discomfort_K2"] > 0).sum() * STEP / 3600.0) if len(unocc) else 0.0,

        "recovery_guard_violation_hours": g["recovery_guard_violation"].sum() * STEP / 3600.0,

        "occupied_max_zone_temp_C": mx(occ, "zone_temp_max_C"),
        "occupied_min_zone_temp_C": mn(occ, "zone_temp_min_C"),
        "unoccupied_max_zone_temp_C": mx(unocc, "zone_temp_max_C"),
        "unoccupied_mean_zone_temp_C": m(unocc, "zone_temp_avg_C"),
        "unoccupied_far_max_zone_temp_C": mx(unocc_far, "zone_temp_max_C"),
        "unoccupied_far_mean_zone_temp_C": m(unocc_far, "zone_temp_avg_C"),
        "recovery_max_zone_temp_C": mx(recovery, "zone_temp_max_C"),

        "mean_tzmax_nz_C": g["tzmax_nz_setpoint_C"].mean(),
        "mean_tzmax_sz_C": g["tzmax_sz_setpoint_C"].mean(),
        "mean_tprocoo_C": g["tprocoo_setpoint_C"].mean(),

        "mean_tzmax_occupied_nz_C": m(occ, "tzmax_nz_setpoint_C"),
        "mean_tzmax_occupied_sz_C": m(occ, "tzmax_sz_setpoint_C"),
        "mean_tprocoo_occupied_C": m(occ, "tprocoo_setpoint_C"),

        "mean_tzmax_unoccupied_nz_C": m(unocc, "tzmax_nz_setpoint_C"),
        "mean_tzmax_unoccupied_sz_C": m(unocc, "tzmax_sz_setpoint_C"),
        "mean_tprocoo_unoccupied_C": m(unocc, "tprocoo_setpoint_C"),

        "mean_tzmax_high_price_nz_C": m(high, "tzmax_nz_setpoint_C"),
        "mean_tprocoo_high_price_C": m(high, "tprocoo_setpoint_C"),
        "mean_tzmax_non_high_price_nz_C": m(non_high, "tzmax_nz_setpoint_C"),
        "mean_tprocoo_non_high_price_C": m(non_high, "tprocoo_setpoint_C"),

        "max_total_hvac_power_W": g["total_hvac_power_W"].max(),
        "mean_total_hvac_power_W": g["total_hvac_power_W"].mean(),

        "high_price_energy_ratio": s(high, "energy_kWh") / total_energy if total_energy > 0 else np.nan,
        "high_price_cost_ratio": s(high, "electricity_cost") / total_cost if total_cost > 0 else np.nan,
    }


def summarize_daily(df_case):
    rows = []
    for day, g in df_case.groupby("elapsed_day"):
        occ = g[g["occupied"] == 1]
        unocc = g[g["occupied"] == 0]
        high = g[g["high_price_flag"] == 1]

        rows.append({
            "case": g["case"].iloc[0],
            "phase": g["phase"].iloc[0],
            "elapsed_day": day,
            "total_energy_kWh": g["energy_kWh"].sum(),
            "total_electricity_cost": g["electricity_cost"].sum(),
            "occupied_energy_kWh": occ["energy_kWh"].sum() if len(occ) else 0.0,
            "unoccupied_energy_kWh": unocc["energy_kWh"].sum() if len(unocc) else 0.0,
            "high_price_energy_kWh": high["energy_kWh"].sum() if len(high) else 0.0,
            "high_price_electricity_cost": high["electricity_cost"].sum() if len(high) else 0.0,
            "occupied_discomfort": occ["temp_discomfort_K2"].sum() if len(occ) else 0.0,
            "occupied_violation_hours": ((occ["temp_discomfort_K2"] > 0).sum() * STEP / 3600.0) if len(occ) else 0.0,
            "occupied_max_zone_temp_C": occ["zone_temp_max_C"].max() if len(occ) else np.nan,
            "unoccupied_max_zone_temp_C": unocc["zone_temp_max_C"].max() if len(unocc) else np.nan,
            "mean_tzmax_nz_C": g["tzmax_nz_setpoint_C"].mean(),
            "mean_tzmax_sz_C": g["tzmax_sz_setpoint_C"].mean(),
            "mean_tprocoo_C": g["tprocoo_setpoint_C"].mean(),
        })
    return pd.DataFrame(rows)


# ============================================================
# Running one case
# ============================================================
def run_case(testid, case_name, policy, params, keys):
    payload = initialize_case_custom(testid)

    rows = []

    for i in range(N_STEPS):
        tzmax_nz_c, tzmax_sz_c, tprocoo_c, mode, t_next_occ_h = policy(payload)

        control_payload = build_control_payload(
            tzmax_nz_c=tzmax_nz_c,
            tzmax_sz_c=tzmax_sz_c,
            tprocoo_c=tprocoo_c,
        )

        payload = advance_case_custom(testid, control_payload)

        row = extract_row(
            payload=payload,
            case_name=case_name,
            step_i=i,
            tzmax_nz_c=tzmax_nz_c,
            tzmax_sz_c=tzmax_sz_c,
            tprocoo_c=tprocoo_c,
            mode_for_action=mode,
            t_next_occ_h=t_next_occ_h,
            params=params,
            keys=keys,
        )

        rows.append(row)

        if i > 0 and i % 336 == 0:
            # Save within long 14-day case.
            tmp = pd.DataFrame(rows)
            tmp.to_csv(SCRIPT_DIR / f"tmp_{case_name[:80]}_partial.csv", index=False, encoding="utf-8-sig")

    return pd.DataFrame(rows)


def write_outputs_incremental(df_case, summary_rows, daily_rows):
    write_header = not OUT_DETAIL.exists()
    df_case.to_csv(
        OUT_DETAIL,
        mode="a",
        header=write_header,
        index=False,
        encoding="utf-8-sig",
    )

    summary = pd.DataFrame(summary_rows)
    if len(summary) > 0:
        summary["rank_by_cost"] = summary["total_electricity_cost"].rank(method="min")
        summary["rank_by_energy"] = summary["total_energy_kWh"].rank(method="min")
        summary["rank_by_occupied_discomfort"] = summary["occupied_discomfort"].rank(method="min")
        summary["rank_by_occupied_violation_hours"] = summary["occupied_violation_hours"].rank(method="min")

        ranking = summary.sort_values("total_electricity_cost").reset_index(drop=True)
        summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
        ranking.to_csv(OUT_RANKING, index=False, encoding="utf-8-sig")

    if len(daily_rows) > 0:
        daily = pd.concat(daily_rows, ignore_index=True)
        daily.to_csv(OUT_DAILY, index=False, encoding="utf-8-sig")


# ============================================================
# Case list construction
# ============================================================
def build_9_1A_cases():
    cases = []
    for tzmax, tprocoo in product(ALL_DAY_TZMAX_LIST, ALL_DAY_TPROCOO_LIST):
        cases.append(all_day_case(tzmax, tprocoo))
    return cases


def build_9_1B_cases():
    cases = []
    for tzmax_occ, tprocoo_occ, tzmax_unocc, tprocoo_unocc in product(
        TZMAX_OCC_LIST,
        TPROCOO_OCC_LIST,
        TZMAX_UNOCC_LIST,
        TPROCOO_UNOCC_LIST,
    ):
        cases.append(
            segmented_case(
                tzmax_occ=tzmax_occ,
                tprocoo_occ=tprocoo_occ,
                tzmax_unocc=tzmax_unocc,
                tprocoo_unocc=tprocoo_unocc,
                tzmax_rec=TZMAX_REC_C,
                tprocoo_rec=TPROCOO_REC_C,
                recovery_hours=RECOVERY_HOURS,
                phase="9-1B_segmented_fixed",
            )
        )
    return cases


def build_9_1C_cases_from_summary(summary_rows):
    summary = pd.DataFrame(summary_rows)

    if len(summary) == 0:
        return []

    b = summary[summary["phase"] == "9-1B_segmented_fixed"].copy()
    if len(b) == 0:
        return []

    # Select top by total cost, but prefer not-too-bad occupied comfort.
    # You can adjust this filter.
    b["comfort_ok"] = (b["occupied_violation_hours"] <= 20.0).astype(int)
    b = b.sort_values(["comfort_ok", "total_electricity_cost"], ascending=[False, True])

    top = b.head(TOP_N_FOR_NS_OFFSET)

    cases = []
    for row_idx, row in top.iterrows():
        for tag, occ_nz_off, occ_sz_off, unocc_nz_off, unocc_sz_off in NS_OFFSET_VARIANTS:
            case = ns_offset_case(
                base_summary_row=row,
                tag=f"top{len(cases)}_{tag}",
                occ_nz_off=occ_nz_off,
                occ_sz_off=occ_sz_off,
                unocc_nz_off=unocc_nz_off,
                unocc_sz_off=unocc_sz_off,
            )
            cases.append(case)

    # Remove exact duplicate case names.
    seen = set()
    unique = []
    for case_name, policy, params in cases:
        if case_name not in seen:
            seen.add(case_name)
            unique.append((case_name, policy, params))

    return unique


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

    print("\n====================================================")
    print("9-1 fixed baseline scan for multizone_office_simple_hydronic")
    print("API_URL =", API_URL)
    print("TESTCASE =", TESTCASE_NAME)
    print("START_TIME_S =", START_TIME_S)
    print("N_DAYS =", N_DAYS)
    print("N_STEPS per case =", N_STEPS)
    print("====================================================")

    testid = select_testcase_simple(max_retries=2)
    set_step_custom(testid, STEP)
    set_scenario_custom(testid)

    keys = detect_keys(testid)

    summary_rows = []
    daily_rows = []

    # ------------------------------------------------------------
    # 9-1A
    # ------------------------------------------------------------
    cases_a = build_9_1A_cases()
    print("\n====================================================")
    print("Running 9-1A all-day fixed scan")
    print("Cases:", len(cases_a))
    print("====================================================")

    for idx, (case_name, policy, params) in enumerate(cases_a, start=1):
        print(f"\n[9-1A {idx}/{len(cases_a)}] {case_name}")

        try:
            df_case = run_case(testid, case_name, policy, params, keys)
            summary = summarize_case(df_case)
            summary_rows.append(summary)
            daily_rows.append(summarize_daily(df_case))
            write_outputs_incremental(df_case, summary_rows, daily_rows)

            print(
                f"Done A: cost={summary['total_electricity_cost']:.2f}, "
                f"energy={summary['total_energy_kWh']:.2f}, "
                f"occ_dis={summary['occupied_discomfort']:.2f}, "
                f"occ_vio={summary['occupied_violation_hours']:.2f}h, "
                f"unocc_meanT={summary['unoccupied_mean_zone_temp_C']:.2f}, "
                f"unocc_maxT={summary['unoccupied_max_zone_temp_C']:.2f}"
            )

        except Exception as e:
            print("[ERROR] failed:", case_name)
            print(e)

    # ------------------------------------------------------------
    # 9-1B
    # ------------------------------------------------------------
    cases_b = build_9_1B_cases()
    print("\n====================================================")
    print("Running 9-1B occupied/unoccupied segmented fixed scan")
    print("Cases:", len(cases_b))
    print("====================================================")

    for idx, (case_name, policy, params) in enumerate(cases_b, start=1):
        print(f"\n[9-1B {idx}/{len(cases_b)}] {case_name}")

        try:
            df_case = run_case(testid, case_name, policy, params, keys)
            summary = summarize_case(df_case)
            summary_rows.append(summary)
            daily_rows.append(summarize_daily(df_case))
            write_outputs_incremental(df_case, summary_rows, daily_rows)

            print(
                f"Done B: cost={summary['total_electricity_cost']:.2f}, "
                f"energy={summary['total_energy_kWh']:.2f}, "
                f"occ_dis={summary['occupied_discomfort']:.2f}, "
                f"occ_vio={summary['occupied_violation_hours']:.2f}h, "
                f"unocc_meanT={summary['unoccupied_mean_zone_temp_C']:.2f}, "
                f"unocc_maxT={summary['unoccupied_max_zone_temp_C']:.2f}"
            )

            current = pd.DataFrame(summary_rows).sort_values("total_electricity_cost").head(10)
            show_cols = [
                "phase",
                "total_electricity_cost",
                "total_energy_kWh",
                "occupied_discomfort",
                "occupied_violation_hours",
                "tzmax_occ_nz_C",
                "tprocoo_occ_C",
                "tzmax_unocc_nz_C",
                "tprocoo_unocc_C",
            ]
            print("\nCurrent top 10 by cost:")
            print(current[show_cols].to_string(index=False))

        except Exception as e:
            print("[ERROR] failed:", case_name)
            print(e)

    # ------------------------------------------------------------
    # 9-1C
    # ------------------------------------------------------------
    cases_c = build_9_1C_cases_from_summary(summary_rows)
    print("\n====================================================")
    print("Running 9-1C north/south offset tuning")
    print("Cases:", len(cases_c))
    print("====================================================")

    for idx, (case_name, policy, params) in enumerate(cases_c, start=1):
        print(f"\n[9-1C {idx}/{len(cases_c)}] {case_name}")

        try:
            df_case = run_case(testid, case_name, policy, params, keys)
            summary = summarize_case(df_case)
            summary_rows.append(summary)
            daily_rows.append(summarize_daily(df_case))
            write_outputs_incremental(df_case, summary_rows, daily_rows)

            print(
                f"Done C: cost={summary['total_electricity_cost']:.2f}, "
                f"energy={summary['total_energy_kWh']:.2f}, "
                f"occ_dis={summary['occupied_discomfort']:.2f}, "
                f"occ_vio={summary['occupied_violation_hours']:.2f}h, "
                f"unocc_meanT={summary['unoccupied_mean_zone_temp_C']:.2f}, "
                f"unocc_maxT={summary['unoccupied_max_zone_temp_C']:.2f}"
            )

        except Exception as e:
            print("[ERROR] failed:", case_name)
            print(e)

    # ------------------------------------------------------------
    # Final output
    # ------------------------------------------------------------
    write_outputs_incremental(pd.DataFrame(), summary_rows, daily_rows)

    print("\n====================================================")
    print("9-1 scan finished.")
    print("Saved files:")
    print(OUT_DETAIL)
    print(OUT_SUMMARY)
    print(OUT_RANKING)
    print(OUT_DAILY)
    print("====================================================")

    if OUT_RANKING.exists():
        ranking = pd.read_csv(OUT_RANKING)

        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 360)

        keep_cols = [
            "phase",
            "case",
            "total_electricity_cost",
            "total_energy_kWh",
            "high_price_electricity_cost",
            "total_cold_source_energy_kWh",
            "total_fan_energy_kWh",
            "total_pump_energy_kWh",
            "occupied_discomfort",
            "occupied_violation_hours",
            "unoccupied_energy_kWh",
            "unoccupied_mean_zone_temp_C",
            "unoccupied_max_zone_temp_C",
            "tzmax_occ_nz_C",
            "tzmax_occ_sz_C",
            "tprocoo_occ_C",
            "tzmax_unocc_nz_C",
            "tzmax_unocc_sz_C",
            "tprocoo_unocc_C",
            "tzmax_rec_nz_C",
            "tprocoo_rec_C",
        ]
        keep_cols = [c for c in keep_cols if c in ranking.columns]

        print("\nFinal top 30 by total electricity cost:")
        print(ranking[keep_cols].head(30).to_string(index=False))


if __name__ == "__main__":
    main()