from pathlib import Path
import time
import requests
import numpy as np
import pandas as pd

import train_complex_air_ppo_sat_chw as base


# ============================================================
# 9-2C: Jun 1 - Aug 31 comparison
#
# Modes:
#   1) no_hvac:
#        main HVAC, fans, pumps, valves, bypass all off
#
#   2) free_cooling_rule:
#        mechanical cooling/heating off,
#        AHU supply/return fans + bypass on when outdoor air can cool zone
#
# Purpose:
#   Compare indoor temperatures of north/south zones over Jun 1 - Aug 31.
#
# Official output keys:
#   structure_reaTZonNz_y
#   structure_reaTZonSz_y
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

API_URL = "http://127.0.0.1:8000"
TESTCASE_NAME = "multizone_office_simple_hydronic"

# BOPTEST time uses Jan 1 00:00 = 0 s.
# Non-leap year:
#   Jun 1 00:00 = day index 151
#   Sep 1 00:00 = day index 243
START_TIME_S = 151 * 86400
END_TIME_S = 243 * 86400
WARMUP_PERIOD_S = 0

STEP = 900
N_DAYS = int((END_TIME_S - START_TIME_S) / 86400)
N_STEPS = N_DAYS * 24 * 4

OUT_DETAIL = SCRIPT_DIR / "simple_hydronic_9_2C_jun_aug_nohvac_vs_freecooling_detail.csv"
OUT_DAILY = SCRIPT_DIR / "simple_hydronic_9_2C_jun_aug_nohvac_vs_freecooling_daily.csv"
OUT_MONTHLY = SCRIPT_DIR / "simple_hydronic_9_2C_jun_aug_nohvac_vs_freecooling_monthly.csv"
OUT_SUMMARY = SCRIPT_DIR / "simple_hydronic_9_2C_jun_aug_nohvac_vs_freecooling_summary.csv"
OUT_COMPARISON_DAILY = SCRIPT_DIR / "simple_hydronic_9_2C_jun_aug_temperature_daily_comparison.csv"
OUT_INPUT_CHECK = SCRIPT_DIR / "simple_hydronic_9_2C_input_check.csv"


# ============================================================
# Comfort evaluation
# ============================================================
OCC_LOWER_C = 20.0
OCC_UPPER_C = 26.0

UNOCC_LOWER_C = 18.0
UNOCC_UPPER_C = 30.0


# ============================================================
# Free cooling rule
# Same logic as 9-2B, can tune later.
# ============================================================
FREE_COOLING_ZONE_ON_C = 25.5
FREE_COOLING_ZONE_OFF_C = 24.0
FREE_COOLING_MAX_OUTDOOR_C = 22.0
FREE_COOLING_DELTA_ON_C = 1.0
ALLOW_FREE_COOLING_DURING_OCCUPIED = True

FAN_ON_VALUE = 1.0


# ============================================================
# Official output keys
# ============================================================
ZONE_NZ_KEY = "structure_reaTZonNz_y"
ZONE_SZ_KEY = "structure_reaTZonSz_y"

COOLING_POWER_KEYS = [
    "heating_cooling_reaPProCoo_y",
    "heating_cooling_reaPPumProCoo_y",
    "heating_cooling_reaPFcuNz_y",
    "heating_cooling_reaPFcuSz_y",
    "heating_cooling_reaPPumAhuCooNz_y",
    "heating_cooling_reaPPumAhuCooSz_y",
    "heating_cooling_reaPPumEmiCooNz_y",
    "heating_cooling_reaPPumEmiCooSz_y",
]

HEATING_POWER_KEYS = [
    "heating_cooling_reaPProHea_y",
    "heating_cooling_reaPPumProHea_y",
    "heating_cooling_reaPPumAhuHeaNz_y",
    "heating_cooling_reaPPumAhuHeaSz_y",
    "heating_cooling_reaPPumEmiHeaNz_y",
    "heating_cooling_reaPPumEmiHeaSz_y",
]

FAN_POWER_KEYS = [
    "ventilation_reaPAhuSupNz_y",
    "ventilation_reaPAhuSupSz_y",
    "ventilation_reaPAhuRetNz_y",
    "ventilation_reaPAhuRetSz_y",
]

ALL_POWER_KEYS = COOLING_POWER_KEYS + HEATING_POWER_KEYS + FAN_POWER_KEYS


# ============================================================
# Input keys
# ============================================================
TZMAX_NZ = "bms_oveTZonSetMaxNz_u"
TZMAX_SZ = "bms_oveTZonSetMaxSz_u"
TZMIN_NZ = "bms_oveTZonSetMinNz_u"
TZMIN_SZ = "bms_oveTZonSetMinSz_u"

TPRO_COO = "bms_oveTProCoo_u"
TPRO_HEA = "bms_oveTProHea_u"

TSUP_AHU_COO_NZ = "bms_oveTSupAhuCooNz_u"
TSUP_AHU_COO_SZ = "bms_oveTSupAhuCooSz_u"
TSUP_EMI_COO_NZ = "bms_oveTSupEmiCooNz_u"
TSUP_EMI_COO_SZ = "bms_oveTSupEmiCooSz_u"

TSUP_AHU_HEA_NZ = "bms_oveTSupAhuHeaNz_u"
TSUP_AHU_HEA_SZ = "bms_oveTSupAhuHeaSz_u"
TSUP_EMI_HEA_NZ = "bms_oveTSupEmiHeaNz_u"
TSUP_EMI_HEA_SZ = "bms_oveTSupEmiHeaSz_u"

TSUP_AHU_NZ = "bms_oveTSupAhuNz_u"
TSUP_AHU_SZ = "bms_oveTSupAhuSz_u"

BYPASS_NZ = "bms_oveByPassNz_u"
BYPASS_SZ = "bms_oveByPassSz_u"

AHU_FAN_KEYS = [
    "bms_ovePrfAhuSupNz_u",
    "bms_ovePrfAhuSupSz_u",
    "bms_ovePrfAhuRetNz_u",
    "bms_ovePrfAhuRetSz_u",
]

MECHANICAL_COOLING_OFF_KEYS = [
    "bms_ovePrfProCoo_u",
    "bms_ovePrfAhuCooNz_u",
    "bms_ovePrfAhuCooSz_u",
    "bms_ovePrfEmiCooNz_u",
    "bms_ovePrfEmiCooSz_u",

    "bms_oveValPosAhuCooNz_u",
    "bms_oveValPosAhuCooSz_u",
    "bms_oveValPosEmiCooNz_u",
    "bms_oveValPosEmiCooSz_u",
]

HEATING_OFF_KEYS = [
    "bms_ovePrfProHea_u",
    "bms_ovePrfAhuHeaNz_u",
    "bms_ovePrfAhuHeaSz_u",
    "bms_ovePrfEmiHeaNz_u",
    "bms_ovePrfEmiHeaSz_u",

    "bms_oveValPosAhuHeaNz_u",
    "bms_oveValPosAhuHeaSz_u",
    "bms_oveValPosEmiHeaNz_u",
    "bms_oveValPosEmiHeaSz_u",
]

ALL_CONTROL_U_KEYS = [
    TZMAX_NZ, TZMAX_SZ, TZMIN_NZ, TZMIN_SZ,
    TPRO_COO, TPRO_HEA,
    TSUP_AHU_COO_NZ, TSUP_AHU_COO_SZ,
    TSUP_EMI_COO_NZ, TSUP_EMI_COO_SZ,
    TSUP_AHU_HEA_NZ, TSUP_AHU_HEA_SZ,
    TSUP_EMI_HEA_NZ, TSUP_EMI_HEA_SZ,
    TSUP_AHU_NZ, TSUP_AHU_SZ,
    BYPASS_NZ, BYPASS_SZ,
] + AHU_FAN_KEYS + MECHANICAL_COOLING_OFF_KEYS + HEATING_OFF_KEYS


MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


# ============================================================
# Basic helpers
# ============================================================
def c_to_k(c):
    return float(c) + 273.15


def k_to_c(k):
    if k is None or pd.isna(k):
        return np.nan
    return float(k) - 273.15


def activate_key(u_key):
    if not u_key.endswith("_u"):
        raise ValueError(f"Input key does not end with _u: {u_key}")
    return u_key[:-2] + "_activate"


def add_override(payload, u_key, value):
    payload[activate_key(u_key)] = 1
    payload[u_key] = value


def add_temp_override(payload, u_key, temp_c):
    add_override(payload, u_key, c_to_k(temp_c))


def safe_get(payload, key, default=np.nan):
    try:
        return payload.get(key, default)
    except Exception:
        return default


def get_power_sum(payload, keys):
    return sum(float(safe_get(payload, k, 0.0)) for k in keys)


def get_month_day_from_doy(day_of_year_1based):
    doy = int(day_of_year_1based)
    cum = 0
    for month, days in enumerate(MONTH_DAYS, start=1):
        if doy <= cum + days:
            return month, doy - cum
        cum += days
    return 12, 31


# ============================================================
# API helpers
# ============================================================
def unwrap_payload(resp_json):
    if isinstance(resp_json, dict):
        if "payload" in resp_json:
            return resp_json["payload"]
        if "result" in resp_json:
            return resp_json["result"]
    return resp_json


def request_json(method, path, json_body=None, timeout=300):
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


def select_testcase(max_retries=1):
    for i in range(1, max_retries + 1):
        try:
            print(f"Selecting testcase {TESTCASE_NAME}, attempt {i}/{max_retries}")
            data = request_json("post", f"/testcases/{TESTCASE_NAME}/select", timeout=900)
            payload = unwrap_payload(data)

            if isinstance(payload, dict) and "testid" in payload:
                return payload["testid"]
            if isinstance(data, dict) and "testid" in data:
                return data["testid"]
            if isinstance(payload, str):
                return payload

            raise RuntimeError(f"Cannot parse testid: {data}")

        except Exception as e:
            print("[WARN] select failed:", e)
            time.sleep(5)

    raise RuntimeError("Failed to select testcase")


def set_step(testid):
    for method in ["put", "post"]:
        try:
            request_json(method, f"/step/{testid}", {"step": STEP}, timeout=120)
            print("Step set to", STEP)
            return
        except Exception as e:
            print(f"[WARN] {method} /step failed:", e)

    raise RuntimeError("Failed to set step")


def initialize_case(testid):
    body = {
        "start_time": START_TIME_S,
        "warmup_period": WARMUP_PERIOD_S,
    }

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
            print(f"[WARN] initialize {method} failed:", e)

    raise RuntimeError(f"Failed to initialize: {last_error}")


def advance_case(testid, control_payload):
    data = request_json("post", f"/advance/{testid}", control_payload, timeout=300)
    payload = unwrap_payload(data)

    if not isinstance(payload, dict):
        raise RuntimeError(f"Cannot parse advance payload: {data}")

    return payload


def get_inputs_metadata(testid):
    for path in [f"/inputs/{testid}", f"/inputs/{testid}/"]:
        try:
            data = request_json("get", path, timeout=120)
            payload = unwrap_payload(data)
            if isinstance(payload, dict):
                return payload
        except Exception as e:
            print("[WARN] input metadata query failed:", path, e)
    return {}


def filter_payload_by_inputs(control_payload, inputs_meta):
    if not inputs_meta:
        return control_payload, []

    filtered = {}
    missing = []

    for k, v in control_payload.items():
        if k in inputs_meta:
            filtered[k] = v
        else:
            missing.append(k)

    return filtered, missing


def check_input_keys(inputs_meta):
    rows = []
    for u_key in ALL_CONTROL_U_KEYS:
        a_key = activate_key(u_key)
        rows.append({
            "u_key": u_key,
            "activate_key": a_key,
            "u_key_exists": int(u_key in inputs_meta),
            "activate_key_exists": int(a_key in inputs_meta),
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_INPUT_CHECK, index=False, encoding="utf-8-sig")
    return df


# ============================================================
# Schedules and comfort
# ============================================================
def is_occupied_simple_hydronic(time_s):
    hour = base.get_hour_of_day(time_s)
    dow = base.get_day_of_week(time_s)
    return bool(dow in [0, 1, 2, 3, 4] and 7.0 <= hour < 19.0)


def get_comfort_bounds(time_s):
    if is_occupied_simple_hydronic(time_s):
        return OCC_LOWER_C, OCC_UPPER_C
    return UNOCC_LOWER_C, UNOCC_UPPER_C


# ============================================================
# Control payloads
# ============================================================
def add_common_relaxed_setpoints(payload):
    add_temp_override(payload, TZMAX_NZ, 30.0)
    add_temp_override(payload, TZMAX_SZ, 30.0)

    add_temp_override(payload, TZMIN_NZ, 15.0)
    add_temp_override(payload, TZMIN_SZ, 10.0)

    add_temp_override(payload, TPRO_COO, 20.0)
    add_temp_override(payload, TPRO_HEA, 20.0)

    add_temp_override(payload, TSUP_AHU_COO_NZ, 20.0)
    add_temp_override(payload, TSUP_AHU_COO_SZ, 20.0)
    add_temp_override(payload, TSUP_EMI_COO_NZ, 20.0)
    add_temp_override(payload, TSUP_EMI_COO_SZ, 20.0)

    add_temp_override(payload, TSUP_AHU_HEA_NZ, 20.0)
    add_temp_override(payload, TSUP_AHU_HEA_SZ, 20.0)
    add_temp_override(payload, TSUP_EMI_HEA_NZ, 20.0)
    add_temp_override(payload, TSUP_EMI_HEA_SZ, 20.0)

    add_temp_override(payload, TSUP_AHU_NZ, 25.0)
    add_temp_override(payload, TSUP_AHU_SZ, 25.0)


def build_no_hvac_payload():
    payload = {}

    for k in MECHANICAL_COOLING_OFF_KEYS:
        add_override(payload, k, 0.0)

    for k in HEATING_OFF_KEYS:
        add_override(payload, k, 0.0)

    for k in AHU_FAN_KEYS:
        add_override(payload, k, 0.0)

    add_override(payload, BYPASS_NZ, 0.0)
    add_override(payload, BYPASS_SZ, 0.0)

    add_common_relaxed_setpoints(payload)

    return payload


def should_enable_free_cooling(payload):
    time_s = float(payload["time"])
    occupied = is_occupied_simple_hydronic(time_s)

    if occupied and not ALLOW_FREE_COOLING_DURING_OCCUPIED:
        return False, "occupied_blocked"

    tout_c = k_to_c(safe_get(payload, "weaSta_reaWeaTDryBul_y", np.nan))
    tn_c = k_to_c(safe_get(payload, ZONE_NZ_KEY, np.nan))
    ts_c = k_to_c(safe_get(payload, ZONE_SZ_KEY, np.nan))

    zone_avg = float(np.nanmean([tn_c, ts_c]))
    zone_max = float(np.nanmax([tn_c, ts_c]))

    if np.isnan(tout_c) or np.isnan(zone_avg):
        return False, "missing_temperature"

    if zone_max < FREE_COOLING_ZONE_OFF_C:
        return False, "zone_already_cool"

    if (
        zone_max >= FREE_COOLING_ZONE_ON_C
        and tout_c <= FREE_COOLING_MAX_OUTDOOR_C
        and (zone_avg - tout_c) >= FREE_COOLING_DELTA_ON_C
    ):
        return True, "free_cooling_on"

    return False, "condition_not_met"


def build_free_cooling_payload(free_cooling_on):
    payload = {}

    for k in MECHANICAL_COOLING_OFF_KEYS:
        add_override(payload, k, 0.0)

    for k in HEATING_OFF_KEYS:
        add_override(payload, k, 0.0)

    fan_value = FAN_ON_VALUE if free_cooling_on else 0.0
    bypass_value = 1.0 if free_cooling_on else 0.0

    for k in AHU_FAN_KEYS:
        add_override(payload, k, fan_value)

    add_override(payload, BYPASS_NZ, bypass_value)
    add_override(payload, BYPASS_SZ, bypass_value)

    add_common_relaxed_setpoints(payload)

    return payload


# ============================================================
# Row extraction
# ============================================================
def extract_row(payload, mode_name, step_i, free_cooling_on=0, free_cooling_reason=""):
    time_s = float(payload["time"])
    hour = base.get_hour_of_day(time_s)
    dow = base.get_day_of_week(time_s)

    day_of_year_0 = time_s / 86400.0
    day_of_year_1 = int(np.floor(day_of_year_0)) + 1
    month, day_of_month = get_month_day_from_doy(day_of_year_1)

    occupied = is_occupied_simple_hydronic(time_s)
    lower_c, upper_c = get_comfort_bounds(time_s)

    tn_c = k_to_c(safe_get(payload, ZONE_NZ_KEY, np.nan))
    ts_c = k_to_c(safe_get(payload, ZONE_SZ_KEY, np.nan))

    zone_values = [tn_c, ts_c]
    zone_avg = float(np.nanmean(zone_values))
    zone_max = float(np.nanmax(zone_values))
    zone_min = float(np.nanmin(zone_values))

    hot_discomfort = sum(max(0.0, t - upper_c) ** 2 for t in zone_values if not np.isnan(t))
    cold_discomfort = sum(max(0.0, lower_c - t) ** 2 for t in zone_values if not np.isnan(t))
    total_discomfort = hot_discomfort + cold_discomfort

    exceed_upper = int(zone_max > upper_c)
    exceed_lower = int(zone_min < lower_c)

    cooling_power_w = get_power_sum(payload, COOLING_POWER_KEYS)
    heating_power_w = get_power_sum(payload, HEATING_POWER_KEYS)
    fan_power_w = get_power_sum(payload, FAN_POWER_KEYS)
    total_power_w = get_power_sum(payload, ALL_POWER_KEYS)

    row = {
        "mode": mode_name,
        "step": step_i,
        "time_s": time_s,
        "elapsed_hour": step_i * STEP / 3600.0,
        "elapsed_day": step_i // 96 + 1,

        "day_of_year": day_of_year_1,
        "month": month,
        "day_of_month": day_of_month,
        "hour_of_day": hour,
        "day_of_week": dow,
        "occupied": int(occupied),

        "free_cooling_on": int(free_cooling_on),
        "free_cooling_reason": free_cooling_reason,

        "TZon_North_C": tn_c,
        "TZon_South_C": ts_c,
        "zone_temp_avg_C": zone_avg,
        "zone_temp_max_C": zone_max,
        "zone_temp_min_C": zone_min,

        "comfort_lower_C": lower_c,
        "comfort_upper_C": upper_c,
        "temp_discomfort_K2": total_discomfort,
        "hot_discomfort_K2": hot_discomfort,
        "cold_discomfort_K2": cold_discomfort,
        "comfort_violation": int(total_discomfort > 0),
        "exceed_upper": exceed_upper,
        "exceed_lower": exceed_lower,

        "cooling_power_W": cooling_power_w,
        "heating_power_W": heating_power_w,
        "fan_power_W": fan_power_w,
        "total_hvac_power_W": total_power_w,

        "cooling_energy_kWh": cooling_power_w * STEP / 3600.0 / 1000.0,
        "heating_energy_kWh": heating_power_w * STEP / 3600.0 / 1000.0,
        "fan_energy_kWh": fan_power_w * STEP / 3600.0 / 1000.0,
        "total_energy_kWh": total_power_w * STEP / 3600.0 / 1000.0,

        "TProCoo_supply_C": k_to_c(safe_get(payload, "heating_cooling_reaTSupProCoo_y", np.nan)),
        "TAhuSup_North_C": k_to_c(safe_get(payload, "ventilation_reaTSupAhuNz_y", np.nan)),
        "TAhuSup_South_C": k_to_c(safe_get(payload, "ventilation_reaTSupAhuSz_y", np.nan)),

        "outdoor_temp_C": k_to_c(safe_get(payload, "weaSta_reaWeaTDryBul_y", np.nan)),
        "wetbulb_temp_C": k_to_c(safe_get(payload, "weaSta_reaWeaTWetBul_y", np.nan)),
        "solar_global_W_m2": safe_get(payload, "weaSta_reaWeaHGloHor_y", np.nan),
        "relative_humidity": safe_get(payload, "weaSta_reaWeaRelHum_y", np.nan),
        "wind_speed_m_s": safe_get(payload, "weaSta_reaWeaWinSpe_y", np.nan),
    }

    return row


# ============================================================
# Summaries
# ============================================================
def summarize_group(g, keys):
    occ = g[g["occupied"] == 1]
    unocc = g[g["occupied"] == 0]
    fc = g[g["free_cooling_on"] == 1]

    dt_h = STEP / 3600.0

    def s(frame, col):
        return frame[col].sum() if len(frame) else 0.0

    def m(frame, col):
        return frame[col].mean() if len(frame) else np.nan

    def mx(frame, col):
        return frame[col].max() if len(frame) else np.nan

    def mn(frame, col):
        return frame[col].min() if len(frame) else np.nan

    out = dict(keys)

    out.update({
        "n_steps": len(g),
        "duration_hours": len(g) * dt_h,

        "free_cooling_hours": s(g, "free_cooling_on") * dt_h,
        "free_cooling_energy_kWh": s(fc, "total_energy_kWh"),
        "free_cooling_fan_energy_kWh": s(fc, "fan_energy_kWh"),

        "total_energy_kWh": s(g, "total_energy_kWh"),
        "cooling_energy_kWh": s(g, "cooling_energy_kWh"),
        "heating_energy_kWh": s(g, "heating_energy_kWh"),
        "fan_energy_kWh": s(g, "fan_energy_kWh"),

        "mean_total_hvac_power_W": m(g, "total_hvac_power_W"),
        "mean_fan_power_W": m(g, "fan_power_W"),

        "north_mean_C": m(g, "TZon_North_C"),
        "north_max_C": mx(g, "TZon_North_C"),
        "north_min_C": mn(g, "TZon_North_C"),

        "south_mean_C": m(g, "TZon_South_C"),
        "south_max_C": mx(g, "TZon_South_C"),
        "south_min_C": mn(g, "TZon_South_C"),

        "zone_mean_C": m(g, "zone_temp_avg_C"),
        "zone_max_C": mx(g, "zone_temp_max_C"),
        "zone_min_C": mn(g, "zone_temp_min_C"),

        "occupied_mean_zone_C": m(occ, "zone_temp_avg_C"),
        "occupied_max_zone_C": mx(occ, "zone_temp_max_C"),
        "occupied_violation_hours": s(occ, "comfort_violation") * dt_h,
        "occupied_over_upper_hours": s(occ, "exceed_upper") * dt_h,
        "occupied_below_lower_hours": s(occ, "exceed_lower") * dt_h,
        "occupied_discomfort": s(occ, "temp_discomfort_K2"),

        "unoccupied_mean_zone_C": m(unocc, "zone_temp_avg_C"),
        "unoccupied_max_zone_C": mx(unocc, "zone_temp_max_C"),
        "unoccupied_violation_hours": s(unocc, "comfort_violation") * dt_h,
        "unoccupied_over_upper_hours": s(unocc, "exceed_upper") * dt_h,
        "unoccupied_below_lower_hours": s(unocc, "exceed_lower") * dt_h,
        "unoccupied_discomfort": s(unocc, "temp_discomfort_K2"),

        "outdoor_mean_C": m(g, "outdoor_temp_C"),
        "outdoor_max_C": mx(g, "outdoor_temp_C"),
        "outdoor_min_C": mn(g, "outdoor_temp_C"),
        "solar_global_max_W_m2": mx(g, "solar_global_W_m2"),
    })

    return out


def make_summaries(df):
    summary_rows = []
    daily_rows = []
    monthly_rows = []

    for mode, g_mode in df.groupby("mode"):
        summary_rows.append(summarize_group(g_mode, {"mode": mode, "period": "Jun01-Aug31"}))

        for (month, day), g_day in g_mode.groupby(["month", "day_of_month"]):
            daily_rows.append(
                summarize_group(
                    g_day,
                    {
                        "mode": mode,
                        "month": int(month),
                        "day_of_month": int(day),
                    },
                )
            )

        for month, g_month in g_mode.groupby("month"):
            monthly_rows.append(
                summarize_group(
                    g_month,
                    {
                        "mode": mode,
                        "month": int(month),
                    },
                )
            )

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(daily_rows),
        pd.DataFrame(monthly_rows),
    )


def make_daily_comparison(daily):
    keep = [
        "mode", "month", "day_of_month",
        "north_mean_C", "north_max_C",
        "south_mean_C", "south_max_C",
        "zone_mean_C", "zone_max_C",
        "occupied_max_zone_C",
        "occupied_violation_hours",
        "unoccupied_max_zone_C",
        "unoccupied_violation_hours",
        "free_cooling_hours",
        "total_energy_kWh",
        "fan_energy_kWh",
        "outdoor_mean_C", "outdoor_max_C", "outdoor_min_C",
        "solar_global_max_W_m2",
    ]

    d = daily[keep].copy()

    wide = d.pivot_table(
        index=["month", "day_of_month"],
        columns="mode",
        values=[c for c in keep if c not in ["mode", "month", "day_of_month"]],
        aggfunc="first",
    )

    wide.columns = [f"{metric}__{mode}" for metric, mode in wide.columns]
    wide = wide.reset_index()

    # Add simple deltas if both modes exist
    if "zone_mean_C__no_hvac" in wide.columns and "zone_mean_C__free_cooling_rule" in wide.columns:
        wide["delta_zone_mean_C_freecooling_minus_nohvac"] = (
            wide["zone_mean_C__free_cooling_rule"] - wide["zone_mean_C__no_hvac"]
        )
        wide["delta_zone_max_C_freecooling_minus_nohvac"] = (
            wide["zone_max_C__free_cooling_rule"] - wide["zone_max_C__no_hvac"]
        )
        wide["delta_occupied_violation_h_freecooling_minus_nohvac"] = (
            wide["occupied_violation_hours__free_cooling_rule"] - wide["occupied_violation_hours__no_hvac"]
        )
        wide["delta_energy_kWh_freecooling_minus_nohvac"] = (
            wide["total_energy_kWh__free_cooling_rule"] - wide["total_energy_kWh__no_hvac"]
        )

    return wide


# ============================================================
# Run mode
# ============================================================
def run_mode(testid, mode_name, inputs_meta):
    print("\n====================================================")
    print("Running mode:", mode_name)
    print("====================================================")

    payload = initialize_case(testid)
    rows = []

    for i in range(N_STEPS):
        if mode_name == "no_hvac":
            control_payload_full = build_no_hvac_payload()
            free_cooling_on = False
            reason = "no_hvac"
        elif mode_name == "free_cooling_rule":
            free_cooling_on, reason = should_enable_free_cooling(payload)
            control_payload_full = build_free_cooling_payload(free_cooling_on)
        else:
            raise ValueError(mode_name)

        control_payload, missing = filter_payload_by_inputs(control_payload_full, inputs_meta)

        if i == 0 and missing:
            print("[WARN] Missing inputs removed:")
            for k in missing[:50]:
                print(" ", k)

        payload = advance_case(testid, control_payload)
        row = extract_row(
            payload=payload,
            mode_name=mode_name,
            step_i=i,
            free_cooling_on=int(free_cooling_on),
            free_cooling_reason=reason,
        )
        rows.append(row)

        if i % 96 == 0:
            print(
                f"{mode_name} | "
                f"day={row['elapsed_day']:03d}, "
                f"{row['month']:02d}-{row['day_of_month']:02d}, "
                f"hour={row['hour_of_day']:.1f}, "
                f"FC={row['free_cooling_on']}, "
                f"Tout={row['outdoor_temp_C']:.2f}C, "
                f"TN={row['TZon_North_C']:.2f}C, "
                f"TS={row['TZon_South_C']:.2f}C, "
                f"Tmax={row['zone_temp_max_C']:.2f}C, "
                f"Ptot={row['total_hvac_power_W']:.1f}W"
            )

        if i > 0 and i % (96 * 10) == 0:
            pd.DataFrame(rows).to_csv(
                SCRIPT_DIR / f"tmp_9_2C_{mode_name}.csv",
                index=False,
                encoding="utf-8-sig",
            )

    return pd.DataFrame(rows)


# ============================================================
# Main
# ============================================================
def main():
    print("\n====================================================")
    print("9-2C: Jun 1 - Aug 31 no-HVAC vs free cooling")
    print("Testcase:", TESTCASE_NAME)
    print("START_TIME_S:", START_TIME_S)
    print("END_TIME_S:", END_TIME_S)
    print("N_DAYS:", N_DAYS)
    print("N_STEPS per mode:", N_STEPS)
    print("====================================================")

    if base.RESET_BOPTEST_BEFORE_SELECT:
        base.reset_boptest_services()

    if not base.wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready.")

    testid = select_testcase(max_retries=1)
    print("testid =", testid)

    set_step(testid)

    inputs_meta = get_inputs_metadata(testid)
    input_check = check_input_keys(inputs_meta)
    print("\nInput check:")
    print(input_check[["u_key", "u_key_exists", "activate_key_exists"]].to_string(index=False))

    all_details = []

    for mode_name in ["no_hvac", "free_cooling_rule"]:
        df_mode = run_mode(testid, mode_name, inputs_meta)
        all_details.append(df_mode)

        pd.concat(all_details, ignore_index=True).to_csv(
            OUT_DETAIL,
            index=False,
            encoding="utf-8-sig",
        )

    df = pd.concat(all_details, ignore_index=True)

    summary, daily, monthly = make_summaries(df)
    daily_comparison = make_daily_comparison(daily)

    df.to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")
    daily.to_csv(OUT_DAILY, index=False, encoding="utf-8-sig")
    monthly.to_csv(OUT_MONTHLY, index=False, encoding="utf-8-sig")
    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    daily_comparison.to_csv(OUT_COMPARISON_DAILY, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("9-2C finished.")
    print("Saved files:")
    print(OUT_DETAIL)
    print(OUT_DAILY)
    print(OUT_MONTHLY)
    print(OUT_SUMMARY)
    print(OUT_COMPARISON_DAILY)
    print(OUT_INPUT_CHECK)
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 360)

    print("\nSummary:")
    show_cols = [
        "mode",
        "total_energy_kWh",
        "fan_energy_kWh",
        "free_cooling_hours",
        "north_mean_C",
        "north_max_C",
        "south_mean_C",
        "south_max_C",
        "zone_mean_C",
        "zone_max_C",
        "occupied_mean_zone_C",
        "occupied_max_zone_C",
        "occupied_violation_hours",
        "unoccupied_mean_zone_C",
        "unoccupied_max_zone_C",
        "unoccupied_violation_hours",
        "outdoor_mean_C",
        "outdoor_max_C",
        "outdoor_min_C",
    ]
    print(summary[show_cols].to_string(index=False))

    print("\nMonthly:")
    print(monthly[[
        "mode",
        "month",
        "zone_mean_C",
        "zone_max_C",
        "occupied_max_zone_C",
        "occupied_violation_hours",
        "unoccupied_max_zone_C",
        "unoccupied_violation_hours",
        "free_cooling_hours",
        "total_energy_kWh",
        "fan_energy_kWh",
        "outdoor_mean_C",
        "outdoor_max_C",
        "outdoor_min_C",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()