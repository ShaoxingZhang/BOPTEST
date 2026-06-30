from pathlib import Path
import time
import requests
import numpy as np
import pandas as pd

import train_complex_air_ppo_sat_chw as base


# ============================================================
# 9-1G: very short action/output connectivity check
#
# Purpose:
#   Check whether control actions actually affect outputs.
#
# Key correction:
#   Use official output variables directly:
#       structure_reaTZonNz_y
#       structure_reaTZonSz_y
#   Do NOT auto-detect zone temperature keys.
#
# Test length:
#   6 hours = 24 steps, just to see whether outputs move.
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

API_URL = "http://127.0.0.1:8000"
TESTCASE_NAME = "multizone_office_simple_hydronic"

START_TIME_S = 18338400
WARMUP_PERIOD_S = 0

STEP = 900
N_STEPS = 24  # 6 hours, very short test

OUT_DETAIL = SCRIPT_DIR / "simple_hydronic_9_1G_action_check_detail.csv"
OUT_SUMMARY = SCRIPT_DIR / "simple_hydronic_9_1G_action_check_summary.csv"
OUT_INPUT_CHECK = SCRIPT_DIR / "simple_hydronic_9_1G_input_key_check.csv"


# ============================================================
# Official output keys from documentation
# ============================================================
ZONE_TEMP_KEYS = [
    "structure_reaTZonNz_y",
    "structure_reaTZonSz_y",
]

ZONE_TEMP_PERC_KEYS = [
    "structure_reaTZonPercHighNz_y",
    "structure_reaTZonPercHighSz_y",
    "structure_reaTZonPercLowNz_y",
    "structure_reaTZonPercLowSz_y",
]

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
    "ventilation_reaPAhuRetNz_y",
    "ventilation_reaPAhuRetSz_y",
    "ventilation_reaPAhuSupNz_y",
    "ventilation_reaPAhuSupSz_y",
]

ALL_POWER_KEYS = COOLING_POWER_KEYS + HEATING_POWER_KEYS + FAN_POWER_KEYS

TEMP_OUTPUT_KEYS = [
    "heating_cooling_reaTSupProCoo_y",
    "heating_cooling_reaTRetProCoo_y",
    "heating_cooling_reaTSupAhuCooNz_y",
    "heating_cooling_reaTSupAhuCooSz_y",
    "heating_cooling_reaTSupEmiCooNz_y",
    "heating_cooling_reaTSupEmiCooSz_y",
    "ventilation_reaTSupAhuNz_y",
    "ventilation_reaTSupAhuSz_y",
    "ventilation_reaTRetAhuNz_y",
    "ventilation_reaTRetAhuSz_y",
]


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

COOLING_ON_KEYS = [
    "bms_ovePrfAhuCooNz_u",
    "bms_ovePrfAhuCooSz_u",
    "bms_ovePrfEmiCooNz_u",
    "bms_ovePrfEmiCooSz_u",
    "bms_ovePrfProCoo_u",
    "bms_ovePrfAhuSupNz_u",
    "bms_ovePrfAhuSupSz_u",
    "bms_ovePrfAhuRetNz_u",
    "bms_ovePrfAhuRetSz_u",
    "bms_oveValPosAhuCooNz_u",
    "bms_oveValPosAhuCooSz_u",
    "bms_oveValPosEmiCooNz_u",
    "bms_oveValPosEmiCooSz_u",
]

HEATING_OFF_KEYS = [
    "bms_ovePrfAhuHeaNz_u",
    "bms_ovePrfAhuHeaSz_u",
    "bms_ovePrfEmiHeaNz_u",
    "bms_ovePrfEmiHeaSz_u",
    "bms_ovePrfProHea_u",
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
] + COOLING_ON_KEYS + HEATING_OFF_KEYS


# ============================================================
# Helpers
# ============================================================
def c_to_k(c):
    return float(c) + 273.15


def k_to_c(k):
    if pd.isna(k):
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
            data = request_json(
                "post",
                f"/testcases/{TESTCASE_NAME}/select",
                timeout=900,
            )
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
    data = request_json(
        "post",
        f"/advance/{testid}",
        control_payload,
        timeout=300,
    )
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


# ============================================================
# Control payload builders
# ============================================================
def payload_default():
    return {}


def payload_setpoint_aggressive():
    payload = {}

    add_temp_override(payload, TZMAX_NZ, 24.0)
    add_temp_override(payload, TZMAX_SZ, 24.0)
    add_temp_override(payload, TZMIN_NZ, 15.0)
    add_temp_override(payload, TZMIN_SZ, 10.0)

    add_temp_override(payload, TPRO_COO, 8.0)
    add_temp_override(payload, TPRO_HEA, 20.0)

    add_temp_override(payload, TSUP_AHU_COO_NZ, 8.0)
    add_temp_override(payload, TSUP_AHU_COO_SZ, 8.0)
    add_temp_override(payload, TSUP_EMI_COO_NZ, 8.0)
    add_temp_override(payload, TSUP_EMI_COO_SZ, 8.0)

    add_temp_override(payload, TSUP_AHU_HEA_NZ, 20.0)
    add_temp_override(payload, TSUP_AHU_HEA_SZ, 20.0)
    add_temp_override(payload, TSUP_EMI_HEA_NZ, 20.0)
    add_temp_override(payload, TSUP_EMI_HEA_SZ, 20.0)

    add_temp_override(payload, TSUP_AHU_NZ, 16.0)
    add_temp_override(payload, TSUP_AHU_SZ, 16.0)

    return payload


def payload_force_on_aggressive():
    payload = payload_setpoint_aggressive()

    for k in COOLING_ON_KEYS:
        add_override(payload, k, 1.0)

    for k in HEATING_OFF_KEYS:
        add_override(payload, k, 0.0)

    add_override(payload, BYPASS_NZ, 0.0)
    add_override(payload, BYPASS_SZ, 0.0)

    return payload


def payload_force_on_relaxed():
    payload = {}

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

    for k in COOLING_ON_KEYS:
        add_override(payload, k, 1.0)

    for k in HEATING_OFF_KEYS:
        add_override(payload, k, 0.0)

    add_override(payload, BYPASS_NZ, 0.0)
    add_override(payload, BYPASS_SZ, 0.0)

    return payload


def payload_force_off():
    payload = {}

    for k in COOLING_ON_KEYS:
        add_override(payload, k, 0.0)

    for k in HEATING_OFF_KEYS:
        add_override(payload, k, 0.0)

    add_override(payload, BYPASS_NZ, 0.0)
    add_override(payload, BYPASS_SZ, 0.0)

    add_temp_override(payload, TZMAX_NZ, 30.0)
    add_temp_override(payload, TZMAX_SZ, 30.0)
    add_temp_override(payload, TZMIN_NZ, 15.0)
    add_temp_override(payload, TZMIN_SZ, 10.0)

    add_temp_override(payload, TPRO_COO, 20.0)
    add_temp_override(payload, TPRO_HEA, 20.0)
    add_temp_override(payload, TSUP_AHU_NZ, 25.0)
    add_temp_override(payload, TSUP_AHU_SZ, 25.0)

    return payload


CASES = [
    ("default_empty_control", payload_default),
    ("setpoint_aggressive_Tz24_TPro8", payload_setpoint_aggressive),
    ("force_on_aggressive_Tz24_TPro8", payload_force_on_aggressive),
    ("force_on_relaxed_Tz30_TPro20", payload_force_on_relaxed),
    ("force_off_no_hvac", payload_force_off),
]


# ============================================================
# Data extraction
# ============================================================
def extract_row(payload, case_name, step_i):
    time_s = float(payload["time"])
    hour = base.get_hour_of_day(time_s)
    dow = base.get_day_of_week(time_s)

    tz_nz_c = k_to_c(safe_get(payload, "structure_reaTZonNz_y", np.nan))
    tz_sz_c = k_to_c(safe_get(payload, "structure_reaTZonSz_y", np.nan))

    zone_avg = float(np.nanmean([tz_nz_c, tz_sz_c]))
    zone_max = float(np.nanmax([tz_nz_c, tz_sz_c]))
    zone_min = float(np.nanmin([tz_nz_c, tz_sz_c]))

    cooling_power = sum(float(safe_get(payload, k, 0.0)) for k in COOLING_POWER_KEYS)
    heating_power = sum(float(safe_get(payload, k, 0.0)) for k in HEATING_POWER_KEYS)
    fan_power = sum(float(safe_get(payload, k, 0.0)) for k in FAN_POWER_KEYS)
    total_power = sum(float(safe_get(payload, k, 0.0)) for k in ALL_POWER_KEYS)

    row = {
        "case": case_name,
        "step": step_i,
        "time_s": time_s,
        "elapsed_hour": step_i * STEP / 3600.0,
        "day_of_week": dow,
        "hour_of_day": hour,

        "TZon_North_C": tz_nz_c,
        "TZon_South_C": tz_sz_c,
        "TZon_avg_C": zone_avg,
        "TZon_max_C": zone_max,
        "TZon_min_C": zone_min,

        "cooling_power_W": cooling_power,
        "heating_power_W": heating_power,
        "fan_power_W": fan_power,
        "total_hvac_power_W": total_power,

        "cooling_energy_kWh": cooling_power * STEP / 3600.0 / 1000.0,
        "heating_energy_kWh": heating_power * STEP / 3600.0 / 1000.0,
        "fan_energy_kWh": fan_power * STEP / 3600.0 / 1000.0,
        "total_energy_kWh": total_power * STEP / 3600.0 / 1000.0,

        "TProCoo_supply_C": k_to_c(safe_get(payload, "heating_cooling_reaTSupProCoo_y", np.nan)),
        "TProCoo_return_C": k_to_c(safe_get(payload, "heating_cooling_reaTRetProCoo_y", np.nan)),
        "TAhuSup_North_C": k_to_c(safe_get(payload, "ventilation_reaTSupAhuNz_y", np.nan)),
        "TAhuSup_South_C": k_to_c(safe_get(payload, "ventilation_reaTSupAhuSz_y", np.nan)),

        "Tout_C": k_to_c(safe_get(payload, "weaSta_reaWeaTDryBul_y", np.nan)),
        "Solar_global_W_m2": safe_get(payload, "weaSta_reaWeaHGloHor_y", np.nan),
    }

    # detailed power outputs
    for k in ALL_POWER_KEYS:
        row[k] = safe_get(payload, k, np.nan)

    # raw control feedback if BOPTEST returns it
    for u_key in ALL_CONTROL_U_KEYS:
        a_key = activate_key(u_key)
        if a_key in payload:
            row[f"raw__{a_key}"] = payload[a_key]
        if u_key in payload:
            v = payload[u_key]
            if isinstance(v, (int, float, np.floating)) and 250 <= v <= 330:
                row[f"raw__{u_key}_C"] = k_to_c(v)
            else:
                row[f"raw__{u_key}"] = v

    return row


def summarize_case(df_case):
    g = df_case.copy()

    return {
        "case": g["case"].iloc[0],
        "steps": len(g),
        "duration_h": len(g) * STEP / 3600.0,

        "first_TZon_North_C": g["TZon_North_C"].iloc[0],
        "last_TZon_North_C": g["TZon_North_C"].iloc[-1],
        "delta_TZon_North_C": g["TZon_North_C"].iloc[-1] - g["TZon_North_C"].iloc[0],

        "first_TZon_South_C": g["TZon_South_C"].iloc[0],
        "last_TZon_South_C": g["TZon_South_C"].iloc[-1],
        "delta_TZon_South_C": g["TZon_South_C"].iloc[-1] - g["TZon_South_C"].iloc[0],

        "mean_TZon_avg_C": g["TZon_avg_C"].mean(),
        "max_TZon_max_C": g["TZon_max_C"].max(),
        "min_TZon_min_C": g["TZon_min_C"].min(),

        "mean_total_hvac_power_W": g["total_hvac_power_W"].mean(),
        "max_total_hvac_power_W": g["total_hvac_power_W"].max(),
        "total_energy_kWh": g["total_energy_kWh"].sum(),

        "mean_cooling_power_W": g["cooling_power_W"].mean(),
        "max_cooling_power_W": g["cooling_power_W"].max(),
        "cooling_energy_kWh": g["cooling_energy_kWh"].sum(),

        "mean_fan_power_W": g["fan_power_W"].mean(),
        "fan_energy_kWh": g["fan_energy_kWh"].sum(),

        "mean_TProCoo_supply_C": g["TProCoo_supply_C"].mean(),
        "last_TProCoo_supply_C": g["TProCoo_supply_C"].iloc[-1],

        "mean_TAhuSup_North_C": g["TAhuSup_North_C"].mean(),
        "mean_TAhuSup_South_C": g["TAhuSup_South_C"].mean(),
    }


def check_input_keys(inputs_meta):
    rows = []

    for u_key in ALL_CONTROL_U_KEYS:
        a_key = activate_key(u_key)

        rows.append({
            "u_key": u_key,
            "activate_key": a_key,
            "u_key_exists": int(u_key in inputs_meta),
            "activate_key_exists": int(a_key in inputs_meta),
            "u_meta": str(inputs_meta.get(u_key, ""))[:300],
            "activate_meta": str(inputs_meta.get(a_key, ""))[:300],
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_INPUT_CHECK, index=False, encoding="utf-8-sig")
    return df


# ============================================================
# Main
# ============================================================
def main():
    print("\n====================================================")
    print("9-1G action/output connectivity check")
    print("Testcase:", TESTCASE_NAME)
    print("Start time:", START_TIME_S)
    print("No warmup")
    print("Steps:", N_STEPS)
    print("====================================================")

    if base.RESET_BOPTEST_BEFORE_SELECT:
        base.reset_boptest_services()

    if not base.wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready.")

    testid = select_testcase(max_retries=1)
    print("testid =", testid)

    set_step(testid)

    inputs_meta = get_inputs_metadata(testid)
    df_input_check = check_input_keys(inputs_meta)

    print("\nInput key check summary:")
    print(df_input_check[["u_key", "u_key_exists", "activate_key_exists"]].to_string(index=False))

    all_rows = []
    summary_rows = []

    for case_name, payload_func in CASES:
        print("\n====================================================")
        print("Running case:", case_name)
        print("====================================================")

        payload = initialize_case(testid)

        control_payload_full = payload_func()
        control_payload, missing = filter_payload_by_inputs(control_payload_full, inputs_meta)

        print("Payload full size:", len(control_payload_full))
        print("Payload filtered size:", len(control_payload))
        if missing:
            print("[WARN] Missing input keys, removed from payload:")
            for k in missing[:50]:
                print(" ", k)

        rows = []

        for i in range(N_STEPS):
            payload = advance_case(testid, control_payload)
            row = extract_row(payload, case_name, i)
            rows.append(row)

            if i % 4 == 0:
                print(
                    f"step={i:02d}, "
                    f"time={row['time_s']:.0f}, "
                    f"hour={row['hour_of_day']:.2f}, "
                    f"Tout={row['Tout_C']:.2f}C, "
                    f"TN={row['TZon_North_C']:.2f}C, "
                    f"TS={row['TZon_South_C']:.2f}C, "
                    f"Ptot={row['total_hvac_power_W']:.1f}W, "
                    f"Pcool={row['cooling_power_W']:.1f}W, "
                    f"Pfan={row['fan_power_W']:.1f}W, "
                    f"TProCooSup={row['TProCoo_supply_C']:.2f}C"
                )

        df_case = pd.DataFrame(rows)
        all_rows.append(df_case)

        summary = summarize_case(df_case)
        summary_rows.append(summary)

        pd.concat(all_rows, ignore_index=True).to_csv(
            OUT_DETAIL,
            index=False,
            encoding="utf-8-sig",
        )

        pd.DataFrame(summary_rows).to_csv(
            OUT_SUMMARY,
            index=False,
            encoding="utf-8-sig",
        )

        print("\nCase summary:")
        print(pd.DataFrame([summary]).T)

    df_all = pd.concat(all_rows, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows)

    df_all.to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")
    summary_df.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("9-1G finished.")
    print("Saved files:")
    print(OUT_DETAIL)
    print(OUT_SUMMARY)
    print(OUT_INPUT_CHECK)
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 360)

    keep_cols = [
        "case",
        "total_energy_kWh",
        "mean_total_hvac_power_W",
        "mean_cooling_power_W",
        "mean_fan_power_W",
        "first_TZon_North_C",
        "last_TZon_North_C",
        "delta_TZon_North_C",
        "first_TZon_South_C",
        "last_TZon_South_C",
        "delta_TZon_South_C",
        "mean_TProCoo_supply_C",
        "last_TProCoo_supply_C",
    ]

    print("\nFinal comparison:")
    print(summary_df[keep_cols].to_string(index=False))


if __name__ == "__main__":
    main()