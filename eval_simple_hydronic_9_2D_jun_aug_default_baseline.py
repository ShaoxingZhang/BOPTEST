from pathlib import Path
import time
import requests
import numpy as np
import pandas as pd

import train_complex_air_ppo_sat_chw as base


# ============================================================
# 9-2D: Jun 1 - Aug 31 official default baseline
#
# Mode:
#   default_baseline:
#       No override payload.
#       Let the official BMS baseline controller operate.
#
# Purpose:
#   Evaluate official rule-based/local-loop baseline over Jun-Aug.
#   This is the key reference before RL optimization.
#
# Official output keys:
#   structure_reaTZonNz_y
#   structure_reaTZonSz_y
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

API_URL = "http://127.0.0.1:8000"
TESTCASE_NAME = "multizone_office_simple_hydronic"

# Non-leap year:
# Jun 1 00:00 = day index 151
# Sep 1 00:00 = day index 243
START_TIME_S = 151 * 86400
END_TIME_S = 243 * 86400
WARMUP_PERIOD_S = 0

STEP = 900
N_DAYS = int((END_TIME_S - START_TIME_S) / 86400)
N_STEPS = N_DAYS * 24 * 4

OUT_DETAIL = SCRIPT_DIR / "simple_hydronic_9_2D_jun_aug_default_baseline_detail.csv"
OUT_DAILY = SCRIPT_DIR / "simple_hydronic_9_2D_jun_aug_default_baseline_daily.csv"
OUT_MONTHLY = SCRIPT_DIR / "simple_hydronic_9_2D_jun_aug_default_baseline_monthly.csv"
OUT_SUMMARY = SCRIPT_DIR / "simple_hydronic_9_2D_jun_aug_default_baseline_summary.csv"


# ============================================================
# Comfort evaluation
# We use 20-26 C as evaluation comfort band.
# Official default BMS uses 21/25 C when occupied.
# ============================================================
OCC_LOWER_C = 20.0
OCC_UPPER_C = 26.0

UNOCC_LOWER_C = 18.0
UNOCC_UPPER_C = 30.0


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

MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


# ============================================================
# Helpers
# ============================================================
def k_to_c(k):
    if k is None or pd.isna(k):
        return np.nan
    return float(k) - 273.15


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


def advance_case(testid, control_payload=None):
    if control_payload is None:
        control_payload = {}

    data = request_json("post", f"/advance/{testid}", control_payload, timeout=300)
    payload = unwrap_payload(data)

    if not isinstance(payload, dict):
        raise RuntimeError(f"Cannot parse advance payload: {data}")

    return payload


# ============================================================
# Schedule and comfort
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
# Row extraction
# ============================================================
def extract_row(payload, step_i):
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

    energy_kwh = total_power_w * STEP / 3600.0 / 1000.0
    cooling_energy_kwh = cooling_power_w * STEP / 3600.0 / 1000.0
    heating_energy_kwh = heating_power_w * STEP / 3600.0 / 1000.0
    fan_energy_kwh = fan_power_w * STEP / 3600.0 / 1000.0

    try:
        price_features = base.get_price_features(time_s, PRICE_TIMES, PRICE_VALUES)
        electricity_price = price_features["electricity_price"]
        high_price_flag = price_features["high_price_flag"]
    except Exception:
        electricity_price = 0.0
        high_price_flag = 0

    electricity_cost = energy_kwh * electricity_price

    row = {
        "mode": "default_baseline",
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

        "cooling_energy_kWh": cooling_energy_kwh,
        "heating_energy_kWh": heating_energy_kwh,
        "fan_energy_kWh": fan_energy_kwh,
        "total_energy_kWh": energy_kwh,

        "electricity_price": electricity_price,
        "electricity_cost": electricity_cost,
        "high_price_flag": high_price_flag,

        "TProCoo_supply_C": k_to_c(safe_get(payload, "heating_cooling_reaTSupProCoo_y", np.nan)),
        "TProCoo_return_C": k_to_c(safe_get(payload, "heating_cooling_reaTRetProCoo_y", np.nan)),
        "TAhuSup_North_C": k_to_c(safe_get(payload, "ventilation_reaTSupAhuNz_y", np.nan)),
        "TAhuSup_South_C": k_to_c(safe_get(payload, "ventilation_reaTSupAhuSz_y", np.nan)),
        "TAhuRet_North_C": k_to_c(safe_get(payload, "ventilation_reaTRetAhuNz_y", np.nan)),
        "TAhuRet_South_C": k_to_c(safe_get(payload, "ventilation_reaTRetAhuSz_y", np.nan)),

        "outdoor_temp_C": k_to_c(safe_get(payload, "weaSta_reaWeaTDryBul_y", np.nan)),
        "wetbulb_temp_C": k_to_c(safe_get(payload, "weaSta_reaWeaTWetBul_y", np.nan)),
        "solar_global_W_m2": safe_get(payload, "weaSta_reaWeaHGloHor_y", np.nan),
        "relative_humidity": safe_get(payload, "weaSta_reaWeaRelHum_y", np.nan),
        "wind_speed_m_s": safe_get(payload, "weaSta_reaWeaWinSpe_y", np.nan),
    }

    for k in ALL_POWER_KEYS:
        row[k] = safe_get(payload, k, np.nan)

    return row


# ============================================================
# Summary
# ============================================================
def summarize_group(g, keys):
    occ = g[g["occupied"] == 1]
    unocc = g[g["occupied"] == 0]
    high = g[g["high_price_flag"] == 1]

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

        "total_energy_kWh": s(g, "total_energy_kWh"),
        "cooling_energy_kWh": s(g, "cooling_energy_kWh"),
        "heating_energy_kWh": s(g, "heating_energy_kWh"),
        "fan_energy_kWh": s(g, "fan_energy_kWh"),
        "total_electricity_cost": s(g, "electricity_cost"),
        "high_price_energy_kWh": s(high, "total_energy_kWh"),
        "high_price_electricity_cost": s(high, "electricity_cost"),

        "mean_total_hvac_power_W": m(g, "total_hvac_power_W"),
        "mean_cooling_power_W": m(g, "cooling_power_W"),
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
        "occupied_min_zone_C": mn(occ, "zone_temp_min_C"),
        "occupied_violation_hours": s(occ, "comfort_violation") * dt_h,
        "occupied_over_upper_hours": s(occ, "exceed_upper") * dt_h,
        "occupied_below_lower_hours": s(occ, "exceed_lower") * dt_h,
        "occupied_discomfort": s(occ, "temp_discomfort_K2"),

        "unoccupied_mean_zone_C": m(unocc, "zone_temp_avg_C"),
        "unoccupied_max_zone_C": mx(unocc, "zone_temp_max_C"),
        "unoccupied_min_zone_C": mn(unocc, "zone_temp_min_C"),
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

    summary_rows.append(
        summarize_group(df, {"mode": "default_baseline", "period": "Jun01-Aug31"})
    )

    for (month, day), g_day in df.groupby(["month", "day_of_month"]):
        daily_rows.append(
            summarize_group(
                g_day,
                {
                    "mode": "default_baseline",
                    "month": int(month),
                    "day_of_month": int(day),
                },
            )
        )

    for month, g_month in df.groupby("month"):
        monthly_rows.append(
            summarize_group(
                g_month,
                {
                    "mode": "default_baseline",
                    "month": int(month),
                },
            )
        )

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(daily_rows),
        pd.DataFrame(monthly_rows),
    )


# ============================================================
# Main
# ============================================================
def main():
    print("\n====================================================")
    print("9-2D: Jun 1 - Aug 31 official default baseline")
    print("TESTCASE:", TESTCASE_NAME)
    print("START_TIME_S:", START_TIME_S)
    print("END_TIME_S:", END_TIME_S)
    print("N_DAYS:", N_DAYS)
    print("N_STEPS:", N_STEPS)
    print("No override payload will be sent.")
    print("====================================================")

    if base.RESET_BOPTEST_BEFORE_SELECT:
        base.reset_boptest_services()

    if not base.wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready.")

    testid = select_testcase(max_retries=1)
    print("testid =", testid)

    set_step(testid)

    global PRICE_TIMES, PRICE_VALUES
    try:
        first_payload = initialize_case(testid)
        PRICE_TIMES, PRICE_VALUES, _, price_point_name = base.prepare_price_series(
            testid=testid,
            start_time_s=first_payload["time"],
        )
        print("Using price point:", price_point_name)
    except Exception as e:
        print("[WARN] price forecast failed, use zero price:", e)
        PRICE_TIMES = np.arange(START_TIME_S, START_TIME_S + N_STEPS * STEP + STEP, STEP)
        PRICE_VALUES = np.zeros_like(PRICE_TIMES, dtype=float)

    payload = initialize_case(testid)

    rows = []

    for i in range(N_STEPS):
        payload = advance_case(testid, {})
        row = extract_row(payload, i)
        rows.append(row)

        if i % 96 == 0:
            print(
                f"day={row['elapsed_day']:03d}, "
                f"{row['month']:02d}-{row['day_of_month']:02d}, "
                f"hour={row['hour_of_day']:.1f}, "
                f"occ={row['occupied']}, "
                f"Tout={row['outdoor_temp_C']:.2f}C, "
                f"TN={row['TZon_North_C']:.2f}C, "
                f"TS={row['TZon_South_C']:.2f}C, "
                f"Tmax={row['zone_temp_max_C']:.2f}C, "
                f"Ptot={row['total_hvac_power_W']:.1f}W, "
                f"Pcool={row['cooling_power_W']:.1f}W, "
                f"Pfan={row['fan_power_W']:.1f}W"
            )

        if i > 0 and i % (96 * 10) == 0:
            pd.DataFrame(rows).to_csv(
                OUT_DETAIL,
                index=False,
                encoding="utf-8-sig",
            )

    df = pd.DataFrame(rows)

    summary, daily, monthly = make_summaries(df)

    df.to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")
    daily.to_csv(OUT_DAILY, index=False, encoding="utf-8-sig")
    monthly.to_csv(OUT_MONTHLY, index=False, encoding="utf-8-sig")
    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("9-2D default baseline finished.")
    print("Saved files:")
    print(OUT_DETAIL)
    print(OUT_DAILY)
    print(OUT_MONTHLY)
    print(OUT_SUMMARY)
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 360)

    show_cols = [
        "mode",
        "total_energy_kWh",
        "cooling_energy_kWh",
        "fan_energy_kWh",
        "total_electricity_cost",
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

    print("\nSummary:")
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
        "total_energy_kWh",
        "cooling_energy_kWh",
        "fan_energy_kWh",
        "outdoor_mean_C",
        "outdoor_max_C",
        "outdoor_min_C",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()