from pathlib import Path
import time
import requests
import numpy as np
import pandas as pd

import train_complex_air_ppo_sat_chw as base


# ============================================================
# Export full-year weather data for:
#   multizone_office_simple_hydronic
#
# Outputs:
#   1) 15-min full-year weather CSV
#   2) daily summary CSV
#   3) monthly summary CSV
#   4) rolling 14-day window summary CSV
#
# No warmup. Weather only.
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

API_URL = "http://127.0.0.1:8000"
TESTCASE_NAME = "multizone_office_simple_hydronic"

START_TIME_S = 0
WARMUP_PERIOD_S = 0

STEP = 900
N_DAYS = 365
N_STEPS = N_DAYS * 24 * 4

OUT_15MIN = SCRIPT_DIR / "simple_hydronic_weather_full_year_15min.csv"
OUT_DAILY = SCRIPT_DIR / "simple_hydronic_weather_full_year_daily_summary.csv"
OUT_MONTHLY = SCRIPT_DIR / "simple_hydronic_weather_full_year_monthly_summary.csv"
OUT_ANNUAL = SCRIPT_DIR / "simple_hydronic_weather_full_year_annual_summary.csv"
OUT_ROLL14 = SCRIPT_DIR / "simple_hydronic_weather_full_year_rolling_14day_windows.csv"


# ============================================================
# Weather output keys
# ============================================================
WEATHER_KEYS = {
    "outdoor_temp_C": "weaSta_reaWeaTDryBul_y",
    "wetbulb_temp_C": "weaSta_reaWeaTWetBul_y",
    "dewpoint_temp_C": "weaSta_reaWeaTDewPoi_y",
    "black_sky_temp_C": "weaSta_reaWeaTBlaSky_y",

    "solar_global_W_m2": "weaSta_reaWeaHGloHor_y",
    "solar_diffuse_W_m2": "weaSta_reaWeaHDifHor_y",
    "solar_direct_normal_W_m2": "weaSta_reaWeaHDirNor_y",
    "solar_infrared_W_m2": "weaSta_reaWeaHHorIR_y",

    "relative_humidity": "weaSta_reaWeaRelHum_y",
    "wind_speed_m_s": "weaSta_reaWeaWinSpe_y",
    "wind_direction_rad": "weaSta_reaWeaWinDir_y",
    "pressure_Pa": "weaSta_reaWeaPAtm_y",

    "sky_cover_total": "weaSta_reaWeaNTot_y",
    "sky_cover_opaque": "weaSta_reaWeaNOpa_y",
    "solar_altitude_rad": "weaSta_reaWeaSolAlt_y",
    "solar_zenith_rad": "weaSta_reaWeaSolZen_y",
}


MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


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


def advance_case(testid, control_payload=None):
    if control_payload is None:
        control_payload = {}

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


# ============================================================
# Conversion helpers
# ============================================================
def k_to_c(k):
    if k is None or pd.isna(k):
        return np.nan
    return float(k) - 273.15


def rad_to_deg(x):
    if x is None or pd.isna(x):
        return np.nan
    return float(x) * 180.0 / np.pi


def safe_get(payload, key, default=np.nan):
    try:
        return payload.get(key, default)
    except Exception:
        return default


def get_month_day_from_doy(day_of_year_1based):
    """
    Non-leap year calendar.
    day_of_year_1based: 1..365
    """
    doy = int(day_of_year_1based)
    cum = 0

    for month, days in enumerate(MONTH_DAYS, start=1):
        if doy <= cum + days:
            return month, doy - cum
        cum += days

    return 12, 31


def extract_weather_row(payload, step_i):
    time_s = float(payload["time"])

    day_of_year_0based = time_s / 86400.0
    day_of_year_1based_float = day_of_year_0based + 1.0
    day_of_year = int(np.floor(day_of_year_0based)) + 1

    hour_of_day = (time_s % 86400.0) / 3600.0
    elapsed_hour = step_i * STEP / 3600.0

    month, day_of_month = get_month_day_from_doy(day_of_year)

    row = {
        "step": step_i,
        "time_s": time_s,
        "elapsed_hour": elapsed_hour,
        "elapsed_day": elapsed_hour / 24.0,

        "day_of_year": day_of_year,
        "day_of_year_float": day_of_year_1based_float,
        "month": month,
        "day_of_month": day_of_month,
        "hour_of_day": hour_of_day,
    }

    for out_col, key in WEATHER_KEYS.items():
        val = safe_get(payload, key)

        if out_col.endswith("_C"):
            row[out_col] = k_to_c(val)
        elif out_col.endswith("_rad"):
            row[out_col] = val
            row[out_col.replace("_rad", "_deg")] = rad_to_deg(val)
        else:
            row[out_col] = val

    # Derived variables
    tout = row["outdoor_temp_C"]
    hglo = row["solar_global_W_m2"]

    row["cooling_degree_24C_this_step"] = max(0.0, tout - 24.0) * STEP / 3600.0 if not pd.isna(tout) else np.nan
    row["cooling_degree_26C_this_step"] = max(0.0, tout - 26.0) * STEP / 3600.0 if not pd.isna(tout) else np.nan
    row["cooling_degree_28C_this_step"] = max(0.0, tout - 28.0) * STEP / 3600.0 if not pd.isna(tout) else np.nan
    row["heating_degree_18C_this_step"] = max(0.0, 18.0 - tout) * STEP / 3600.0 if not pd.isna(tout) else np.nan

    row["solar_global_kWh_m2_this_step"] = hglo * STEP / 3600.0 / 1000.0 if not pd.isna(hglo) else np.nan
    row["solar_diffuse_kWh_m2_this_step"] = row["solar_diffuse_W_m2"] * STEP / 3600.0 / 1000.0 if not pd.isna(row["solar_diffuse_W_m2"]) else np.nan
    row["solar_direct_normal_kWh_m2_this_step"] = row["solar_direct_normal_W_m2"] * STEP / 3600.0 / 1000.0 if not pd.isna(row["solar_direct_normal_W_m2"]) else np.nan

    row["outdoor_above_24C_flag"] = int(tout > 24.0) if not pd.isna(tout) else 0
    row["outdoor_above_26C_flag"] = int(tout > 26.0) if not pd.isna(tout) else 0
    row["outdoor_above_28C_flag"] = int(tout > 28.0) if not pd.isna(tout) else 0
    row["outdoor_below_18C_flag"] = int(tout < 18.0) if not pd.isna(tout) else 0

    return row


# ============================================================
# Summary functions
# ============================================================
def summarize_group(g, name_dict):
    dt_h = STEP / 3600.0

    out = dict(name_dict)

    out.update({
        "n_steps": len(g),
        "duration_hours": len(g) * dt_h,

        "avg_outdoor_temp_C": g["outdoor_temp_C"].mean(),
        "max_outdoor_temp_C": g["outdoor_temp_C"].max(),
        "min_outdoor_temp_C": g["outdoor_temp_C"].min(),

        "avg_wetbulb_temp_C": g["wetbulb_temp_C"].mean(),
        "max_wetbulb_temp_C": g["wetbulb_temp_C"].max(),
        "min_wetbulb_temp_C": g["wetbulb_temp_C"].min(),

        "avg_dewpoint_temp_C": g["dewpoint_temp_C"].mean(),
        "avg_relative_humidity": g["relative_humidity"].mean(),
        "avg_wind_speed_m_s": g["wind_speed_m_s"].mean(),
        "max_wind_speed_m_s": g["wind_speed_m_s"].max(),

        "avg_solar_global_W_m2": g["solar_global_W_m2"].mean(),
        "max_solar_global_W_m2": g["solar_global_W_m2"].max(),
        "solar_global_kWh_m2": g["solar_global_kWh_m2_this_step"].sum(),
        "solar_diffuse_kWh_m2": g["solar_diffuse_kWh_m2_this_step"].sum(),
        "solar_direct_normal_kWh_m2": g["solar_direct_normal_kWh_m2_this_step"].sum(),

        "hours_outdoor_above_24C": g["outdoor_above_24C_flag"].sum() * dt_h,
        "hours_outdoor_above_26C": g["outdoor_above_26C_flag"].sum() * dt_h,
        "hours_outdoor_above_28C": g["outdoor_above_28C_flag"].sum() * dt_h,
        "hours_outdoor_below_18C": g["outdoor_below_18C_flag"].sum() * dt_h,

        "cooling_degree_hours_above_24C": g["cooling_degree_24C_this_step"].sum(),
        "cooling_degree_hours_above_26C": g["cooling_degree_26C_this_step"].sum(),
        "cooling_degree_hours_above_28C": g["cooling_degree_28C_this_step"].sum(),
        "heating_degree_hours_below_18C": g["heating_degree_18C_this_step"].sum(),
    })

    # A simple heat-window score for ranking possible cooling-period windows.
    out["hot_score"] = (
        out["cooling_degree_hours_above_26C"]
        + 0.10 * out["hours_outdoor_above_28C"]
        + 0.02 * out["solar_global_kWh_m2"]
    )

    return out


def make_daily_summary(df):
    rows = []
    for day, g in df.groupby("day_of_year"):
        month = int(g["month"].iloc[0])
        day_of_month = int(g["day_of_month"].iloc[0])
        rows.append(
            summarize_group(
                g,
                {
                    "day_of_year": int(day),
                    "month": month,
                    "day_of_month": day_of_month,
                },
            )
        )

    return pd.DataFrame(rows)


def make_monthly_summary(df):
    rows = []
    for month, g in df.groupby("month"):
        rows.append(
            summarize_group(
                g,
                {
                    "month": int(month),
                },
            )
        )

    return pd.DataFrame(rows)


def make_annual_summary(df):
    return pd.DataFrame([
        summarize_group(
            df,
            {
                "period": "full_year",
            },
        )
    ])


def make_rolling_14day_summary(df, window_days=14, stride_hours=6):
    """
    Rolling windows for picking RL evaluation periods.
    Starts every 6 hours by default.
    """
    window_steps = window_days * 24 * 4
    stride_steps = int(stride_hours * 3600 / STEP)

    rows = []

    for start_idx in range(0, len(df) - window_steps + 1, stride_steps):
        g = df.iloc[start_idx:start_idx + window_steps]

        start_time_s = float(g["time_s"].iloc[0])
        end_time_s = float(g["time_s"].iloc[-1] + STEP)

        row = summarize_group(
            g,
            {
                "window_days": window_days,
                "start_step": int(g["step"].iloc[0]),
                "end_step": int(g["step"].iloc[-1]),
                "start_time_s": start_time_s,
                "end_time_s": end_time_s,
                "start_day_of_year": float(g["day_of_year_float"].iloc[0]),
                "end_day_of_year": float(g["day_of_year_float"].iloc[-1]),
                "start_hour_of_day": float(g["hour_of_day"].iloc[0]),
            },
        )

        rows.append(row)

    out = pd.DataFrame(rows)
    out = out.sort_values("hot_score", ascending=False).reset_index(drop=True)
    return out


# ============================================================
# Main
# ============================================================
def main():
    print("\n====================================================")
    print("Export full-year weather data")
    print("Testcase:", TESTCASE_NAME)
    print("Start time:", START_TIME_S)
    print("Warmup:", WARMUP_PERIOD_S)
    print("Days:", N_DAYS)
    print("Steps:", N_STEPS)
    print("Output:", OUT_15MIN)
    print("====================================================")

    if base.RESET_BOPTEST_BEFORE_SELECT:
        base.reset_boptest_services()

    if not base.wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready.")

    testid = select_testcase(max_retries=1)
    print("testid =", testid)

    set_step(testid)

    payload = initialize_case(testid)

    rows = []

    for i in range(N_STEPS):
        if i == 0:
            current_payload = payload
        else:
            current_payload = advance_case(testid, {})

        row = extract_weather_row(current_payload, i)
        rows.append(row)

        if i % 96 == 0:
            print(
                f"day={row['day_of_year']:03d}, "
                f"hour={row['hour_of_day']:.1f}, "
                f"Tout={row['outdoor_temp_C']:.2f}C, "
                f"Twb={row['wetbulb_temp_C']:.2f}C, "
                f"HGlo={row['solar_global_W_m2']:.1f} W/m2, "
                f"RH={row['relative_humidity']:.2f}, "
                f"wind={row['wind_speed_m_s']:.2f} m/s"
            )

        if i > 0 and i % (96 * 10) == 0:
            pd.DataFrame(rows).to_csv(OUT_15MIN, index=False, encoding="utf-8-sig")

    df = pd.DataFrame(rows)

    daily = make_daily_summary(df)
    monthly = make_monthly_summary(df)
    annual = make_annual_summary(df)
    roll14 = make_rolling_14day_summary(df, window_days=14, stride_hours=6)

    df.to_csv(OUT_15MIN, index=False, encoding="utf-8-sig")
    daily.to_csv(OUT_DAILY, index=False, encoding="utf-8-sig")
    monthly.to_csv(OUT_MONTHLY, index=False, encoding="utf-8-sig")
    annual.to_csv(OUT_ANNUAL, index=False, encoding="utf-8-sig")
    roll14.to_csv(OUT_ROLL14, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("Full-year weather export finished.")
    print("Saved files:")
    print(OUT_15MIN)
    print(OUT_DAILY)
    print(OUT_MONTHLY)
    print(OUT_ANNUAL)
    print(OUT_ROLL14)
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 360)

    print("\nAnnual summary:")
    print(annual.T)

    print("\nTop 20 hottest 14-day windows:")
    show_cols = [
        "start_time_s",
        "end_time_s",
        "start_day_of_year",
        "start_hour_of_day",
        "avg_outdoor_temp_C",
        "max_outdoor_temp_C",
        "min_outdoor_temp_C",
        "avg_wetbulb_temp_C",
        "max_wetbulb_temp_C",
        "solar_global_kWh_m2",
        "max_solar_global_W_m2",
        "cooling_degree_hours_above_24C",
        "cooling_degree_hours_above_26C",
        "cooling_degree_hours_above_28C",
        "hours_outdoor_above_28C",
        "hot_score",
    ]
    print(roll14[show_cols].head(20).to_string(index=False))

    print("\nMonthly summary:")
    print(monthly[
        [
            "month",
            "avg_outdoor_temp_C",
            "max_outdoor_temp_C",
            "min_outdoor_temp_C",
            "solar_global_kWh_m2",
            "cooling_degree_hours_above_24C",
            "cooling_degree_hours_above_26C",
            "heating_degree_hours_below_18C",
            "hot_score",
        ]
    ].to_string(index=False))


if __name__ == "__main__":
    main()