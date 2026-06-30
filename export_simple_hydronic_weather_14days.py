from pathlib import Path
import time
import requests
import numpy as np
import pandas as pd

# ============================================================
# Export 14-day weather data from BOPTEST
# Testcase: multizone_office_simple_hydronic
# Start time: 18338400 s
# Duration: 14 days
# Step: 15 min
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

API_URL = "http://127.0.0.1:8000"
TESTCASE_NAME = "multizone_office_simple_hydronic"

START_TIME_S = 18338400
WARMUP_PERIOD_S = 0

STEP = 900
N_DAYS = 14
N_STEPS = N_DAYS * 24 * 4

OUT_CSV = SCRIPT_DIR / "simple_hydronic_weather_14days_from_18338400.csv"


# ============================================================
# Basic API helpers
# ============================================================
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
        raise ValueError(f"Unsupported method: {method}")

    r.raise_for_status()

    try:
        return r.json()
    except Exception:
        return {}


def select_testcase(testcase_name=TESTCASE_NAME, max_retries=3):
    for i in range(1, max_retries + 1):
        try:
            print(f"Selecting testcase {testcase_name}, attempt {i}/{max_retries}")
            data = request_json("post", f"/testcases/{testcase_name}/select", timeout=300)
            payload = unwrap_payload(data)

            if isinstance(payload, dict) and "testid" in payload:
                testid = payload["testid"]
            elif isinstance(data, dict) and "testid" in data:
                testid = data["testid"]
            elif isinstance(payload, str):
                testid = payload
            else:
                raise RuntimeError(f"Cannot parse testid from response: {data}")

            print("Selected testid:", testid)
            return testid

        except Exception as e:
            print("[WARN] select failed:", e)
            time.sleep(5)

    raise RuntimeError("Failed to select testcase.")


def set_step(testid, step=STEP):
    for method in ["put", "post"]:
        try:
            request_json(method, f"/step/{testid}", {"step": step}, timeout=60)
            print("Step set to", step, "s")
            return
        except Exception as e:
            print(f"[WARN] {method.upper()} /step failed:", e)

    raise RuntimeError("Failed to set step.")


def initialize_case(testid, start_time_s=START_TIME_S, warmup_period_s=WARMUP_PERIOD_S):
    body = {
        "start_time": start_time_s,
        "warmup_period": warmup_period_s,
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
            print(f"[WARN] {method.upper()} /initialize failed:", e)

    raise RuntimeError(f"Failed to initialize case: {last_error}")


def advance_case(testid, control_payload=None):
    if control_payload is None:
        control_payload = {}

    data = request_json("post", f"/advance/{testid}", control_payload, timeout=300)
    payload = unwrap_payload(data)

    if not isinstance(payload, dict):
        raise RuntimeError(f"Cannot parse advance payload: {data}")

    return payload


# ============================================================
# Weather key helpers
# ============================================================
def k_to_c(x):
    if x is None or pd.isna(x):
        return np.nan
    return float(x) - 273.15


def safe_get(payload, key, default=np.nan):
    try:
        return payload.get(key, default)
    except Exception:
        return default


def find_first_key(payload, candidates):
    for key in candidates:
        if key in payload:
            return key
    return None


def detect_weather_keys(payload):
    """
    Common BOPTEST weather point names usually include:
        weaSta_reaWeaTDryBul_y
        weaSta_reaWeaTWetBul_y
        weaSta_reaWeaHGloHor_y
        weaSta_reaWeaHDifHor_y
        weaSta_reaWeaHDirNor_y
        weaSta_reaWeaRelHum_y
        weaSta_reaWeaWinSpe_y
    This function also stores all keys containing 'wea' for inspection.
    """

    drybulb_key = find_first_key(payload, [
        "weaSta_reaWeaTDryBul_y",
        "weaSta_reaWeaTDryBul",
        "TDryBul",
    ])

    wetbulb_key = find_first_key(payload, [
        "weaSta_reaWeaTWetBul_y",
        "weaSta_reaWeaTWetBul",
        "TWetBul",
    ])

    global_solar_key = find_first_key(payload, [
        "weaSta_reaWeaHGloHor_y",
        "weaSta_reaWeaHGloHor",
        "HGloHor",
    ])

    diffuse_solar_key = find_first_key(payload, [
        "weaSta_reaWeaHDifHor_y",
        "weaSta_reaWeaHDifHor",
        "HDifHor",
    ])

    direct_solar_key = find_first_key(payload, [
        "weaSta_reaWeaHDirNor_y",
        "weaSta_reaWeaHDirNor",
        "HDirNor",
    ])

    relhum_key = find_first_key(payload, [
        "weaSta_reaWeaRelHum_y",
        "weaSta_reaWeaRelHum",
        "RelHum",
    ])

    windspeed_key = find_first_key(payload, [
        "weaSta_reaWeaWinSpe_y",
        "weaSta_reaWeaWinSpe",
        "WinSpe",
    ])

    weather_like_keys = [
        k for k in payload.keys()
        if "wea" in k.lower()
        or "tdry" in k.lower()
        or "twet" in k.lower()
        or "hglo" in k.lower()
        or "hdif" in k.lower()
        or "hdir" in k.lower()
        or "relhum" in k.lower()
        or "winspe" in k.lower()
        or "sol" in k.lower()
    ]

    detected = {
        "drybulb_key": drybulb_key,
        "wetbulb_key": wetbulb_key,
        "global_solar_key": global_solar_key,
        "diffuse_solar_key": diffuse_solar_key,
        "direct_solar_key": direct_solar_key,
        "relhum_key": relhum_key,
        "windspeed_key": windspeed_key,
        "weather_like_keys": weather_like_keys,
    }

    return detected


def extract_weather_row(payload, step_i, detected):
    time_s = float(payload["time"])

    # BOPTEST time usually starts from Jan 1 00:00.
    # Your table uses day_of_year = time_s / 86400.
    day_of_year_0based = time_s / 86400.0
    day_of_year_1based = day_of_year_0based + 1.0

    hour_of_day = (time_s % 86400.0) / 3600.0
    elapsed_hour = step_i * STEP / 3600.0
    elapsed_day = elapsed_hour / 24.0

    drybulb_raw = safe_get(payload, detected["drybulb_key"]) if detected["drybulb_key"] else np.nan
    wetbulb_raw = safe_get(payload, detected["wetbulb_key"]) if detected["wetbulb_key"] else np.nan

    row = {
        "step": step_i,
        "time_s": time_s,
        "elapsed_hour": elapsed_hour,
        "elapsed_day": elapsed_day,

        "day_of_year_0based": day_of_year_0based,
        "day_of_year_1based": day_of_year_1based,
        "hour_of_day": hour_of_day,

        "outdoor_temp_C": k_to_c(drybulb_raw),
        "wetbulb_temp_C": k_to_c(wetbulb_raw),

        "solar_global_W_m2": safe_get(payload, detected["global_solar_key"]) if detected["global_solar_key"] else np.nan,
        "solar_diffuse_W_m2": safe_get(payload, detected["diffuse_solar_key"]) if detected["diffuse_solar_key"] else np.nan,
        "solar_direct_normal_W_m2": safe_get(payload, detected["direct_solar_key"]) if detected["direct_solar_key"] else np.nan,

        "relative_humidity": safe_get(payload, detected["relhum_key"]) if detected["relhum_key"] else np.nan,
        "wind_speed_m_s": safe_get(payload, detected["windspeed_key"]) if detected["windspeed_key"] else np.nan,
    }

    # Also export all weather-like raw keys for later checking.
    for key in detected["weather_like_keys"]:
        val = safe_get(payload, key)
        row[f"raw__{key}"] = val

    return row


# ============================================================
# Main
# ============================================================
def main():
    print("\n====================================================")
    print("Export BOPTEST weather data")
    print("Testcase:", TESTCASE_NAME)
    print("Start time:", START_TIME_S)
    print("Duration days:", N_DAYS)
    print("Steps:", N_STEPS)
    print("Output:", OUT_CSV)
    print("====================================================")

    testid = select_testcase()
    set_step(testid, STEP)

    payload = initialize_case(
        testid,
        start_time_s=START_TIME_S,
        warmup_period_s=WARMUP_PERIOD_S,
    )

    detected = detect_weather_keys(payload)

    print("\nDetected weather keys:")
    for k, v in detected.items():
        if k != "weather_like_keys":
            print(f"  {k}: {v}")

    print("\nAll weather-like keys in payload:")
    for key in detected["weather_like_keys"]:
        print(" ", key)

    rows = []

    # Include initialized state as step 0 weather.
    rows.append(extract_weather_row(payload, step_i=0, detected=detected))

    for i in range(1, N_STEPS + 1):
        payload = advance_case(testid, control_payload={})
        rows.append(extract_weather_row(payload, step_i=i, detected=detected))

        if i % 96 == 0:
            print(
                f"Day {i // 96:02d}: "
                f"time={payload['time']:.0f}, "
                f"DOY0={payload['time'] / 86400.0:.2f}, "
                f"Tout={rows[-1]['outdoor_temp_C']:.2f} C, "
                f"Solar={rows[-1]['solar_global_W_m2']:.1f} W/m2"
            )

            pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    df = pd.DataFrame(rows)

    # Save final CSV
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("Weather export finished.")
    print("Saved:", OUT_CSV)
    print("Rows:", len(df))
    print("====================================================")

    print("\nSummary:")
    summary_cols = [
        "outdoor_temp_C",
        "wetbulb_temp_C",
        "solar_global_W_m2",
        "solar_diffuse_W_m2",
        "solar_direct_normal_W_m2",
        "relative_humidity",
        "wind_speed_m_s",
    ]
    existing_cols = [c for c in summary_cols if c in df.columns]
    print(df[existing_cols].describe().T)

    print("\nFirst rows:")
    print(df[[
        "step",
        "time_s",
        "day_of_year_0based",
        "hour_of_day",
        "outdoor_temp_C",
        "wetbulb_temp_C",
        "solar_global_W_m2",
    ]].head())

    print("\nLast rows:")
    print(df[[
        "step",
        "time_s",
        "day_of_year_0based",
        "hour_of_day",
        "outdoor_temp_C",
        "wetbulb_temp_C",
        "solar_global_W_m2",
    ]].tail())


if __name__ == "__main__":
    main()