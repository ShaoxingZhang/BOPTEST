import time
import subprocess
from pathlib import Path

import requests
import pandas as pd


# ============================================================
# Settings
# ============================================================
BASE_URL = "http://127.0.0.1:8000"
COMPOSE_DIR = "/mnt/c/boptest/project1-boptest-master"

# Two candidate cases
TESTCASES = [
    "multizone_office_simple_air",
    "multizone_office_complex_air",
]

# Do not use system proxy for localhost
SESSION = requests.Session()
SESSION.trust_env = False

# Scan roughly May to October
SCAN_START_DAY = 120
SCAN_END_DAY = 300

SCAN_START_TIME = SCAN_START_DAY * 24 * 3600
SCAN_END_TIME = SCAN_END_DAY * 24 * 3600

# Hourly scan is enough for weather screening
STEP = 3600
WARMUP = 0

# Find 2-day, 3-day, and 5-day hot windows
WINDOW_DAYS_LIST = [2, 3, 5]

# Reset BOPTEST before each testcase
RESET_EACH_CASE = True


# ============================================================
# Docker / BOPTEST helper functions
# ============================================================
def run_cmd(cmd, cwd=COMPOSE_DIR, timeout=180, check=True):
    print(f"\n>>> {cmd}")

    result = subprocess.run(
        cmd,
        shell=True,
        cwd=cwd,
        text=True,
        capture_output=True,
        timeout=timeout,
    )

    if result.stdout:
        print(result.stdout)

    if result.stderr:
        print(result.stderr)

    if check and result.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}")

    return result


def wait_api_ready(timeout_s=120):
    print("Waiting for BOPTEST API...")

    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            r = SESSION.get(f"{BASE_URL}/testcases", timeout=5)
            if r.status_code == 200:
                print("BOPTEST API is ready.")
                return True
        except Exception:
            pass

        time.sleep(3)

    return False


def reset_boptest():
    """
    Clear old testids / queued jobs and restart core services.
    This avoids repeatedly stuck select requests.
    """
    print("\n==============================")
    print("Resetting BOPTEST services")
    print("==============================")

    if not wait_api_ready(timeout_s=15):
        print("API not ready. Trying to start services...")
        run_cmd("docker compose up -d --no-build redis minio web worker", timeout=240)

    run_cmd("docker compose exec -T redis redis-cli FLUSHALL", timeout=60)
    run_cmd("docker compose restart web worker redis", timeout=180)

    print("Waiting after restart...")
    time.sleep(20)

    if not wait_api_ready(timeout_s=120):
        raise RuntimeError("BOPTEST API is not ready after reset.")

    print("BOPTEST reset completed.")


def select_testcase(testcase, max_retries=2):
    for attempt in range(1, max_retries + 1):
        try:
            print("\n====================================================")
            print(f"Selecting testcase: {testcase}")
            print(f"Attempt {attempt}/{max_retries}")
            print("====================================================")

            r = SESSION.post(
                f"{BASE_URL}/testcases/{testcase}/select",
                timeout=300,
            )

            print("Select response:", r.text[:300])
            r.raise_for_status()

            testid = r.json()["testid"]
            print("Selected testid:", testid)
            return testid

        except Exception as e:
            print(f"Select testcase failed: {e}")

            if attempt < max_retries:
                print("Reset BOPTEST and retry...")
                reset_boptest()
            else:
                raise


def put_json(url, data, timeout=180):
    r = SESSION.put(url, json=data, timeout=timeout)
    print("PUT response:", r.text[:250])
    r.raise_for_status()
    return r.json()


def post_json(url, data, timeout=180):
    r = SESSION.post(url, json=data, timeout=timeout)
    r.raise_for_status()
    return r.json()


def k_to_c(x):
    return x - 273.15


# ============================================================
# Weather scan
# ============================================================
def scan_weather_for_case(testcase):
    if RESET_EACH_CASE:
        reset_boptest()
    else:
        if not wait_api_ready(timeout_s=30):
            raise RuntimeError("BOPTEST API is not ready.")

    testid = select_testcase(testcase)

    put_json(
        f"{BASE_URL}/step/{testid}",
        {"step": STEP},
        timeout=60,
    )

    put_json(
        f"{BASE_URL}/initialize/{testid}",
        {
            "start_time": SCAN_START_TIME,
            "warmup_period": WARMUP,
        },
        timeout=240,
    )

    n_steps = int((SCAN_END_TIME - SCAN_START_TIME) / STEP)
    rows = []

    print("\n==============================")
    print(f"Scanning weather for {testcase}")
    print("==============================")
    print(f"From day {SCAN_START_DAY} to day {SCAN_END_DAY}")
    print(f"Total hourly steps: {n_steps}")

    for i in range(n_steps):
        res = post_json(
            f"{BASE_URL}/advance/{testid}",
            {},
            timeout=180,
        )

        if res.get("status") != 200:
            raise RuntimeError(f"Advance failed: {res}")

        p = res["payload"]
        time_s = p["time"]

        # These weather variable names are commonly used in BOPTEST cases.
        # If one case does not expose a field, get() avoids immediate crash.
        t_dry_k = p.get("weaSta_reaWeaTDryBul_y")
        t_wet_k = p.get("weaSta_reaWeaTWetBul_y")
        rh = p.get("weaSta_reaWeaRelHum_y")
        glo = p.get("weaSta_reaWeaHGloHor_y")
        direct = p.get("weaSta_reaWeaHDirNor_y")
        diffuse = p.get("weaSta_reaWeaHDifHor_y")

        row = {
            "testcase": testcase,
            "step": i,
            "time_s": time_s,
            "day_of_year": time_s / 86400,
            "hour_of_day": (time_s % 86400) / 3600,

            "outdoor_temp_C": k_to_c(t_dry_k) if t_dry_k is not None else None,
            "outdoor_wetbulb_C": k_to_c(t_wet_k) if t_wet_k is not None else None,
            "relative_humidity": rh,
            "solar_global_W_m2": glo,
            "solar_direct_W_m2": direct,
            "solar_diffuse_W_m2": diffuse,
        }

        rows.append(row)

        if i % 240 == 0:
            print(
                f"step {i:04d}, "
                f"day={row['day_of_year']:.1f}, "
                f"Tout={row['outdoor_temp_C']:.2f}°C, "
                f"solar={row['solar_global_W_m2']}"
            )

    df = pd.DataFrame(rows)

    hourly_file = f"weather_scan_{testcase}_hourly.csv"
    df.to_csv(hourly_file, index=False, encoding="utf-8-sig")

    print(f"\nHourly weather saved to {hourly_file}")

    return df


def find_hot_windows(df, testcase):
    candidates = []

    df = df.sort_values("time_s").reset_index(drop=True)

    for window_days in WINDOW_DAYS_LIST:
        window_steps = window_days * 24

        for start_idx in range(0, len(df) - window_steps + 1):
            sub = df.iloc[start_idx:start_idx + window_steps]

            start_time = sub["time_s"].iloc[0]
            end_time = sub["time_s"].iloc[-1]

            outdoor = sub["outdoor_temp_C"]
            wetbulb = sub["outdoor_wetbulb_C"]
            solar = sub["solar_global_W_m2"]

            cdh_24 = ((outdoor - 24).clip(lower=0)).sum()
            cdh_26 = ((outdoor - 26).clip(lower=0)).sum()
            cdh_28 = ((outdoor - 28).clip(lower=0)).sum()

            candidates.append({
                "testcase": testcase,
                "window_days": window_days,

                "start_time_s": start_time,
                "end_time_s": end_time,
                "start_day_of_year": start_time / 86400,
                "start_hour_of_day": (start_time % 86400) / 3600,

                "avg_outdoor_temp_C": outdoor.mean(),
                "max_outdoor_temp_C": outdoor.max(),
                "min_outdoor_temp_C": outdoor.min(),

                "avg_wetbulb_C": wetbulb.mean(),
                "max_wetbulb_C": wetbulb.max(),

                "avg_solar_global_W_m2": solar.mean(),
                "max_solar_global_W_m2": solar.max(),

                "cooling_degree_hours_above_24C": cdh_24,
                "cooling_degree_hours_above_26C": cdh_26,
                "cooling_degree_hours_above_28C": cdh_28,
            })

    cand = pd.DataFrame(candidates)

    # Higher score = more suitable for cooling-stress / chiller-load testing
    cand["hot_score"] = (
        2.0 * cand["avg_outdoor_temp_C"]
        + 0.8 * cand["max_outdoor_temp_C"]
        + 0.06 * cand["cooling_degree_hours_above_24C"]
        + 0.08 * cand["cooling_degree_hours_above_26C"]
        + 0.10 * cand["cooling_degree_hours_above_28C"]
        + 0.003 * cand["avg_solar_global_W_m2"]
        + 0.4 * cand["max_wetbulb_C"]
    )

    cand = cand.sort_values("hot_score", ascending=False).reset_index(drop=True)

    cand_file = f"hot_candidates_{testcase}.csv"
    cand.to_csv(cand_file, index=False, encoding="utf-8-sig")

    print(f"\nHot candidate windows saved to {cand_file}")

    print("\nTop 15 hottest candidate windows:")
    cols = [
        "testcase",
        "window_days",
        "start_time_s",
        "start_day_of_year",
        "start_hour_of_day",
        "avg_outdoor_temp_C",
        "max_outdoor_temp_C",
        "min_outdoor_temp_C",
        "avg_wetbulb_C",
        "max_wetbulb_C",
        "avg_solar_global_W_m2",
        "max_solar_global_W_m2",
        "cooling_degree_hours_above_24C",
        "cooling_degree_hours_above_26C",
        "cooling_degree_hours_above_28C",
        "hot_score",
    ]

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    print(cand[cols].head(15))

    return cand


def main():
    all_hourly = []
    all_candidates = []

    for testcase in TESTCASES:
        print("\n####################################################")
        print(f"Processing testcase: {testcase}")
        print("####################################################")

        hourly = scan_weather_for_case(testcase)
        candidates = find_hot_windows(hourly, testcase)

        all_hourly.append(hourly)
        all_candidates.append(candidates)

    combined_hourly = pd.concat(all_hourly, ignore_index=True)
    combined_candidates = pd.concat(all_candidates, ignore_index=True)

    combined_candidates = combined_candidates.sort_values(
        "hot_score",
        ascending=False
    ).reset_index(drop=True)

    combined_hourly.to_csv(
        "weather_scan_air_cases_hourly_combined.csv",
        index=False,
        encoding="utf-8-sig"
    )

    combined_candidates.to_csv(
        "hot_candidates_air_cases_combined.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n====================================================")
    print("All scans finished.")
    print("Saved files:")
    print("weather_scan_air_cases_hourly_combined.csv")
    print("hot_candidates_air_cases_combined.csv")
    print("====================================================")

    cols = [
        "testcase",
        "window_days",
        "start_time_s",
        "start_day_of_year",
        "start_hour_of_day",
        "avg_outdoor_temp_C",
        "max_outdoor_temp_C",
        "min_outdoor_temp_C",
        "avg_wetbulb_C",
        "max_wetbulb_C",
        "avg_solar_global_W_m2",
        "cooling_degree_hours_above_24C",
        "cooling_degree_hours_above_26C",
        "cooling_degree_hours_above_28C",
        "hot_score",
    ]

    print("\nTop 30 combined hottest windows:")
    print(combined_candidates[cols].head(30))


if __name__ == "__main__":
    main()