import time
import subprocess
from pathlib import Path

import requests
import pandas as pd


BASE_URL = "http://127.0.0.1:8000"
TESTCASE = "multizone_office_simple_hydronic"
COMPOSE_DIR = "/mnt/c/boptest/project1-boptest-master"

# Do not use system proxy for localhost
SESSION = requests.Session()
SESSION.trust_env = False

# Scan settings
STEP = 3600  # 1 hour, faster than 15 min
WARMUP = 0

# Scan roughly May to October.
# Day 0 = Jan 1.
SCAN_START_DAY = 120
SCAN_END_DAY = 300

SCAN_START_TIME = SCAN_START_DAY * 24 * 3600
SCAN_END_TIME = SCAN_END_DAY * 24 * 3600

# Candidate window length
WINDOW_DAYS_LIST = [2, 3, 5]

OUT_HOURLY = "weather_scan_hourly.csv"
OUT_CANDIDATES = "hot_period_candidates.csv"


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


def wait_api_ready(timeout_s=90):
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
    print("\n==============================")
    print("Resetting BOPTEST services")
    print("==============================")

    # Only clear queue and restart core services.
    # Avoid docker compose up here to reduce hanging risk.
    run_cmd("docker compose exec -T redis redis-cli FLUSHALL", timeout=60)
    run_cmd("docker compose restart web worker redis", timeout=180)

    print("Waiting after restart...")
    time.sleep(20)

    if not wait_api_ready(timeout_s=120):
        raise RuntimeError("BOPTEST API is not ready after reset.")

    print("BOPTEST reset completed.")


def select_testcase(max_retries=2):
    for attempt in range(1, max_retries + 1):
        try:
            print(f"\nSelecting testcase, attempt {attempt}/{max_retries}...")
            r = SESSION.post(
                f"{BASE_URL}/testcases/{TESTCASE}/select",
                timeout=240,
            )
            print("Select response:", r.text[:300])
            r.raise_for_status()

            testid = r.json()["testid"]
            print("Selected testid:", testid)
            return testid

        except Exception as e:
            print(f"Select testcase failed: {e}")

            if attempt < max_retries:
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


def scan_weather():
    if not wait_api_ready(timeout_s=20):
        raise RuntimeError(
            "BOPTEST API is not ready. Please start Docker services first."
        )

    reset_boptest()

    testid = select_testcase(max_retries=2)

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
        timeout=180,
    )

    n_steps = int((SCAN_END_TIME - SCAN_START_TIME) / STEP)
    rows = []

    print("\n==============================")
    print("Scanning weather...")
    print("==============================")
    print(f"From day {SCAN_START_DAY} to day {SCAN_END_DAY}")
    print(f"Total steps: {n_steps}")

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
        day_of_year = time_s / 86400

        row = {
            "step": i,
            "time_s": time_s,
            "day_of_year": day_of_year,
            "hour_of_day": (time_s % 86400) / 3600,
            "outdoor_temp_C": k_to_c(p["weaSta_reaWeaTDryBul_y"]),
            "outdoor_wetbulb_C": k_to_c(p["weaSta_reaWeaTWetBul_y"]),
            "relative_humidity": p["weaSta_reaWeaRelHum_y"],
            "solar_global_W_m2": p["weaSta_reaWeaHGloHor_y"],
            "solar_direct_W_m2": p["weaSta_reaWeaHDirNor_y"],
            "solar_diffuse_W_m2": p["weaSta_reaWeaHDifHor_y"],
        }

        rows.append(row)

        if i % 240 == 0:
            print(
                f"step {i:04d}, "
                f"day={day_of_year:.1f}, "
                f"Tout={row['outdoor_temp_C']:.2f}°C, "
                f"solar={row['solar_global_W_m2']:.1f} W/m2"
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_HOURLY, index=False, encoding="utf-8-sig")

    print(f"\nHourly weather saved to {OUT_HOURLY}")

    return df


def find_hot_windows(df):
    candidates = []

    df = df.sort_values("time_s").reset_index(drop=True)

    for window_days in WINDOW_DAYS_LIST:
        window_steps = window_days * 24

        for start_idx in range(0, len(df) - window_steps + 1):
            sub = df.iloc[start_idx:start_idx + window_steps]

            start_time = sub["time_s"].iloc[0]
            end_time = sub["time_s"].iloc[-1]

            outdoor = sub["outdoor_temp_C"]
            solar = sub["solar_global_W_m2"]

            # Cooling degree hours, useful for identifying cooling stress.
            cdh_24 = ((outdoor - 24).clip(lower=0)).sum()
            cdh_26 = ((outdoor - 26).clip(lower=0)).sum()

            candidates.append({
                "window_days": window_days,
                "start_time_s": start_time,
                "end_time_s": end_time,
                "start_day_of_year": start_time / 86400,
                "start_hour_of_day": (start_time % 86400) / 3600,
                "avg_outdoor_temp_C": outdoor.mean(),
                "max_outdoor_temp_C": outdoor.max(),
                "min_outdoor_temp_C": outdoor.min(),
                "avg_wetbulb_C": sub["outdoor_wetbulb_C"].mean(),
                "max_wetbulb_C": sub["outdoor_wetbulb_C"].max(),
                "avg_solar_global_W_m2": solar.mean(),
                "max_solar_global_W_m2": solar.max(),
                "cooling_degree_hours_above_24C": cdh_24,
                "cooling_degree_hours_above_26C": cdh_26,
            })

    cand = pd.DataFrame(candidates)

    # Ranking score:
    # prioritize high average temperature, high max temperature,
    # high cooling degree hours and solar radiation.
    cand["hot_score"] = (
        2.0 * cand["avg_outdoor_temp_C"]
        + 0.8 * cand["max_outdoor_temp_C"]
        + 0.05 * cand["cooling_degree_hours_above_24C"]
        + 0.003 * cand["avg_solar_global_W_m2"]
    )

    cand = cand.sort_values("hot_score", ascending=False).reset_index(drop=True)
    cand.to_csv(OUT_CANDIDATES, index=False, encoding="utf-8-sig")

    print(f"\nCandidate hot windows saved to {OUT_CANDIDATES}")

    print("\nTop 20 hottest candidate windows:")
    cols = [
        "window_days",
        "start_time_s",
        "start_day_of_year",
        "start_hour_of_day",
        "avg_outdoor_temp_C",
        "max_outdoor_temp_C",
        "avg_wetbulb_C",
        "max_wetbulb_C",
        "avg_solar_global_W_m2",
        "cooling_degree_hours_above_24C",
        "cooling_degree_hours_above_26C",
        "hot_score",
    ]

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print(cand[cols].head(20))

    return cand


def main():
    df = scan_weather()
    cand = find_hot_windows(df)

    best = cand.iloc[0]

    print("\n====================================================")
    print("Recommended START_TIME for next CHW tests")
    print("====================================================")
    print(f"START_TIME = {int(best['start_time_s'])}")
    print(f"Window length = {int(best['window_days'])} days")
    print(f"Start day of year = {best['start_day_of_year']:.2f}")
    print(f"Average outdoor temperature = {best['avg_outdoor_temp_C']:.2f} °C")
    print(f"Maximum outdoor temperature = {best['max_outdoor_temp_C']:.2f} °C")
    print("====================================================")


if __name__ == "__main__":
    main()