from pathlib import Path
import time
import requests
import pandas as pd


# ============================================================
# Export raw outdoor air temperature from BOPTEST
# Testcase:
#   multizone_office_complex_air
#
# Only export real-time simulation output:
#   weaSta_reaWeaTDryBul_y
#
# No smoothing.
# No summary.
# No rolling statistics.
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

API_URL = "http://127.0.0.1:8000"
TESTCASE_NAME = "multizone_office_complex_air"

# 默认：6月1日 00:00 到 8月31日 24:00
# Jan 1 00:00 = 0
# Jun 1 00:00 = 151 * 86400
START_TIME_S = 151 * 86400
N_DAYS = 92

# 如果要全年，改成：
# START_TIME_S = 0
# N_DAYS = 365

WARMUP_PERIOD_S = 0

STEP = 900
N_STEPS = N_DAYS * 24 * 4

OUT_CSV = SCRIPT_DIR / "complex_air_outdoor_temp_raw_15min.csv"

OUTDOOR_TEMP_KEY = "weaSta_reaWeaTDryBul_y"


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

            raise RuntimeError(f"Cannot parse testid from response: {data}")

        except Exception as e:
            print("[WARN] select failed:", e)
            time.sleep(5)

    raise RuntimeError("Failed to select testcase.")


def set_step(testid):
    for method in ["put", "post"]:
        try:
            request_json(
                method,
                f"/step/{testid}",
                {"step": STEP},
                timeout=120,
            )
            print("Step set to", STEP, "s")
            return
        except Exception as e:
            print(f"[WARN] {method.upper()} /step failed:", e)

    raise RuntimeError("Failed to set step.")


def initialize_case(testid):
    body = {
        "start_time": START_TIME_S,
        "warmup_period": WARMUP_PERIOD_S,
    }

    for method in ["put", "post"]:
        try:
            data = request_json(
                method,
                f"/initialize/{testid}",
                body,
                timeout=300,
            )
            payload = unwrap_payload(data)

            if isinstance(payload, dict) and "time" in payload:
                return payload
            if isinstance(data, dict) and "time" in data:
                return data

        except Exception as e:
            last_error = e
            print(f"[WARN] initialize {method} failed:", e)

    raise RuntimeError(f"Failed to initialize: {last_error}")


def advance_case(testid):
    data = request_json(
        "post",
        f"/advance/{testid}",
        {},
        timeout=300,
    )

    payload = unwrap_payload(data)

    if not isinstance(payload, dict):
        raise RuntimeError(f"Cannot parse advance payload: {data}")

    return payload


def k_to_c(k):
    if k is None:
        return None
    return float(k) - 273.15


def extract_row(payload, step_i):
    time_s = float(payload["time"])
    outdoor_temp_k = payload.get(OUTDOOR_TEMP_KEY, None)

    return {
        "step": step_i,
        "time_s": time_s,
        "elapsed_hour": step_i * STEP / 3600.0,
        "elapsed_day": step_i * STEP / 86400.0,
        "outdoor_temp_K": outdoor_temp_k,
        "outdoor_temp_C": k_to_c(outdoor_temp_k),
    }


def main():
    print("\n====================================================")
    print("Export raw outdoor temperature")
    print("Testcase:", TESTCASE_NAME)
    print("Start time:", START_TIME_S)
    print("Days:", N_DAYS)
    print("Steps:", N_STEPS)
    print("Output:", OUT_CSV)
    print("====================================================")

    testid = select_testcase(max_retries=1)
    print("testid =", testid)

    set_step(testid)

    payload = initialize_case(testid)

    rows = []

    # 保存初始化时刻
    rows.append(extract_row(payload, 0))

    for i in range(1, N_STEPS + 1):
        payload = advance_case(testid)
        row = extract_row(payload, i)
        rows.append(row)

        if i % 96 == 0:
            print(
                f"day={i // 96:03d}, "
                f"time={row['time_s']:.0f}, "
                f"Tout={row['outdoor_temp_C']:.2f} C"
            )

        if i > 0 and i % (96 * 10) == 0:
            pd.DataFrame(rows).to_csv(
                OUT_CSV,
                index=False,
                encoding="utf-8-sig",
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print("\nFinished.")
    print("Saved:", OUT_CSV)
    print("Rows:", len(df))


if __name__ == "__main__":
    main()