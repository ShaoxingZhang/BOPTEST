import time
import subprocess
import requests
import pandas as pd


BASE_URL = "http://127.0.0.1:8000"
TESTCASE = "multizone_office_simple_air"
COMPOSE_DIR = "/mnt/c/boptest/project1-boptest-master"

SESSION = requests.Session()
SESSION.trust_env = False


def run_cmd(cmd, cwd=COMPOSE_DIR, timeout=180, check=True):
    print(f"\n>>> {cmd}")
    result = subprocess.run(
        cmd,
        shell=True,
        cwd=cwd,
        text=True,
        capture_output=True,
        timeout=timeout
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
    print("\n==============================")
    print("Resetting BOPTEST services")
    print("==============================")

    run_cmd("docker compose exec -T redis redis-cli FLUSHALL", timeout=60)
    run_cmd("docker compose restart web worker redis", timeout=180)

    print("Waiting after restart...")
    time.sleep(20)

    if not wait_api_ready(120):
        raise RuntimeError("BOPTEST API is not ready after reset.")


def select_testcase():
    print(f"\nSelecting testcase: {TESTCASE}")
    r = SESSION.post(
        f"{BASE_URL}/testcases/{TESTCASE}/select",
        timeout=300
    )
    print("Select response:", r.text[:300])
    r.raise_for_status()
    return r.json()["testid"]


def get_json(url):
    r = SESSION.get(url, timeout=120)
    r.raise_for_status()
    return r.json()


def save_payload_to_csv(raw, out_csv):
    payload = raw.get("payload", raw)

    rows = []
    for k, v in payload.items():
        rows.append({
            "name": k,
            "unit": v.get("Unit"),
            "description": v.get("Description"),
            "minimum": v.get("Minimum"),
            "maximum": v.get("Maximum"),
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return df


def print_filtered(df, title, keywords):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

    mask = df.apply(
        lambda row: any(
            kw.lower() in (
                str(row["name"]) + " " + str(row["description"])
            ).lower()
            for kw in keywords
        ),
        axis=1
    )

    sub = df[mask].copy()

    if sub.empty:
        print("No matched variables.")
        return

    pd.set_option("display.max_rows", 200)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)

    print(sub[["name", "unit", "description", "minimum", "maximum"]].to_string(index=False))


def main():
    reset_boptest()

    testid = select_testcase()
    print("Selected testid:", testid)

    inputs_raw = get_json(f"{BASE_URL}/inputs/{testid}")
    measurements_raw = get_json(f"{BASE_URL}/measurements/{testid}")

    inputs_df = save_payload_to_csv(inputs_raw, "simple_air_inputs.csv")
    measurements_df = save_payload_to_csv(measurements_raw, "simple_air_measurements.csv")

    print("\nSaved:")
    print("simple_air_inputs.csv")
    print("simple_air_measurements.csv")

    control_keywords = [
        "ove", "override",
        "cool", "coo",
        "temperature", "temp",
        "setpoint", "set",
        "supply", "ahu",
        "fan", "damper",
        "valve", "chiller",
        "vav", "zone"
    ]

    measurement_keywords = [
        "zone", "zon",
        "temperature", "temp",
        "cool", "coo",
        "power", "electric",
        "energy",
        "chiller",
        "fan",
        "supply",
        "outdoor", "drybulb",
        "solar", "wea"
    ]

    print_filtered(
        inputs_df,
        "Candidate controllable inputs for simple_air",
        control_keywords
    )

    print_filtered(
        measurements_df,
        "Candidate measurements for simple_air",
        measurement_keywords
    )


if __name__ == "__main__":
    main()