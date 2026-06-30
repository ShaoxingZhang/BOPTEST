import json
import requests
from pathlib import Path

BASE_URL = "http://127.0.0.1:8000"
TESTCASE = "multizone_office_complex_air"

session = requests.Session()
session.trust_env = False

print("Checking BOPTEST API...")
r = session.get(f"{BASE_URL}/testcases", timeout=10)
r.raise_for_status()
print("BOPTEST API is ready.")

print(f"Selecting testcase: {TESTCASE}")
r = session.post(
    f"{BASE_URL}/testcases/{TESTCASE}/select",
    timeout=300,
)
print("Select response:", r.text[:300])
r.raise_for_status()

testid = r.json()["testid"]
print("testid =", testid)

print("Querying inputs...")
r = session.get(
    f"{BASE_URL}/inputs/{testid}",
    timeout=120,
)
print("Inputs response head:", r.text[:300])
r.raise_for_status()

data = r.json()

out_file = "inputs_complex_air.json"
Path(out_file).write_text(
    json.dumps(data, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print(f"\nSaved to {out_file}")

payload = data.get("payload", data)

print("\n==============================")
print("All input point count")
print("==============================")
print(len(payload))

print("\n==============================")
print("All input point names")
print("==============================")
for k in payload.keys():
    print(k)

keywords = [
    "chi", "chiller", "chw", "water", "sup", "supply",
    "tsup", "tset", "set", "temperature", "coo", "cool"
]

print("\n==============================")
print("Matched input points")
print("==============================")

matched = []

for k, v in payload.items():
    text = (k + " " + str(v)).lower()
    if any(w.lower() in text for w in keywords):
        matched.append((k, v))

for k, v in matched:
    print(k)
    print(v)
    print("-" * 80)

print(f"\nTotal matched inputs: {len(matched)}")

print("\n==============================")
print("Possible chilled water / chiller supply temperature override candidates")
print("==============================")

found = False

for k, v in matched:
    text = (k + " " + str(v)).lower()

    looks_like_chiller = (
        "chi" in text
        or "chiller" in text
        or "chw" in text
        or "chilled" in text
        or "water" in text
    )

    looks_like_supply_temp_set = (
        "tsup" in text
        or "supply temperature" in text
        or "supply water temperature" in text
        or "temperature setpoint" in text
        or "tset" in text
    )

    if looks_like_chiller and looks_like_supply_temp_set:
        found = True
        print(k)
        print(v)
        print("-" * 80)

if not found:
    print("No obvious chilled-water/chiller supply-temperature override candidate found.")

print("\n==============================")
print("Recommended interpretation")
print("==============================")
print("If you see *_activate and *_u pairs related to chiller/CHW supply temperature, it can be used as an action.")
print("If you only see rea* measurement points, it can only be read, not controlled.")