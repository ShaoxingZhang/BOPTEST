import json
import requests
from pathlib import Path

BASE_URL = "http://127.0.0.1:8000"
TESTCASE = "multizone_office_simple_air"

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

Path("inputs_simple_air.json").write_text(
    json.dumps(data, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("\nSaved to inputs_simple_air.json")

payload = data.get("payload", data)

keywords = [
    "chi", "chiller", "sup", "supply", "water",
    "chw", "tset", "tsup", "temperature", "set"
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

candidate_keywords = [
    "tsup", "sup", "supply", "chw", "chi", "chiller"
]

for k, v in matched:
    text = (k + " " + str(v)).lower()
    if (
        ("chi" in text or "chiller" in text or "chw" in text)
        and ("sup" in text or "supply" in text or "tsup" in text or "set" in text)
    ):
        print(k)
        print(v)
        print("-" * 80)
