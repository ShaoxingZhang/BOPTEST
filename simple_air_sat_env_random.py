import time
import math
from pathlib import Path

import requests
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces


# ============================================================
# Basic settings
# ============================================================
BASE_URL = "http://127.0.0.1:8000"
TESTCASE = "multizone_office_simple_air"

# Hottest 5-day window selected from weather scan
START_TIME = 16887600

STEP = 900          # 15 min
WARMUP = 604800     # 7 days
N_DAYS = 5
MAX_STEPS = N_DAYS * 24 * 4

# Zone setpoints
ZONE_COOLING_SETPOINT_C = 26.0
ZONE_HEATING_SETPOINT_C = 20.0

# Comfort bounds
COMFORT_UPPER_C = 26.0
COMFORT_LOWER_C = 20.0

# SAT control range
SAT_MIN_C = 12.0
SAT_MAX_C = 18.0
SAT_INITIAL_C = 14.0
MAX_DELTA_C = 0.5

# Reward weights
W_ENERGY = 1.0
W_DISCOMFORT = 10.0
W_ACTION_CHANGE = 0.05
W_LOW_SAT = 0.02

# Output
OUT_RANDOM_TEST = "simple_air_gym_random_rollout.csv"

# Do not use system proxy for localhost
SESSION = requests.Session()
SESSION.trust_env = False


# ============================================================
# Helper functions
# ============================================================
def k_to_c(x):
    return x - 273.15


def c_to_k(x):
    return x + 273.15


def clip(x, lower, upper):
    return max(lower, min(upper, x))


def wait_api_ready(timeout_s=60):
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


def safe_get(payload, key, default=0.0):
    return payload[key] if key in payload else default


def calc_discomfort(zone_temps_c):
    discomfort = 0.0

    for t in zone_temps_c:
        discomfort += max(0.0, t - COMFORT_UPPER_C) ** 2
        discomfort += max(0.0, COMFORT_LOWER_C - t) ** 2

    return discomfort


# ============================================================
# Gym environment
# ============================================================
class SimpleAirSATEnv(gym.Env):
    """
    BOPTEST Gymnasium environment for multizone_office_simple_air.

    Action:
        One continuous action in [-1, 1].
        It is mapped to AHU supply air temperature setpoint increment:
            delta_SAT = action * MAX_DELTA_C

    Controlled variable:
        hvac_oveAhu_TSupSet_u

    Observation:
        5 zone temperatures
        outdoor dry-bulb temperature
        outdoor wet-bulb temperature
        solar radiation
        current SAT setpoint
        AHU supply air flow
        total HVAC power
        hour-of-day sin/cos
    """

    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()

        self.testid = None
        self.current_sat_c = SAT_INITIAL_C
        self.current_step = 0
        self.last_payload = None

        # One action: SAT increment command
        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Observation dimension:
        # 5 zone temps + outdoor dry + outdoor wet + solar
        # + current SAT + supply air flow + total HVAC power kW
        # + sin hour + cos hour = 13
        low = np.array(
            [
                15, 15, 15, 15, 15,
                -20, -20, 0,
                SAT_MIN_C, 0, 0,
                -1, -1,
            ],
            dtype=np.float32,
        )

        high = np.array(
            [
                35, 35, 35, 35, 35,
                45, 35, 1200,
                SAT_MAX_C, 20, 200,
                1, 1,
            ],
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(
            low=low,
            high=high,
            dtype=np.float32,
        )

        self._select_testcase()
        self._set_step()

    # --------------------------------------------------------
    # BOPTEST API methods
    # --------------------------------------------------------
    def _select_testcase(self):
        print(f"\nSelecting testcase: {TESTCASE}")

        r = SESSION.post(
            f"{BASE_URL}/testcases/{TESTCASE}/select",
            timeout=300,
        )

        print("Select response:", r.text[:300])
        r.raise_for_status()

        data = r.json()
        self.testid = data["testid"]

        print("Selected testid:", self.testid)

    def _set_step(self):
        r = SESSION.put(
            f"{BASE_URL}/step/{self.testid}",
            json={"step": STEP},
            timeout=60,
        )

        print("Step response:", r.text[:250])
        r.raise_for_status()

    def _initialize(self):
        r = SESSION.put(
            f"{BASE_URL}/initialize/{self.testid}",
            json={
                "start_time": START_TIME,
                "warmup_period": WARMUP,
            },
            timeout=300,
        )

        print("Initialize response:", r.text[:250])
        r.raise_for_status()

        data = r.json()
        if data.get("status") != 200:
            raise RuntimeError(f"Initialize failed: {data}")

        return data["payload"]

    def _advance(self, sat_sp_c):
        payload = self._build_control_payload(sat_sp_c)

        r = SESSION.post(
            f"{BASE_URL}/advance/{self.testid}",
            json=payload,
            timeout=180,
        )

        r.raise_for_status()

        data = r.json()
        if data.get("status") != 200:
            raise RuntimeError(f"Advance failed: {data}")

        return data["payload"]

    # --------------------------------------------------------
    # Control payload
    # --------------------------------------------------------
    def _build_control_payload(self, sat_sp_c):
        payload = {}

        zones = ["Cor", "Eas", "Nor", "Sou", "Wes"]

        for z in zones:
            payload[f"hvac_oveZonSup{z}_TZonCooSet_activate"] = 1
            payload[f"hvac_oveZonSup{z}_TZonCooSet_u"] = c_to_k(ZONE_COOLING_SETPOINT_C)

            payload[f"hvac_oveZonSup{z}_TZonHeaSet_activate"] = 1
            payload[f"hvac_oveZonSup{z}_TZonHeaSet_u"] = c_to_k(ZONE_HEATING_SETPOINT_C)

        payload.update(
            {
                "hvac_oveAhu_TSupSet_activate": 1,
                "hvac_oveAhu_TSupSet_u": c_to_k(sat_sp_c),
            }
        )

        return payload

    # --------------------------------------------------------
    # Gym methods
    # --------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_sat_c = SAT_INITIAL_C
        self.current_step = 0

        payload = self._initialize()
        self.last_payload = payload

        obs = self._get_obs(payload)
        info = self._get_info(payload, reward_terms=None)

        return obs, info

    def step(self, action):
        action_value = float(np.asarray(action)[0])

        # Map action [-1, 1] to SAT increment [-0.5, 0.5] °C
        delta_sat_c = action_value * MAX_DELTA_C
        proposed_sat_c = self.current_sat_c + delta_sat_c

        # Basic safety clipping
        next_sat_c = clip(proposed_sat_c, SAT_MIN_C, SAT_MAX_C)

        # Simple comfort shield based on previous state
        if self.last_payload is not None:
            prev_zone_temps = self._extract_zone_temps(self.last_payload)
            prev_zone_max = max(prev_zone_temps)

            # If zone is close to upper bound, do not allow further SAT increase
            if prev_zone_max > COMFORT_UPPER_C - 0.3:
                next_sat_c = min(next_sat_c, self.current_sat_c)

            # If zone is already overheated, force SAT decrease
            if prev_zone_max > COMFORT_UPPER_C:
                next_sat_c = min(next_sat_c, self.current_sat_c - MAX_DELTA_C)
                next_sat_c = clip(next_sat_c, SAT_MIN_C, SAT_MAX_C)

        payload = self._advance(next_sat_c)

        obs = self._get_obs(payload)

        reward, reward_terms = self._calculate_reward(
            payload=payload,
            sat_prev_c=self.current_sat_c,
            sat_next_c=next_sat_c,
        )

        self.current_sat_c = next_sat_c
        self.current_step += 1
        self.last_payload = payload

        terminated = False
        truncated = self.current_step >= MAX_STEPS

        info = self._get_info(payload, reward_terms)
        info["action_raw"] = action_value
        info["sat_setpoint_C"] = next_sat_c

        return obs, reward, terminated, truncated, info

    # --------------------------------------------------------
    # Observation / reward / info
    # --------------------------------------------------------
    def _extract_zone_temps(self, payload):
        return [
            k_to_c(payload["hvac_reaZonCor_TZon_y"]),
            k_to_c(payload["hvac_reaZonEas_TZon_y"]),
            k_to_c(payload["hvac_reaZonNor_TZon_y"]),
            k_to_c(payload["hvac_reaZonSou_TZon_y"]),
            k_to_c(payload["hvac_reaZonWes_TZon_y"]),
        ]

    def _extract_total_hvac_power_w(self, payload):
        chiller_power_w = safe_get(payload, "chi_reaPChi_y", 0.0)
        chw_pump_power_w = safe_get(payload, "chi_reaPPumDis_y", 0.0)

        heat_pump_power_w = safe_get(payload, "heaPum_reaPHeaPum_y", 0.0)
        hw_pump_power_w = safe_get(payload, "heaPum_reaPPumDis_y", 0.0)

        ahu_fan_power_w = safe_get(payload, "hvac_reaAhu_PFanSup_y", 0.0)
        ahu_cooling_pump_power_w = safe_get(payload, "hvac_reaAhu_PPumCoo_y", 0.0)
        ahu_heating_pump_power_w = safe_get(payload, "hvac_reaAhu_PPumHea_y", 0.0)

        return (
            chiller_power_w
            + chw_pump_power_w
            + heat_pump_power_w
            + hw_pump_power_w
            + ahu_fan_power_w
            + ahu_cooling_pump_power_w
            + ahu_heating_pump_power_w
        )

    def _get_obs(self, payload):
        zone_temps = self._extract_zone_temps(payload)

        outdoor_temp_c = k_to_c(payload["weaSta_reaWeaTDryBul_y"])
        outdoor_wetbulb_c = k_to_c(payload["weaSta_reaWeaTWetBul_y"])
        solar = safe_get(payload, "weaSta_reaWeaHGloHor_y", 0.0)

        supply_flow = safe_get(payload, "hvac_reaAhu_V_flow_sup_y", 0.0)
        total_power_kw = self._extract_total_hvac_power_w(payload) / 1000.0

        time_s = payload["time"]
        hour = (time_s % 86400) / 3600.0
        hour_angle = 2 * math.pi * hour / 24.0

        obs = np.array(
            zone_temps
            + [
                outdoor_temp_c,
                outdoor_wetbulb_c,
                solar,
                self.current_sat_c,
                supply_flow,
                total_power_kw,
                math.sin(hour_angle),
                math.cos(hour_angle),
            ],
            dtype=np.float32,
        )

        return obs

    def _calculate_reward(self, payload, sat_prev_c, sat_next_c):
        total_power_w = self._extract_total_hvac_power_w(payload)

        # Energy per step, kWh
        energy_kwh = total_power_w * STEP / 3600.0 / 1000.0

        zone_temps = self._extract_zone_temps(payload)
        discomfort = calc_discomfort(zone_temps)

        action_change = (sat_next_c - sat_prev_c) ** 2

        # Mild penalty to avoid always staying at too low SAT
        low_sat_penalty = max(0.0, 14.0 - sat_next_c) ** 2

        reward = -(
            W_ENERGY * energy_kwh
            + W_DISCOMFORT * discomfort
            + W_ACTION_CHANGE * action_change
            + W_LOW_SAT * low_sat_penalty
        )

        reward_terms = {
            "energy_kwh": energy_kwh,
            "discomfort": discomfort,
            "action_change": action_change,
            "low_sat_penalty": low_sat_penalty,
            "reward": reward,
        }

        return reward, reward_terms

    def _get_info(self, payload, reward_terms):
        zone_temps = self._extract_zone_temps(payload)
        total_power_w = self._extract_total_hvac_power_w(payload)

        info = {
            "time_s": payload["time"],

            "zone_temp_cor_C": zone_temps[0],
            "zone_temp_eas_C": zone_temps[1],
            "zone_temp_nor_C": zone_temps[2],
            "zone_temp_sou_C": zone_temps[3],
            "zone_temp_wes_C": zone_temps[4],
            "zone_temp_avg_C": sum(zone_temps) / len(zone_temps),
            "zone_temp_max_C": max(zone_temps),

            "outdoor_temp_C": k_to_c(payload["weaSta_reaWeaTDryBul_y"]),
            "solar_global_W_m2": safe_get(payload, "weaSta_reaWeaHGloHor_y", 0.0),

            "actual_ahu_supply_air_temp_C": k_to_c(payload["hvac_reaAhu_TSup_y"]),
            "ahu_supply_air_flow_m3_s": safe_get(payload, "hvac_reaAhu_V_flow_sup_y", 0.0),

            "chiller_power_W": safe_get(payload, "chi_reaPChi_y", 0.0),
            "ahu_fan_power_W": safe_get(payload, "hvac_reaAhu_PFanSup_y", 0.0),
            "total_hvac_power_W": total_power_w,

            "current_sat_C": self.current_sat_c,
        }

        if reward_terms:
            info.update(reward_terms)

        return info


# ============================================================
# Random rollout test
# ============================================================
def run_random_rollout():
    if not wait_api_ready(timeout_s=60):
        raise RuntimeError(
            "BOPTEST API is not ready. Please start Docker/BOPTEST services first."
        )

    env = SimpleAirSATEnv()

    obs, info = env.reset()

    rows = []

    print("\n====================================================")
    print("Running random policy rollout")
    print("====================================================")

    for i in range(MAX_STEPS):
        action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)

        row = {
            "step": i,
            "reward": reward,
            "action": float(action[0]),
            **info,
        }

        rows.append(row)

        if i % 24 == 0:
            print(
                f"step {i:03d}, "
                f"time={info['time_s']:.0f}s, "
                f"action={float(action[0]):.3f}, "
                f"SAT={info['sat_setpoint_C']:.2f}°C, "
                f"Tz_max={info['zone_temp_max_C']:.2f}°C, "
                f"Tout={info['outdoor_temp_C']:.2f}°C, "
                f"Ptot={info['total_hvac_power_W']:.1f} W, "
                f"reward={reward:.3f}"
            )

        if terminated or truncated:
            print("Episode finished.")
            break

    df = pd.DataFrame(rows)
    df.to_csv(OUT_RANDOM_TEST, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("Random rollout finished.")
    print(f"Saved to {OUT_RANDOM_TEST}")
    print("====================================================")

    summary = {
        "total_reward": df["reward"].sum(),
        "mean_reward": df["reward"].mean(),
        "total_energy_kWh": df["energy_kwh"].sum(),
        "total_discomfort": df["discomfort"].sum(),
        "max_zone_temp_C": df["zone_temp_max_C"].max(),
        "mean_sat_C": df["sat_setpoint_C"].mean(),
        "min_sat_C": df["sat_setpoint_C"].min(),
        "max_sat_C": df["sat_setpoint_C"].max(),
    }

    print(pd.Series(summary))


if __name__ == "__main__":
    Path(".").mkdir(parents=True, exist_ok=True)
    run_random_rollout()