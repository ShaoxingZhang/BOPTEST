import time
import math
from pathlib import Path

import requests
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv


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

# Occupancy schedule
OCC_START_HOUR = 8
OCC_END_HOUR = 18

# Occupied comfort bounds
OCC_COMFORT_LOWER_C = 20.0
OCC_COMFORT_UPPER_C = 26.0

# Unoccupied relaxed bounds
UNOCC_COMFORT_LOWER_C = 18.0
UNOCC_COMFORT_UPPER_C = 30.0

# Zone setpoints
OCC_ZONE_COOLING_SETPOINT_C = 26.0
OCC_ZONE_HEATING_SETPOINT_C = 20.0
UNOCC_ZONE_COOLING_SETPOINT_C = 30.0
UNOCC_ZONE_HEATING_SETPOINT_C = 18.0

# SAT control range
SAT_MIN_C = 12.0
SAT_MAX_C = 18.0
SAT_INITIAL_C = 14.0
MAX_DELTA_C = 0.5

# Reward weights
W_ENERGY = 1.0
W_OCC_DISCOMFORT = 10.0
W_UNOCC_DISCOMFORT = 1.0
W_ACTION_CHANGE = 0.05
W_LOW_SAT = 0.02

# Training settings
TRAIN_EPISODES = 5
TOTAL_TIMESTEPS = TRAIN_EPISODES * MAX_STEPS

MODEL_NAME = "ppo_simple_air_sat_no_shield"
EVAL_CSV = "ppo_simple_air_no_shield_eval.csv"
EVAL_SUMMARY_CSV = "ppo_simple_air_no_shield_eval_summary.csv"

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


def get_hour_of_day(time_s):
    return (time_s % 86400) / 3600.0


def is_occupied(time_s):
    hour = get_hour_of_day(time_s)
    return OCC_START_HOUR <= hour < OCC_END_HOUR


def get_comfort_bounds(time_s):
    if is_occupied(time_s):
        return OCC_COMFORT_LOWER_C, OCC_COMFORT_UPPER_C
    return UNOCC_COMFORT_LOWER_C, UNOCC_COMFORT_UPPER_C


def get_zone_setpoints(time_s):
    if is_occupied(time_s):
        return OCC_ZONE_HEATING_SETPOINT_C, OCC_ZONE_COOLING_SETPOINT_C
    return UNOCC_ZONE_HEATING_SETPOINT_C, UNOCC_ZONE_COOLING_SETPOINT_C


def calc_discomfort(zone_temps_c, lower_c, upper_c):
    discomfort = 0.0

    for t in zone_temps_c:
        discomfort += max(0.0, t - upper_c) ** 2
        discomfort += max(0.0, lower_c - t) ** 2

    return discomfort


# ============================================================
# Gym environment: PPO without shield
# ============================================================
class SimpleAirSATPPOEnv(gym.Env):
    """
    BOPTEST Gymnasium environment for multizone_office_simple_air.

    PPO without comfort shield:
        - Only applies physical SAT range clipping.
        - No rule forcing SAT down when zone temperature is high.

    Action:
        One continuous action in [-1, 1].
        delta_SAT = action * 0.5°C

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
        occupied flag
        hour-of-day sin/cos
    """

    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()

        self.testid = None
        self.current_sat_c = SAT_INITIAL_C
        self.current_step = 0
        self.last_payload = None

        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Observation dimension = 14
        low = np.array(
            [
                15, 15, 15, 15, 15,    # zone temps
                -20, -20, 0,           # outdoor dry, wet, solar
                SAT_MIN_C, 0, 0,       # current SAT, flow, power kW
                0,                     # occupied flag
                -1, -1,                # sin hour, cos hour
            ],
            dtype=np.float32,
        )

        high = np.array(
            [
                35, 35, 35, 35, 35,
                45, 35, 1200,
                SAT_MAX_C, 20, 200,
                1,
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
    # BOPTEST API
    # --------------------------------------------------------
    def _select_testcase(self):
        print(f"\nSelecting testcase: {TESTCASE}")

        r = SESSION.post(
            f"{BASE_URL}/testcases/{TESTCASE}/select",
            timeout=300,
        )

        print("Select response:", r.text[:300])
        r.raise_for_status()

        self.testid = r.json()["testid"]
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

    def _advance(self, sat_sp_c, current_time_s):
        payload = self._build_control_payload(sat_sp_c, current_time_s)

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
    def _build_control_payload(self, sat_sp_c, current_time_s):
        payload = {}

        heating_sp_c, cooling_sp_c = get_zone_setpoints(current_time_s)
        zones = ["Cor", "Eas", "Nor", "Sou", "Wes"]

        for z in zones:
            payload[f"hvac_oveZonSup{z}_TZonCooSet_activate"] = 1
            payload[f"hvac_oveZonSup{z}_TZonCooSet_u"] = c_to_k(cooling_sp_c)

            payload[f"hvac_oveZonSup{z}_TZonHeaSet_activate"] = 1
            payload[f"hvac_oveZonSup{z}_TZonHeaSet_u"] = c_to_k(heating_sp_c)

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

        # PPO without comfort shield:
        # only clip SAT into physical control range
        next_sat_c = clip(proposed_sat_c, SAT_MIN_C, SAT_MAX_C)

        if self.last_payload is None:
            current_time_s = START_TIME
        else:
            current_time_s = self.last_payload["time"]

        payload = self._advance(next_sat_c, current_time_s)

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
        hour = get_hour_of_day(time_s)
        hour_angle = 2 * math.pi * hour / 24.0
        occupied_flag = 1.0 if is_occupied(time_s) else 0.0

        obs = np.array(
            zone_temps
            + [
                outdoor_temp_c,
                outdoor_wetbulb_c,
                solar,
                self.current_sat_c,
                supply_flow,
                total_power_kw,
                occupied_flag,
                math.sin(hour_angle),
                math.cos(hour_angle),
            ],
            dtype=np.float32,
        )

        return obs

    def _calculate_reward(self, payload, sat_prev_c, sat_next_c):
        total_power_w = self._extract_total_hvac_power_w(payload)
        energy_kwh = total_power_w * STEP / 3600.0 / 1000.0

        time_s = payload["time"]
        occupied = is_occupied(time_s)
        lower_c, upper_c = get_comfort_bounds(time_s)

        zone_temps = self._extract_zone_temps(payload)
        discomfort = calc_discomfort(zone_temps, lower_c, upper_c)

        if occupied:
            discomfort_weight = W_OCC_DISCOMFORT
        else:
            discomfort_weight = W_UNOCC_DISCOMFORT

        action_change = (sat_next_c - sat_prev_c) ** 2
        low_sat_penalty = max(0.0, 14.0 - sat_next_c) ** 2

        reward = -(
            W_ENERGY * energy_kwh
            + discomfort_weight * discomfort
            + W_ACTION_CHANGE * action_change
            + W_LOW_SAT * low_sat_penalty
        )

        reward_terms = {
            "energy_kwh": energy_kwh,
            "discomfort": discomfort,
            "discomfort_weight": discomfort_weight,
            "action_change": action_change,
            "low_sat_penalty": low_sat_penalty,
            "reward": reward,
            "occupied": int(occupied),
            "comfort_lower_C": lower_c,
            "comfort_upper_C": upper_c,
        }

        return reward, reward_terms

    def _get_info(self, payload, reward_terms):
        zone_temps = self._extract_zone_temps(payload)
        total_power_w = self._extract_total_hvac_power_w(payload)

        time_s = payload["time"]
        occupied = is_occupied(time_s)
        lower_c, upper_c = get_comfort_bounds(time_s)
        heating_sp_c, cooling_sp_c = get_zone_setpoints(time_s)

        info = {
            "time_s": time_s,
            "hour_of_day": get_hour_of_day(time_s),
            "occupied": int(occupied),

            "zone_temp_cor_C": zone_temps[0],
            "zone_temp_eas_C": zone_temps[1],
            "zone_temp_nor_C": zone_temps[2],
            "zone_temp_sou_C": zone_temps[3],
            "zone_temp_wes_C": zone_temps[4],
            "zone_temp_avg_C": sum(zone_temps) / len(zone_temps),
            "zone_temp_max_C": max(zone_temps),

            "outdoor_temp_C": k_to_c(payload["weaSta_reaWeaTDryBul_y"]),
            "outdoor_wetbulb_C": k_to_c(payload["weaSta_reaWeaTWetBul_y"]),
            "solar_global_W_m2": safe_get(payload, "weaSta_reaWeaHGloHor_y", 0.0),

            "actual_ahu_supply_air_temp_C": k_to_c(payload["hvac_reaAhu_TSup_y"]),
            "ahu_supply_air_flow_m3_s": safe_get(payload, "hvac_reaAhu_V_flow_sup_y", 0.0),

            "chiller_power_W": safe_get(payload, "chi_reaPChi_y", 0.0),
            "ahu_fan_power_W": safe_get(payload, "hvac_reaAhu_PFanSup_y", 0.0),
            "total_hvac_power_W": total_power_w,

            "current_sat_C": self.current_sat_c,

            "zone_heating_setpoint_C": heating_sp_c,
            "zone_cooling_setpoint_C": cooling_sp_c,
            "comfort_lower_C": lower_c,
            "comfort_upper_C": upper_c,
        }

        if reward_terms:
            info.update(reward_terms)

        return info


# ============================================================
# Training and evaluation
# ============================================================
def make_env():
    def _init():
        env = SimpleAirSATPPOEnv()
        env = Monitor(env)
        return env

    return _init


def train_ppo():
    if not wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready. Please start Docker/BOPTEST services first.")

    print("\n====================================================")
    print("Training PPO without shield")
    print("====================================================")

    env = DummyVecEnv([make_env()])

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=MAX_STEPS,
        batch_size=120,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        seed=42,
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS)

    model.save(MODEL_NAME)
    print(f"Saved model to {MODEL_NAME}.zip")

    return model


def evaluate_model(model):
    print("\n====================================================")
    print("Evaluating PPO without shield")
    print("====================================================")

    eval_env = SimpleAirSATPPOEnv()
    obs, info = eval_env.reset()

    rows = []

    for i in range(MAX_STEPS):
        action, _ = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = eval_env.step(action)

        row = {
            "step": i,
            "reward": reward,
            "action": float(np.asarray(action)[0]),
            **info,
        }

        rows.append(row)

        if i % 24 == 0:
            print(
                f"step {i:03d}, "
                f"time={info['time_s']:.0f}s, "
                f"hour={info['hour_of_day']:.1f}, "
                f"occ={info['occupied']}, "
                f"SAT={info['sat_setpoint_C']:.2f}°C, "
                f"Tz_max={info['zone_temp_max_C']:.2f}°C, "
                f"Tout={info['outdoor_temp_C']:.2f}°C, "
                f"Ptot={info['total_hvac_power_W']:.1f} W, "
                f"reward={reward:.3f}"
            )

        if terminated or truncated:
            print("Evaluation episode finished.")
            break

    df = pd.DataFrame(rows)
    df.to_csv(EVAL_CSV, index=False, encoding="utf-8-sig")

    summary = {
        "total_reward": df["reward"].sum(),
        "mean_reward": df["reward"].mean(),

        "total_energy_kWh": df["energy_kwh"].sum(),
        "occupied_energy_kWh": df.loc[df["occupied"] == 1, "energy_kwh"].sum(),
        "unoccupied_energy_kWh": df.loc[df["occupied"] == 0, "energy_kwh"].sum(),

        "total_discomfort": df["discomfort"].sum(),
        "occupied_discomfort": df.loc[df["occupied"] == 1, "discomfort"].sum(),
        "unoccupied_discomfort": df.loc[df["occupied"] == 0, "discomfort"].sum(),

        "occupied_violation_hours": (
            ((df["occupied"] == 1) & (df["discomfort"] > 0)).sum() * STEP / 3600
        ),
        "unoccupied_violation_hours": (
            ((df["occupied"] == 0) & (df["discomfort"] > 0)).sum() * STEP / 3600
        ),

        "max_zone_temp_C": df["zone_temp_max_C"].max(),
        "mean_zone_temp_C": df["zone_temp_avg_C"].mean(),

        "mean_sat_C": df["sat_setpoint_C"].mean(),
        "min_sat_C": df["sat_setpoint_C"].min(),
        "max_sat_C": df["sat_setpoint_C"].max(),

        "mean_total_hvac_power_W": df["total_hvac_power_W"].mean(),
        "mean_chiller_power_W": df["chiller_power_W"].mean(),
        "mean_fan_power_W": df["ahu_fan_power_W"].mean(),
    }

    summary_df = pd.DataFrame([summary])
    summary_df.to_csv(EVAL_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("Evaluation finished.")
    print(f"Saved rollout to {EVAL_CSV}")
    print(f"Saved summary to {EVAL_SUMMARY_CSV}")
    print("====================================================")
    print(pd.Series(summary))


def main():
    Path(".").mkdir(parents=True, exist_ok=True)

    model = train_ppo()
    evaluate_model(model)


if __name__ == "__main__":
    main()