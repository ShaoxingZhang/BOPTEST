import requests
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class BOPTESTEnv(gym.Env):
    def __init__(self):
        super().__init__()

        self.base_url = "http://127.0.0.1:8000"
        self.testcase = "multizone_office_simple_hydronic"

        # 动作：冷源供水温度 7℃ / 10℃ / 13℃
        self.action_space = spaces.Discrete(3)

        # 状态：[北区室温, 南区室温, 室外干球温度, 冷源功率]
        self.observation_space = spaces.Box(
            low=np.array([270, 270, 240, 0], dtype=np.float32),
            high=np.array([310, 310, 330, 1e7], dtype=np.float32),
            dtype=np.float32
        )

        self.testid = "497cc79a-0f10-4604-893b-8994db9446b6"
        self.step_count = 0
        self.max_steps = 24

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.step_count = 0

        # 不再自动 select，直接使用已有 testid
        print("使用已有 testid:", self.testid)

        data = self._advance(action=1)
        obs = self._make_obs(data)

        return obs, {}

    def _advance(self, action):
        temp_map = [280.15, 283.15, 286.15]
        supply_temp = temp_map[int(action)]

        res = requests.post(
            f"{self.base_url}/advance/{self.testid}",
            json={
                "bms_oveTProCoo_activate": 1,
                "bms_oveTProCoo_u": supply_temp
            },
            timeout=300
        )
        res.raise_for_status()

        payload = res.json()["payload"]
        return payload

    def _make_obs(self, data):
        t_north = data["structure_reaTZonNz_y"]
        t_south = data["structure_reaTZonSz_y"]
        t_outdoor = data["weaSta_reaWeaTDryBul_y"]
        cooling_power = data["heating_cooling_reaPProCoo_y"]

        return np.array(
            [t_north, t_south, t_outdoor, cooling_power],
            dtype=np.float32
        )

    def step(self, action):
        data = self._advance(action)

        obs = self._make_obs(data)

        t_north = data["structure_reaTZonNz_y"]
        t_south = data["structure_reaTZonSz_y"]
        cooling_power = data["heating_cooling_reaPProCoo_y"]
        pump_power = data["heating_cooling_reaPPumProCoo_y"]

        target_temp = 295.15  # 22℃
        comfort_penalty = (
            abs(t_north - target_temp) +
            abs(t_south - target_temp)
        ) / 2

        energy_penalty = cooling_power + pump_power

        reward = -comfort_penalty - 0.001 * energy_penalty

        self.step_count += 1
        terminated = self.step_count >= self.max_steps
        truncated = False

        info = {
            "testid": self.testid,
            "action": int(action),
            "t_north_C": t_north - 273.15,
            "t_south_C": t_south - 273.15,
            "cooling_power_W": cooling_power,
            "pump_power_W": pump_power,
            "comfort_penalty": comfort_penalty,
            "energy_penalty": energy_penalty,
            "reward": reward
        }

        return obs, reward, terminated, truncated, info