import gymnasium as gym
from gymnasium import spaces
import numpy as np


class SimpleHVACEnv(gym.Env):
    def __init__(self):
        super(SimpleHVACEnv, self).__init__()

        # 状态：[室内温度, 室外温度, 小时, 内部负荷, 电价]
        self.observation_space = spaces.Box(
            low=np.array([0, -20, 0, 0, 0]),
            high=np.array([50, 50, 23, 10, 5]),
            dtype=np.float32
        )

        # 动作：0=关，1=小制冷，2=中制冷，3=大制冷
        self.action_space = spaces.Discrete(4)

        self.target_temp = 24.0
        self.max_steps = 24
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.step_count = 0
        self.hour = 0
        self.indoor_temp = 28.0

        return self._get_obs(), {}

    def _outdoor_temp(self):
        # 模拟一天室外温度变化：下午最高，夜间较低
        return 30 + 6 * np.sin((self.hour - 8) / 24 * 2 * np.pi)

    def _internal_load(self):
        # 白天人员/设备负荷高，夜间低
        if 8 <= self.hour <= 18:
            return 5.0
        else:
            return 1.0

    def _electricity_price(self):
        # 简化分时电价
        if 9 <= self.hour <= 12 or 18 <= self.hour <= 21:
            return 1.5   # 高峰
        elif 0 <= self.hour <= 6:
            return 0.5   # 低谷
        else:
            return 1.0   # 平段

    def _get_obs(self):
        outdoor = self._outdoor_temp()
        load = self._internal_load()
        price = self._electricity_price()

        return np.array(
            [self.indoor_temp, outdoor, self.hour, load, price],
            dtype=np.float32
        )

    def step(self, action):
        outdoor = self._outdoor_temp()
        load = self._internal_load()
        price = self._electricity_price()

        # 不同动作对应不同制冷量和功率
        cooling_effect = [0.0, 0.6, 1.2, 2.0][action]
        power = [0.0, 1.0, 2.0, 3.5][action]

        # 简化热平衡：室外传热 + 内部负荷 - 空调制冷
        heat_gain_from_outdoor = 0.08 * (outdoor - self.indoor_temp)
        heat_gain_from_load = 0.15 * load

        self.indoor_temp += heat_gain_from_outdoor + heat_gain_from_load - cooling_effect

        # 舒适惩罚：23~26℃ 内不惩罚，超过后采用平方惩罚
        if 23 <= self.indoor_temp <= 26:
            comfort_penalty = 0
        else:
            comfort_penalty = abs(self.indoor_temp - self.target_temp) ** 2

        # 过冷额外惩罚：低于22℃，认为明显过冷
        if self.indoor_temp < 22:
            comfort_penalty += 5

        energy_cost = power * price

        # 奖励：舒适优先，其次节能
        reward = -2.0 * comfort_penalty - 0.5 * energy_cost

        self.step_count += 1
        self.hour = (self.hour + 1) % 24

        terminated = self.step_count >= self.max_steps
        truncated = False

        return self._get_obs(), reward, terminated, truncated, {
            "indoor_temp": self.indoor_temp,
            "outdoor_temp": outdoor,
            "power": power,
            "price": price,
            "energy_cost": energy_cost,
            "comfort_penalty": comfort_penalty
        }