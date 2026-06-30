# train_complex_air_sac_future_weather_11_1.py

import gymnasium as gym
import torch
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from boptest_env import BOPTESTEnv  # 自定义BOPTEST环境
import json

# =========================
# 设置训练参数
# =========================
EPISODES = 10
STEP_MINUTES = 15  # 每次动作间隔15分钟
SEED = 42
DEVICE = "cpu"

# =========================
# 加载未来天气数据
# 假设你已有一个 csv/json 文件包含未来1h、3h、6h预测数据
# =========================
future_weather_file = "future_weather_14days.csv"
with open(future_weather_file, "r") as f:
    future_weather_data = json.load(f)

# =========================
# 创建BOPTEST环境
# =========================
def make_env():
    return BOPTESTEnv(
        testcase="multizone_office_simple_air",
        step_minutes=STEP_MINUTES,
        reward_type="energy_comfort",  # 参考9-3C
        include_future_weather=True,  # 新增未来天气
        future_weather=future_weather_data
    )

env = DummyVecEnv([make_env])

# =========================
# 初始化 SAC
# =========================
model = SAC(
    "MlpPolicy",
    env,
    verbose=1,
    device=DEVICE,
    learning_rate=3e-4,
    gamma=0.99,
    batch_size=256,
    buffer_size=100000
)

# =========================
# 训练
# =========================
model.learn(
    total_timesteps=EPISODES * env.num_envs * 24*4,  # 快速测试，每个episode约24h
    log_interval=1
)

# =========================
# 保存模型
# =========================
model.save("sac_complex_air_11_1_future_weather")

# =========================
# 测试评估
# =========================
obs = env.reset()
for step in range(24*4):  # 一天示例
    action, _states = model.predict(obs, deterministic=True)
    obs, rewards, done, info = env.step(action)

print("Test finished.")