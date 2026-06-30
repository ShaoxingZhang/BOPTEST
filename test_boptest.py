from boptest_env import BOPTESTEnv

env = BOPTESTEnv()

obs, _ = env.reset()
print("初始状态:", obs)

for i in range(5):
    action = env.action_space.sample()
    obs, reward, done, _, info = env.step(action)

    print(
        f"Step {i} | "
        f"Action={action} | "
        f"北区={info['t_north_C']:.2f}℃ | "
        f"南区={info['t_south_C']:.2f}℃ | "
        f"冷源功率={info['cooling_power_W']:.1f}W | "
        f"Reward={reward:.2f}"
    )

    if done:
        break