import gymnasium as gym

env = gym.make(
    "LunarLander-v3",
    continuous=False,
    gravity=-10.0,
    enable_wind=True,
    wind_power=15.0,
    turbulence_power=1.5,
    render_mode='human',
)

observation, info = env.reset()
done = False
while not done:
    action = env.action_space.sample()

    observation, reward, terminated, truncated, info = env.step(action)

    done = terminated or truncated

    if done:
        break
