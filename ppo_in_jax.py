import jax
import jax.numpy as jnp
from jax import random
import gymnasium as gym
import numpy as np
from functools import partial
import sys
from typing import Any, NamedTuple

PyTree = Any


def relu(x: jax.Array) -> jax.Array:
    return jnp.maximum(0, x)


Params = dict[str, jax.Array]


def init_params(key, obs_dims, action_dims):
    def he_normal(key, shape):
        # n_in is the first dimension in (in_features, out_features)
        fan_in = shape[0]
        std = jnp.sqrt(2.0 / fan_in)
        return std * random.normal(key, shape)

    key, *keys = random.split(key, 10)

    return {
        "w1": he_normal(keys[0], (obs_dims, 128)),
        "b1": jnp.zeros(128),
        "w2": he_normal(keys[2], (128, 128)),
        "b2": jnp.zeros(128),
        # policy head
        "w_pol_head": he_normal(keys[4], (128, action_dims)),
        "b_pol_head": jnp.zeros(action_dims),
        # action head
        "w_value_head": he_normal(keys[6], (128, 1)),
        "b_value_head": jnp.zeros(1),
    }


def forward(params, x) -> tuple[jax.Array, jax.Array]:
    l1 = relu(x @ params["w1"] + params["b1"])
    l2 = relu(l1 @ params["w2"] + params["b2"])

    policy_out = l2 @ params["w_pol_head"] + params["b_pol_head"]
    value_out = l2 @ params["w_value_head"] + params["b_value_head"]

    return policy_out, value_out.squeeze(-1)


def save_params_numpy(params: Params, path: str) -> None:
    # **params unpacks the dict into keyword arguments for npz
    np.savez(path, **params)


def load_params_numpy(path: str) -> Params:
    with np.load(path) as data:
        # Convert back to jax.Arrays
        return {key: jnp.array(val) for key, val in data.items()}


class Trajectory(NamedTuple):
    observations: np.ndarray  # shape (T, obs_dims)
    rewards: np.ndarray  # shape (T)
    actions: np.ndarray  # shape (T)
    logits: np.ndarray  # shape (T, action_dims)
    dones: np.ndarray  # shape (T)
    values: np.ndarray  # shape (T)


def collect_trajectory(env, params: Params, max_episode_length, key) -> Trajectory:
    N = max_episode_length

    obs_dims = env.observation_space.shape
    num_actions = env.action_space.n

    tau = Trajectory(
        observations=np.zeros((N, *obs_dims)),
        actions=np.zeros((N), dtype=int),
        rewards=np.zeros((N)),
        dones=np.zeros((N)),
        logits=np.zeros((N, num_actions)),
        values=np.zeros((N)),
    )

    observation, info = env.reset()
    for k in range(N):
        tau.observations[k] = observation

        action_logits, value = forward(params, observation)
        tau.logits[k] = action_logits
        tau.values[k] = value

        # sample an action from the logits
        key, subkey = random.split(key)
        action = random.categorical(subkey, action_logits, axis=-1).item()
        tau.actions[k] = action

        observation, reward, terminated, truncated, info = env.step(action)
        tau.rewards[k] = 0.1 * reward  # scaled reward

        if terminated or truncated:
            tau.dones[k + 1 :] = True
            break

    return tau


def collect_batch(
    env, params: Params, max_episode_length, key, num_trajectories
) -> list[Trajectory]:
    """
    We should utilize at least some parallelization here.
    """
    taus = []
    for _ in range(num_trajectories):
        key, subkey = random.split(key)
        tau = collect_trajectory(env, params, max_episode_length, subkey)
        taus.append(tau)
    return taus


@jax.jit
def return_t(rewards, mask, gamma) -> jax.Array:
    r"""
    We want to calculate the discounted return after timestep t, so
    G_t := sum_{k = 0}^N \gamma^k R_{t+k}
    We can more efficently calculate this by using the
    recursive formula
    G_t = R_t + \gamma G_{t+1}
    """
    _, G_t = jax.lax.scan(
        (lambda G_p1, R: (R + gamma * G_p1, R + gamma * G_p1)),
        0.0,
        rewards,
        reverse=True,
    )

    G_t = G_t * mask  # apply masking

    return G_t


def SGD(params, grads, lr) -> Params:
    return jax.tree.map((lambda param, grad: param - lr * grad), params, grads)


class AdamState(NamedTuple):
    m_t: PyTree  # same shape as parameters
    v_t: PyTree  # same shape as parameters
    t: jax.Array  # just the timestep


def init_adam(params: Params) -> AdamState:
    m_t = jax.tree.map((lambda param: jnp.zeros_like(param)), params)

    v_t = jax.tree.map((lambda param: jnp.zeros_like(param)), params)

    return AdamState(m_t=m_t, v_t=v_t, t=jnp.array(0))


def step_adam(
    params, grads, state, beta_1, beta_2, epsilon, alpha
) -> tuple[Params, AdamState]:
    # we need the newest timestep for all calculations
    t = state.t + 1

    def on_leafes(param, grad, m_t_m1, v_t_m1):
        # update components
        m_t = beta_1 * m_t_m1 + (1 - beta_1) * grad
        v_t = beta_2 * v_t_m1 + (1 - beta_2) * jnp.square(grad)

        # bias correction
        m_hat_t = m_t / (1 - jnp.power(beta_1, t))
        v_hat_t = v_t / (1 - jnp.power(beta_2, t))

        # update parameters
        param_new = param - alpha * (m_hat_t / (jnp.sqrt(v_hat_t) + epsilon))

        return param_new, m_t, v_t

    # new_params, m_t, v_t = jax.tree.map(on_leafes, params, grads, state.m_t, state.v_t)
    ret = jax.tree.map(on_leafes, params, grads, state.m_t, state.v_t)
    new_params, m_t, v_t = jax.tree.transpose(
        outer_treedef=jax.tree.structure(params),
        inner_treedef=jax.tree.structure((0, 0, 0)),
        pytree_to_transpose=ret,
    )

    return new_params, AdamState(m_t=m_t, v_t=v_t, t=t)


@jax.jit
def advantage_t(values_t, rewards_t, lam, dones_t, gamma) -> jax.Array:
    r"""
    Should measure how much we did better than the value function predicted.
    """
    mask = 1 - dones_t

    values_p1 = jnp.concatenate([values_t[1:], jnp.zeros([1])])

    delta_t = mask * (rewards_t + gamma * values_p1 - values_t)

    _, A_t = jax.lax.scan(
        (lambda A_p1, delta: (delta + gamma * lam * A_p1, delta + gamma * lam * A_p1)),
        0,
        delta_t,
        reverse=True,
    )

    return mask * A_t


def value_loss_t(returns, values) -> jax.Array:
    r"""
    L = 1/N * sum_t (G_t - V_t)^2,
    where N := |\tau|

    We have to make sure that |\tau| is the actual length, i.e. that we take
    masking into account, so
    N = mask.sum()
    """
    return (returns - values) ** 2


def policy_loss_t(
    old_log_probs, new_log_probs, advantages, mask, clip_epsilon
) -> jax.Array:
    r"""
    r_{\theta, t} = \pi_theta(a_t) / \pi_{old}(a_t)

    L_{\pi_\theta, t} = min(r_\theta A_t, clip(r_theta, 1-\epsilon, 1+\epsilon) A_t)
    """
    r = jnp.exp((new_log_probs - old_log_probs))

    surr1 = r * advantages
    surr2 = jnp.clip(r, min=1 - clip_epsilon, max=1 + clip_epsilon) * advantages

    return -jnp.minimum(surr1, surr2)


def entropy_loss(log_probs) -> jax.Array:
    r"""
    The entropy of a trajectory is defined as
    H(\tau, \pi) = - \sum_t \pi(a_t, s_t) * log(\pi(a_t, s_t))

    We will return an entropy loss per transition and then sum after the vmap
    """
    return jnp.sum(jnp.exp(log_probs) * log_probs, axis=-1)


def loss_fn(
    clip_epsilon,
    advantages,
    params: Params,
    tau: Trajectory,
    returns: jax.Array,
    entropy_loss_coef,
) -> jax.Array:
    r"""
    Calculate the loss for a given trajectory and parameters.
    """
    mask = 1 - tau.dones

    logits, values = jax.vmap(partial(forward, params))(tau.observations)

    old_log_probs = jax.nn.log_softmax(tau.logits)
    new_log_probs = jax.nn.log_softmax(logits)

    actions_indices = jnp.expand_dims(tau.actions, axis=-1)
    old_log_probs_taken = jnp.take_along_axis(
        old_log_probs, actions_indices, axis=-1
    ).squeeze(-1)
    new_log_probs_taken = jnp.take_along_axis(
        new_log_probs, actions_indices, axis=-1
    ).squeeze(-1)

    entropy_loss_val = entropy_loss(new_log_probs)
    policy_loss_val = policy_loss_t(
        old_log_probs_taken, new_log_probs_taken, advantages, mask, clip_epsilon
    )
    value_loss_val = value_loss_t(returns, values)

    return 0.5 * value_loss_val + policy_loss_val + entropy_loss_coef * entropy_loss_val


class train_config(NamedTuple):
    max_episode_length: int
    gamma: float
    lam: float
    clip_epsilon: float
    learning_rate: float
    entropy_loss_coef: float
    batch_size: int
    num_batches: int
    num_epochs: int
    adam_beta_1: float
    adam_beta_2: float
    adam_epsilon: float


def normalize_advantages(advantages: jax.Array, mask) -> jax.Array:
    mean = jnp.sum(advantages) / (jnp.sum(mask) + 1e-8)
    std = jnp.sqrt(jnp.sum(((advantages - mean) * mask) ** 2) / jnp.sum(mask))

    return ((advantages - mean) * mask) / (std + 1e-8)


def learn_from_trajectories(
    advantages, returns_t, config, mask, trajectories, train_state, t
):
    params, adam_state = train_state

    def losses_fn(taus, params) -> jax.Array:
        losses = jax.vmap(
            loss_fn,
            in_axes=(None, 0, None, 0, 0, None),
        )(
            config.clip_epsilon,
            advantages,
            params,
            taus,
            returns_t,
            config.entropy_loss_coef,
        )

        loss = jnp.sum(mask * losses) / (jnp.sum(mask) + 1e-8)

        return loss

    loss, grads = jax.value_and_grad(losses_fn, argnums=1)(trajectories, params)

    params, adam_state = step_adam(
        params,
        grads,
        adam_state,
        config.adam_beta_1,
        config.adam_beta_2,
        config.adam_epsilon,
        config.learning_rate,
    )

    return (params, adam_state), loss


def train(params: Params, config: train_config, key) -> Params:
    env = gym.make(
        "LunarLander-v3",
        continuous=False,
        # gravity=-10.0,
        # enable_wind=True,
        # wind_power=15.0,
        # turbulence_power=1.5,
    )

    adam_state = init_adam(params)

    for batch in range(config.num_batches):
        key, subkey = random.split(key)
        trajectories = collect_batch(
            env, params, config.max_episode_length, subkey, config.batch_size
        )
        trajectories = jax.tree.map(lambda *xs: jnp.stack(xs), *trajectories)

        mask = 1 - trajectories.dones

        # calculate and print average reward
        avg_reward = jnp.sum(trajectories.rewards) / config.num_batches
        avg_length = jnp.sum(mask) / config.num_batches
        print(
            f"Batch {batch}:\t\t Average reward during collection = {10 * avg_reward:.5f}\t\taverage length = {avg_length:.2f}"
        )

        # calculate returns
        returns_t = jax.vmap(
            return_t,
            in_axes=(0, 0, None),
        )(trajectories.rewards, mask, config.gamma)

        # calculate advantages
        advantages = jax.vmap(advantage_t, in_axes=(0, 0, None, 0, None))(
            trajectories.values,
            trajectories.rewards,
            config.lam,
            trajectories.dones,
            config.gamma,
        )
        # normalize advantages
        advantages = normalize_advantages(advantages, mask)

        # LEARN MULTIPLE TIMES FROM SAME TRAJECTORIES
        learn_fn = partial(
            learn_from_trajectories, advantages, returns_t, config, mask, trajectories
        )
        (final_params, final_adam_state), losses = jax.lax.scan(
            learn_fn, (params, adam_state), jnp.arange(0, config.num_epochs)
        )

        params = final_params
        adam_state = final_adam_state

    env.close()

    return params


def wait_for_space():
    print("\n" + "=" * 40)
    print("TRAINING COMPLETE")
    print("Press SPACE to start the visualization...")
    print("=" * 40)

    try:
        import tty, termios

        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setraw(sys.stdin.fileno())
            while True:
                char = sys.stdin.read(1)
                if char == " ":
                    break
                if char == "\r" or char == "\n":  # Also allow Enter
                    break
                if char == "\x03":  # Ctrl+C
                    raise KeyboardInterrupt
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    except (ImportError, Exception):
        # Fallback for environments where tty/termios aren't available
        input("Press Enter to continue...")


def play_and_display(key, params: Params, max_episode_length):
    env = gym.make(
        "LunarLander-v3",
        continuous=False,
        # gravity=-10.0,
        # enable_wind=True,
        # wind_power=15.0,
        # turbulence_power=1.5,
        render_mode="human",
    )

    tau = collect_trajectory(env, params, max_episode_length, key)
    total_reward = np.sum(tau.rewards[~tau.dones.astype(bool)])
    print(f"\nEpisode finished. Total Reward: {10 * total_reward:.2f}")
    env.close()


"""### Testing space"""

key = random.key(42)

# CONFIG
config = train_config(
    max_episode_length=1000,
    gamma=0.99,
    lam=0.95,
    clip_epsilon=0.2,
    learning_rate=0.005,
    entropy_loss_coef=0.01,
    batch_size=64,
    num_batches=100,
    num_epochs=8,
    adam_beta_1=0.9,
    adam_beta_2=0.999,
    adam_epsilon=1e-08,
)

# print("Training on " + jax.default_backend())

# key, subkey = random.split(key)
# # initial_params = init_params(subkey, 8, 4)
# initial_params = load_params_numpy("trained_parameters.npz")

# key, subkey = random.split(key)
# params = train(initial_params, config, subkey)

# # save parameters of the trained model
# save_params_numpy(params, "trained_parameters.npz")


params = load_params_numpy("trained_parameters.npz")

wait_for_space()

key, subkey = random.split(key)
play_and_display(subkey, params, config.max_episode_length)
