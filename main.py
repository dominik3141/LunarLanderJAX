import gymnasium as gym
import torch
from torch import Tensor
from torch.distributions import Categorical
import torch.nn as nn
import torch.nn.functional as F


def init_nested_list(dims):
    if len(dims) == 1:
        return [0] * dims[0]
    return [init_nested_list(dims[1:]) for _ in range(dims[0])]


def stack_nested_list(nested_list: list) -> Tensor:
    def find_first_tensor(data):
        """Recursively searches for the first Tensor to use as a prototype."""
        for item in data:
            if isinstance(item, torch.Tensor):
                return item
            if isinstance(item, list):
                result = find_first_tensor(item)
                if result is not None:
                    return result
        return None

    # 1. Auto-detect shape/device from the data itself
    proto = find_first_tensor(nested_list)
    if proto is None:
        # Edge case: All zeros (no data collected). Return scalar zero.
        return torch.tensor(nested_list)

    # 2. Recursive Stacker with auto-detected prototype
    def _stack_recursive(data):
        if isinstance(data[0], list):
            return torch.stack([_stack_recursive(sublist) for sublist in data])

        return torch.stack(
            [
                x if isinstance(x, torch.Tensor) else torch.zeros_like(proto)
                for x in data
            ]
        )

    return _stack_recursive(nested_list)


def collect_trajectories(policy, num_trajectories) -> Tensor:
    """
    We want to collect trajectories and return as seperate tensors:
    1. The observations
    2. The rewards
    3. The logits
    4. The mask
    """
    max_episode_length = 1000

    B, T = num_trajectories, max_episode_length
    observations = init_nested_list([B, T, 8])
    rewards = init_nested_list([B, T])
    logits = init_nested_list([B, T, 4])
    action_taken = init_nested_list([B, T])
    mask = init_nested_list([B, T])

    for k in range(num_trajectories):
        # Reset the environment to generate the first observation
        observation, _ = env.reset()
        for t in range(max_episode_length - 1):
            mask[k][t] = 1

            # this is where you would insert your policy
            logits_t = policy(torch.as_tensor(observation))
            logits[k][t] = logits_t

            # sample from logits
            action = Categorical(logits=logits_t).sample()
            action_taken[k][t] = action

            # step (transition) through the environment with the action
            # receiving the next observation, reward and if the episode has terminated or truncated
            observation, reward, terminated, truncated, _ = env.step(int(action))
            observations[k][t] = torch.as_tensor(observation)
            rewards[k][t] = reward

            # env.render()

            # if last iteration, truncate
            if t == max_episode_length - 2:
                truncated = True

            # If the episode has ended then we can reset to start a new episode
            if terminated or truncated:
                observation, _ = env.reset()
                observations[k][t + 1] = torch.as_tensor(observation)
                mask[k][t + 1] = 1
                break

    # stack the nested lists
    observations = stack_nested_list(observations)
    rewards = stack_nested_list(rewards)
    logits = stack_nested_list(logits)
    mask = stack_nested_list(mask)
    action_taken = stack_nested_list(action_taken)

    return observations, rewards, logits, mask, action_taken


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin1 = nn.Linear(8, 128)
        self.lin2 = nn.Linear(128, 128)
        self.lin3 = nn.Linear(128, 4)

    def forward(self, x):
        x = self.lin1(x)
        x = F.relu(x)
        x = self.lin2(x)
        x = F.relu(x)
        x = self.lin3(x)

        return x


def cumsum(rewards) -> Tensor:
    """
    Given a reward tensor like [0, 1, 2, 4],
    returns the accumulated reward after t, so [0, 1, 3, 7]
    """
    sdrawer = torch.flip(rewards, dims=[1])

    return torch.flip(torch.cumsum(sdrawer, dim=-1), dims=[1])


def reinforce_loss(observations, logits, rewards, mask, action_taken) -> Tensor:
    r"""
    Our loss shall depend only on the reward and the logits (with masking).
    Let D be the set of trajectories.
    loss = - 1/|D| * \sum_{\tau in D} \sum_{t \in \tau} \log( pi_\theta (s_t | a_t) ) R(s_{t+1})

    Let \tau in D.
    loss_\tau = - \sum_t \log( \pi_\theta (a_t | s_t) ) R_\tau
    """
    returns_after_t = cumsum(rewards)  # (B,T)

    action_taken_prob = F.log_softmax(logits, dim=-1).gather(
        -1, action_taken.unsqueeze(-1)
    )

    loss_tau = -action_taken_prob * returns_after_t.unsqueeze(-1) * mask.unsqueeze(-1)

    return loss_tau.sum() / mask.sum()


def just_play(policy):
    """
    Run the trained policy and render the environment at every step.
    """
    play_env = gym.make("LunarLander-v3", render_mode="human")
    policy.eval()
    with torch.no_grad():
        observation, _ = play_env.reset()
        terminated = truncated = False
        while not (terminated or truncated):
            play_env.render()
            logits = policy(torch.as_tensor(observation, dtype=torch.float32))
            action = int(Categorical(logits=logits).sample().item())
            observation, _, terminated, truncated, _ = play_env.step(action)
    play_env.close()


def save_checkpoint(policy, path="policy_checkpoint.pt"):
    """
    Persist the policy weights for later reuse.
    """
    torch.save(policy.state_dict(), path)


def load_checkpoint(policy, path="policy_checkpoint.pt"):
    """
    Load policy weights from disk into the provided policy instance.
    """
    state_dict = torch.load(path, map_location="cpu")
    policy.load_state_dict(state_dict)
    return policy


def learn():
    # some config
    num_epochs = 80
    batch_size = 512
    learning_rate = 0.01

    policy = Policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)

    for epoch in range(num_epochs):
        observations, rewards, logits, mask, action_taken = collect_trajectories(
            policy, batch_size
        )
        policy_loss = reinforce_loss(observations, logits, rewards, mask, action_taken)
        print(f"Policy loss {policy_loss}")
        optimizer.zero_grad()
        policy_loss.backward()
        optimizer.step()  # \theta_new = \theta = \alpha * \nabla_\theta (\mathscr{L})

    save_checkpoint(policy)
    return policy


# Initialise the environment
env = gym.make("LunarLander-v3")
policy = learn()
env.close()
plays = 10
for _ in range(plays):
    just_play(policy)
