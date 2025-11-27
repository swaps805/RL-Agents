import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

class PolicyNetwork(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_size=128):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, act_dim),
            nn.Softmax(dim=-1)
        )

    def forward(self, obs):
        return self.model(obs)

    def get_action(self, obs):
        obs = torch.as_tensor(obs, dtype=torch.float32)
        probs = self.forward(obs)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action)
    
class PolicyGradientAgent:
    def __init__(self, **kwargs):
        defaults = dict(
            env_name="CartPole-v1",
            hidden_size=128,
            lr=1e-3,
            gamma=0.99,
            batch_size=5,        # K trajectories per iteration
            iterations=100,      # number of policy updates
            reward_to_go=True,
            adv_normalization=True,
            render=False
        )
        defaults.update(kwargs)
        self.cfg = defaults

        # Environment
        self.env = gym.make(self.cfg["env_name"])
        obs_dim = self.env.observation_space.shape[0]
        act_dim = self.env.action_space.n

        # Policy
        self.policy = PolicyNetwork(obs_dim, act_dim, self.cfg["hidden_size"])
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.cfg["lr"])


    # Reward-to-go
    def compute_reward_to_go(self, rewards):
        rtg = np.zeros_like(rewards, dtype=np.float32)
        future_return = 0
        for t in reversed(range(len(rewards))):
            future_return = rewards[t] + self.cfg["gamma"] * future_return
            rtg[t] = future_return
        return rtg

    # Collect K trajectories
    def collect_batch(self):
        batch_obs, batch_acts, batch_log_probs, batch_returns = [], [], [], []
        trajectories = []
        batch_lens = []

        while len(trajectories) < self.cfg["batch_size"]:
            obs, _ = self.env.reset()
            done = False
            ep_obs, ep_acts, ep_rewards, ep_log_probs = [], [], [], []

            while not done:
                if self.cfg["render"]:
                    self.env.render()

                action, log_prob = self.policy.get_action(obs)
                next_obs, reward, done, truncated, _ = self.env.step(action)

                ep_obs.append(obs)
                ep_acts.append(action)
                ep_rewards.append(reward)
                ep_log_probs.append(log_prob)
                obs = next_obs
                done = done or truncated

            if self.cfg["reward_to_go"]:
                returns = self.compute_reward_to_go(ep_rewards)
            else:
                returns = np.array([sum(ep_rewards)] * len(ep_rewards), dtype=np.float32)

            batch_obs.extend(ep_obs)
            batch_acts.extend(ep_acts)
            batch_log_probs.extend(ep_log_probs)
            batch_returns.extend(returns)
            batch_lens.append(len(ep_rewards))
            trajectories.append(returns)


        # Compute advantages
        # Only subtract baseline if adv_normalization=True
        if self.cfg["adv_normalization"]:
            max_len = max(batch_lens)
            baseline = np.zeros(max_len)
            counts = np.zeros(max_len)
            for traj in trajectories:
                for t, ret in enumerate(traj):
                    baseline[t] += ret
                    counts[t] += 1
            baseline /= np.maximum(counts, 1e-8)

            # Advantage = G_t - b(t)
            advantages = []
            for traj in trajectories:
                adv = [traj[t] - baseline[t] for t in range(len(traj))]
                advantages.extend(adv)

            # Normalize
            batch_advantages = torch.as_tensor(np.array(advantages), dtype=torch.float32)
            batch_advantages = (batch_advantages - batch_advantages.mean()) / (batch_advantages.std() + 1e-8)
        else:
            batch_advantages = torch.as_tensor(np.array(batch_returns), dtype=torch.float32)

        batch_obs = torch.as_tensor(np.array(batch_obs), dtype=torch.float32)
        batch_acts = torch.as_tensor(np.array(batch_acts), dtype=torch.int64)
        batch_log_probs = torch.stack(batch_log_probs)

        return batch_obs, batch_acts, batch_log_probs, batch_advantages


    # Policy update
    def update_policy(self, log_probs, advantages):
        loss = -(log_probs * advantages).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()


    def evaluate_policy(self, num_episodes=5):
        returns = []
        for _ in range(num_episodes):
            obs, _ = self.env.reset()
            done = False
            total_reward = 0
            while not done:
                action, _ = self.policy.get_action(obs)
                obs, reward, done, truncated, _ = self.env.step(action)
                total_reward += reward
                done = done or truncated
            returns.append(total_reward)
        return np.mean(returns)


    # Training loop
    def train(self):
        avg_returns = []
        for it in range(self.cfg["iterations"]):  # iterations = number of policy updates
            obs, acts, log_probs, advantages = self.collect_batch()
            loss = self.update_policy(log_probs, advantages)

            # Evaluate policy
            avg_ret = self.evaluate_policy(num_episodes=20)
            avg_returns.append(avg_ret)
            print(f"[Iter {it+1}/{self.cfg['iterations']}] Loss: {loss:.3f} | Eval AvgReturn: {avg_ret:.2f} | RTG: {self.cfg['reward_to_go']} | AdvNorm: {self.cfg['adv_normalization']}")

        return avg_returns


    def plot_returns(self, returns, save_path=None):
        plt.figure(figsize=(8,5))
        plt.plot(returns)
        plt.xlabel("Iteration")
        plt.ylabel("Average Return")
        plt.title(f"{self.cfg['env_name']} | K={self.cfg['batch_size']} | Iterations={self.cfg['iterations']} | RewardToGo={self.cfg['reward_to_go']} | AdvNorm={self.cfg['adv_normalization']}")
        plt.grid(True)
        if save_path:
            plt.savefig(save_path)
        plt.show()
        
