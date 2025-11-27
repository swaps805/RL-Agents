import gymnasium as gym
import ale_py
import numpy as np
import random
from collections import deque
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import cv2
from tqdm import tqdm
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Replay Buffer
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done):
        self.buffer.append((s, a, r, s2, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s2, d = zip(*batch)
        s = torch.tensor(np.array(s), dtype=torch.uint8, device=device)
        s2 = torch.tensor(np.array(s2), dtype=torch.uint8, device=device)
        a = torch.tensor(a, dtype=torch.int64, device=device)
        r = torch.tensor(r, dtype=torch.float32, device=device)
        d = torch.tensor(d, dtype=torch.float32, device=device)
        return s, a, r, s2, d

    def __len__(self):
        return len(self.buffer)

# Q-Network
class ConvQNet(nn.Module):
    def __init__(self, n_actions, input_shape=(4, 84, 84)):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU()
        )
        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
            conv_out_size = self.conv(dummy).view(1, -1).shape[1]
        self.fc = nn.Sequential(
            nn.Linear(conv_out_size, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions)
        )

    def forward(self, x):
        x = x.float() / 255.0
        x = self.conv(x)
        return self.fc(x.view(x.size(0), -1))



class DQNAgent:
    def __init__(
        self,
        env_name="Pong-v0",
        lr=1e-4,
        batch_size=32,
        memory_size=50000,
        gamma=0.99,
        eps_start=1.0,
        eps_end=0.01,
        eps_decay=0.999,
        target_update=5000,
        max_frames=2_000_000,
        eval_interval=10_000,
        save_dir="checkpoints",
        plot_dir="plots",
        resume=False
    ):
        self.env = gym.make(env_name, render_mode=None)
        self.n_actions = self.env.action_space.n

        self.policy = ConvQNet(self.n_actions).to(device)
        self.target = ConvQNet(self.n_actions).to(device)
        self.target.load_state_dict(self.policy.state_dict())
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.buffer = ReplayBuffer(memory_size)

        self.gamma = gamma
        self.batch_size = batch_size
        self.eps = eps_start
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.target_update = target_update
        self.max_frames = max_frames
        self.eval_interval = eval_interval

        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(plot_dir, exist_ok=True)
        self.save_dir = save_dir
        self.plot_dir = plot_dir
        self.checkpoint_path = os.path.join(save_dir, "pong_dqn.pth")

        self.frame_idx = 0
        self.episode_rewards = []
        self.eval_rewards = []

        if resume and os.path.exists(self.checkpoint_path):
            self.load_checkpoint()

   
    def preprocess(self, frame):
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        frame = cv2.resize(frame, (84, 84), interpolation=cv2.INTER_AREA)
        return frame

    def stack_frames(self, stacked_frames, new_frame, is_new=False):
        if is_new or stacked_frames is None:
            stacked_frames = deque([new_frame] * 4, maxlen=4)
        else:
            stacked_frames.append(new_frame)
        return np.stack(stacked_frames, axis=0), stacked_frames

    # ---------- Evaluation ----------
    def evaluate(self, num_episodes=20, epsilon=0.05):
        total_reward = 0.0
        for _ in range(num_episodes):
            obs, _ = self.env.reset()
            state = self.preprocess(obs)
            state_stack, stacked_frames = self.stack_frames(None, state, True)
            done, ep_reward = False, 0
            while not done:
                if random.random() < epsilon:
                    action = self.env.action_space.sample()
                else:
                    with torch.no_grad():
                        s = torch.tensor(state_stack, dtype=torch.float32, device=device).unsqueeze(0)
                        q_vals = self.policy(s)
                        action = int(q_vals.argmax().item())
                next_obs, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                next_state = self.preprocess(next_obs)
                state_stack, stacked_frames = self.stack_frames(stacked_frames, next_state)
                ep_reward += reward
            total_reward += ep_reward
        return total_reward / num_episodes

    def train(self):
        obs, _ = self.env.reset()
        state = self.preprocess(obs)
        state_stack, stacked_frames = self.stack_frames(None, state, True)
        episode_reward = 0

        with tqdm(total=self.max_frames, desc="Training Progress") as pbar:
            while self.frame_idx < self.max_frames:
                self.frame_idx += 1

                # ε-greedy
                if random.random() < self.eps:
                    action = self.env.action_space.sample()
                else:
                    with torch.no_grad():
                        s = torch.tensor(state_stack, dtype=torch.float32, device=device).unsqueeze(0)
                        q_vals = self.policy(s)
                        action = int(q_vals.argmax().item())

                next_obs, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                next_state = self.preprocess(next_obs)
                next_stack, stacked_frames = self.stack_frames(stacked_frames, next_state)
                self.buffer.push(state_stack, action, reward, next_stack, done)
                state_stack = next_stack
                episode_reward += reward

   
                if len(self.buffer) >= self.batch_size:
                    self.update_network()

                
                if self.frame_idx % self.target_update == 0:
                    self.target.load_state_dict(self.policy.state_dict())

                
                if done:
                    self.episode_rewards.append(episode_reward)
                    obs, _ = self.env.reset()
                    state = self.preprocess(obs)
                    state_stack, stacked_frames = self.stack_frames(None, state, True)
                    episode_reward = 0
                    self.eps = max(self.eps_end, self.eps * self.eps_decay)

                
                if self.frame_idx % self.eval_interval == 0:
                    avg_r = self.evaluate()
                    self.eval_rewards.append((self.frame_idx, avg_r))
                    print(f"[Eval @ {self.frame_idx:>7,d} frames] Avg Reward (20 eps): {avg_r:.2f}")

                pbar.update(1)

        
        self.save_checkpoint()
        self.save_plot()
        self.env.close()


    
    def save_plot(self):
        frames, evals = zip(*self.eval_rewards)
        plt.figure(figsize=(8, 5))
        plt.plot(frames, evals, label="Evaluation Reward")
        plt.title("DQN Evaluation Performance on Pong")
        plt.xlabel("Frames")
        plt.ylabel("Average Reward (20 episodes)")
        plt.grid()
        plt.legend()
        path = os.path.join(self.plot_dir, "rewards_vs_frames.png")
        plt.savefig(path)
        plt.close()
        print(f"\nFinal plot saved at {path}")


    
    def update_network(self):
        s, a, r, s2, d = self.buffer.sample(self.batch_size)
        q = self.policy(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_next = self.target(s2).max(1)[0]
            target_q = r + self.gamma * q_next * (1 - d)
        loss = nn.MSELoss()(q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    
    def save_checkpoint(self):
        torch.save({
            "policy": self.policy.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "frame_idx": self.frame_idx,
            "eps": self.eps,
            "rewards": self.episode_rewards,
            "eval_rewards": self.eval_rewards
        }, self.checkpoint_path)
        print(f"\nModel saved at {self.checkpoint_path}")



if __name__ == "__main__":
    agent = DQNAgent(
        env_name="Pong-v0",   
        max_frames=2_000_000,
        eval_interval=10_000,
        memory_size=50_000,
        save_dir="pong",
        plot_dir="pong",
        resume=False
    )
    agent.train()
