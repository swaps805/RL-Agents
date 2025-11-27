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

class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.array, zip(*batch))
        return state, action, reward, next_state, done
    def __len__(self):
        return len(self.buffer)

class MLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )
    def forward(self, x):
        return self.net(x)

class DQNAgent:
    def __init__(self, env_name="MountainCar-v0", lr=1e-3, gamma=0.99, replay_buffer_size=10000,
                 batch_size=64, epsilon_start=1.0, epsilon_end=0.05, 
                 epsilon_decay=0.9999, targetnn_freq=20, print_freq=10, eval_freq=100, save_folder=None):
        self.env_name = env_name
        self.env = gym.make(env_name)
        self.lr = lr
        self.gamma = gamma
        self.batch_size = batch_size
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.replay_buffer_size = replay_buffer_size
        self.batch_size = batch_size
        self.targetnn_freq = targetnn_freq
        self.print_freq = print_freq
        self.eval_freq = eval_freq
        self.save_folder = save_folder
        self.n_actions = self.env.action_space.n
        obs_dim = self.env.observation_space.shape[0]
        self.policy_net = MLP(obs_dim, self.n_actions)
        self.target_net = MLP(obs_dim, self.n_actions)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_net.to(self.device)
        self.target_net.to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.buffer = ReplayBuffer(self.replay_buffer_size)
        self.cnn_input = False

    def save(self):
        os.makedirs(self.save_folder, exist_ok=True)
        torch.save(self.policy_net.state_dict(), f"{self.save_folder}/policy_network.pth")
        print(f"Models saved: {self.save_folder}/policy_network.pth")

    def load(self):
        self.policy_net.load_state_dict(torch.load(f"{self.save_folder}/policy_network.pth", map_location=self.device))
        print(f"Models loaded: {self.save_folder}/policy_network.pth")

    def select_action(self, state):
        if random.random() < self.epsilon:
            return self.env.action_space.sample()
        else:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            with torch.no_grad():
                return self.policy_net(state_tensor).argmax().item()
    
    def optimize(self):
        if len(self.buffer) < self.batch_size:
            return
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        states = torch.FloatTensor(states).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        q_values = self.policy_net(states).gather(1, actions)
        with torch.no_grad():
            max_next = self.target_net(next_states).max(1)[0].unsqueeze(1)
            target = rewards + self.gamma * max_next * (1 - dones)
        loss = nn.MSELoss()(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def evaluate(self, eval_episodes=20):
        eval_env = gym.make(self.env_name)  
        total_rewards = []
        for _ in range(eval_episodes):
            obs, info = eval_env.reset()
            done = False
            ep_reward = 0
            while not done:
                with torch.no_grad():
                    state = torch.tensor(np.array([obs]), dtype=torch.float32, device=self.device)
                    q_values = self.policy_net(state)
                    action = q_values.argmax(dim=1).item()
                next_obs, reward, terminated, truncated, info = eval_env.step(action)
                done = terminated or truncated
                ep_reward += reward
                obs =  next_obs
            total_rewards.append(ep_reward)
        eval_env.close()
        avg_reward = np.mean(total_rewards)
        return avg_reward

    def train(self, episodes=200):
        rewards_list = []
        eval_rewards = []
        for ep in tqdm(range(episodes), desc="Episodes"):
            obs, info = self.env.reset()
            done = False
            ep_reward = 0
            while not done:
                action = self.select_action(obs)
                next_obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                ep_reward += reward
                next_obs_proc = next_obs
                self.buffer.push(obs, action, reward, next_obs_proc, done)
                obs = next_obs_proc
                self.optimize()
            if ep % self.targetnn_freq == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())
            if ep % self.eval_freq == 0:
                avg_eval = self.evaluate(eval_episodes=20)
                eval_rewards.append(avg_eval)
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
            rewards_list.append(ep_reward)
            if ep % self.print_freq == 0:
                print(f"Episode {ep}: Reward {ep_reward}, Epsilon {self.epsilon:.2f}")
        self.env.close()
        return eval_rewards

def plot_eval_rewards(eval_rewards, num_episodes, eval_freq, save_path=None):
    eval_points = np.arange(eval_freq, num_episodes + 1, eval_freq)
    plt.figure(figsize=(10, 6))
    plt.plot(eval_points, eval_rewards, label=f"Eval Reward (every {eval_freq} eps)", color="red", linewidth=2)
    plt.xlabel("Episode")
    plt.ylabel("Average Reward")
    plt.title("Evaluation Rewards Over Training")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print(f"Eval reward plot saved to {save_path}")
    else:
        plt.show()

def main():

    mountaincar_config = [{"replay_buffer_size": 2500, "save_folder": "mountaincar_2.5", "save_path": "mountaincar_2.5k.png"},
                          {"replay_buffer_size": 5000, "save_folder": "mountaincar_5k", "save_path": "mountaincar_5k.png"},
                          {"replay_buffer_size": 10000, "save_folder": "mountaincar_10k", "save_path": "mountaincar_10k.png"},
                          {"replay_buffer_size": 15000, "save_folder": "mountaincar_15k", "save_path": "mountaincar_15k.png"}]
    
    for cfg in mountaincar_config:
        num_episodes = 20000
        agent = DQNAgent(
            env_name="MountainCar-v0",
            lr=1e-3,
            gamma=0.99,
            replay_buffer_size=cfg["replay_buffer_size"],
            batch_size=64,
            epsilon_start=1.0,
            epsilon_end=0.005,
            epsilon_decay=0.995,
            targetnn_freq=20,
            print_freq=1000,
            eval_freq=100,
            save_folder=cfg["save_folder"]
        )
        eval_rewards = agent.train(episodes=num_episodes)
        agent.save()

        plot_eval_rewards(eval_rewards, num_episodes, agent.eval_freq, save_path=cfg["save_path"])


if __name__ == "__main__":
    main()





