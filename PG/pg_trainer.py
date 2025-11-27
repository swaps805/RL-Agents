import gymnasium as gym
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from pg_agent import PolicyGradientAgent



def main():
    # Cartpole-v0
    os.makedirs("Cartpole-v0", exist_ok=True)
    cartople_config = [{"reward_to_go": False, "adv_normalization": False, "img": "Cartpole-v0/img1.png"},
                       {"reward_to_go": True, "adv_normalization": False, "img": "Cartpole-v0/img2.png"},
                       {"reward_to_go": False, "adv_normalization": True, "img": "Cartpole-v0/img3.png"},
                       {"reward_to_go": True, "adv_normalization": True, "img": "Cartpole-v0/img4.png"}]

    for cfg in cartople_config:
        agent = PolicyGradientAgent(
            env_name="CartPole-v0",
            iterations=100,
            batch_size=100,
            reward_to_go=cfg["reward_to_go"],
            adv_normalization=cfg["adv_normalization"],
            lr=1e-3
        )
        returns = agent.train()
        agent.plot_returns(returns, save_path=cfg["img"])

    # LunarLander-v3
    os.makedirs("LunarLander-v3", exist_ok=True)
    lunarlander_config = [{"reward_to_go": False, "adv_normalization": False, "img": "LunarLander-v3/img1.png"},
                          {"reward_to_go": True, "adv_normalization": False, "img": "LunarLander-v3/img2.png"},
                          {"reward_to_go": False, "adv_normalization": True, "img": "LunarLander-v3/img3.png"},
                          {"reward_to_go": True, "adv_normalization": True, "img": "LunarLander-v3/img4.png"}]
    for cfg in lunarlander_config:
        agent = PolicyGradientAgent(
            env_name="LunarLander-v3",
            iterations=100,
            batch_size=100,
            reward_to_go=cfg["reward_to_go"],
            adv_normalization=cfg["adv_normalization"],
            lr=1e-3
        )
        returns = agent.train()
        agent.plot_returns(returns, save_path=cfg["img"])

    # Num Sample vary Cartpole-v0
    os.makedirs("num_samples", exist_ok=True)
    sample_sizes = [100, 500, 1000, 2000]
    for size in sample_sizes:
        agent = PolicyGradientAgent(
            env_name="CartPole-v0",
            iterations=100,
            batch_size=size,
            reward_to_go=True,
            adv_normalization=True,
            lr=1e-3
        )
        returns = agent.train()
        agent.plot_returns(returns, save_path=f"num_samples/cartpole_{size}.png")

if __name__ == "__main__":
    main()
