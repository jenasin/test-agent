#!/usr/bin/env python3
"""
Quick demonstration script for GridWorld RL project.
Trains a DQN agent quickly and evaluates it.
"""

import gymnasium as gym
from environment import GridWorldEnv
from agents import DQNAgent
import numpy as np


def quick_demo():
    """Run a quick demo of training and evaluation."""
    print("=" * 70)
    print("🚀 GRIDWORLD RL - QUICK DEMO")
    print("=" * 70)
    print("\nThis demo will:")
    print("  1. Create a GridWorld environment")
    print("  2. Train a DQN agent for 100 episodes (quick)")
    print("  3. Evaluate the trained agent")
    print("  4. Show a visualization")
    print("-" * 70)

    # Create environment
    print("\n📦 Creating GridWorld environment (5x5 with 3 obstacles)...")
    env = gym.make('GridWorld-v0', grid_size=5, n_obstacles=3)

    # Create agent
    print("🤖 Initializing DQN agent...")
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n

    agent = DQNAgent(
        state_size=state_size,
        action_size=action_size,
        learning_rate=0.001,
        gamma=0.99,
        batch_size=32
    )

    # Quick training
    print("\n🏋️  Training agent (100 episodes)...")
    episodes = 100
    successes = 0

    for episode in range(episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        steps = 0

        while not done and steps < 100:
            action = agent.select_action(state, training=True)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.store_transition(state, action, reward, next_state, done)
            agent.train_step()

            state = next_state
            episode_reward += reward
            steps += 1

        agent.update_epsilon()

        if terminated:
            successes += 1

        if (episode + 1) % 20 == 0:
            print(f"  Episode {episode + 1}/{episodes} | "
                  f"Reward: {episode_reward:.1f} | "
                  f"Steps: {steps} | "
                  f"Epsilon: {agent.epsilon:.3f}")

    success_rate = successes / episodes
    print(f"\n✅ Training complete!")
    print(f"   Training success rate: {success_rate:.1%}")

    # Evaluation
    print("\n🎯 Evaluating agent (20 episodes)...")
    eval_rewards = []
    eval_successes = 0

    for episode in range(20):
        state, _ = env.reset()
        episode_reward = 0
        done = False

        while not done:
            action = agent.select_action(state, training=False)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward

        eval_rewards.append(episode_reward)
        if terminated:
            eval_successes += 1

    eval_success_rate = eval_successes / 20
    avg_reward = np.mean(eval_rewards)

    print(f"\n📊 Evaluation Results:")
    print(f"   Success rate: {eval_success_rate:.1%}")
    print(f"   Average reward: {avg_reward:.2f}")

    # Show one episode
    print("\n🎬 Running visualization episode...")
    env_visual = gym.make('GridWorld-v0', grid_size=5, n_obstacles=3,
                         render_mode='human')
    state, _ = env_visual.reset()
    done = False
    steps = 0
    total_reward = 0

    print("   Watch the agent navigate! (Green=agent, Red=obstacles, Yellow=goal)")

    while not done and steps < 50:
        action = agent.select_action(state, training=False)
        state, reward, terminated, truncated, info = env_visual.step(action)
        done = terminated or truncated
        total_reward += reward
        steps += 1
        env_visual.render()

    print(f"\n   Episode finished in {steps} steps with reward {total_reward:.1f}")
    if terminated:
        print("   ✅ Agent reached the goal!")
    else:
        print("   ❌ Agent did not reach the goal")

    env.close()
    env_visual.close()

    print("\n" + "=" * 70)
    print("✨ Demo complete!")
    print("=" * 70)
    print("\nNext steps:")
    print("  - Train longer: python run_training.py --episodes 1000")
    print("  - Evaluate: python run_evaluation.py")
    print("  - Visualize: python run_evaluation.py --visualize")
    print("=" * 70)


if __name__ == "__main__":
    quick_demo()
