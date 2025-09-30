import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import argparse
from datetime import datetime
import json
import os

from environment import GridWorldEnv
from agents import DQNAgent


def train_dqn(
    episodes: int = 1000,
    max_steps: int = 100,
    grid_size: int = 5,
    n_obstacles: int = 3,
    learning_rate: float = 0.001,
    gamma: float = 0.99,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.01,
    epsilon_decay: float = 0.995,
    batch_size: int = 64,
    save_dir: str = "results/training",
    save_freq: int = 100,
    eval_freq: int = 50,
    name: str = None
):
    """
    Train DQN agent in GridWorld environment.

    Args:
        episodes: Number of training episodes
        max_steps: Maximum steps per episode
        grid_size: Size of the grid
        n_obstacles: Number of obstacles
        learning_rate: Learning rate for DQN
        gamma: Discount factor
        epsilon_start: Initial exploration rate
        epsilon_end: Minimum exploration rate
        epsilon_decay: Decay rate for epsilon
        batch_size: Batch size for training
        save_dir: Directory to save results
        save_freq: Frequency to save model
        eval_freq: Frequency to evaluate agent
        name: Custom name for this run
    """
    # Create save directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = name if name else f"dqn_{timestamp}"
    run_dir = os.path.join(save_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    print("=" * 70)
    print("🎮 TRAINING DQN AGENT IN GRIDWORLD")
    print("=" * 70)
    print(f"Run name: {run_name}")
    print(f"Grid size: {grid_size}x{grid_size}")
    print(f"Obstacles: {n_obstacles}")
    print(f"Episodes: {episodes}")
    print(f"Results directory: {run_dir}")
    print("=" * 70)

    # Create environment
    env = gym.make('GridWorld-v0',
                   grid_size=grid_size,
                   n_obstacles=n_obstacles,
                   max_steps=max_steps)

    # Create agent
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n

    agent = DQNAgent(
        state_size=state_size,
        action_size=action_size,
        learning_rate=learning_rate,
        gamma=gamma,
        epsilon_start=epsilon_start,
        epsilon_end=epsilon_end,
        epsilon_decay=epsilon_decay,
        batch_size=batch_size
    )

    # Training history
    episode_rewards = []
    episode_lengths = []
    episode_losses = []
    success_history = []
    eval_rewards = []

    print("\n🏋️  Starting training...")
    print("-" * 70)

    # Training loop
    for episode in tqdm(range(episodes), desc="Training Progress"):
        state, _ = env.reset()
        episode_reward = 0
        episode_loss = 0
        steps = 0
        done = False

        while not done and steps < max_steps:
            # Select and perform action
            action = agent.select_action(state, training=True)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Store transition
            agent.store_transition(state, action, reward, next_state, done)

            # Train agent
            loss = agent.train_step()
            episode_loss += loss

            # Update state
            state = next_state
            episode_reward += reward
            steps += 1

        # Decay epsilon
        agent.update_epsilon()

        # Record history
        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)
        episode_losses.append(episode_loss / max(steps, 1))
        success_history.append(1 if terminated else 0)

        # Evaluation
        if (episode + 1) % eval_freq == 0:
            eval_reward = evaluate_agent(env, agent, n_episodes=5)
            eval_rewards.append((episode + 1, eval_reward))

            avg_reward = np.mean(episode_rewards[-eval_freq:])
            avg_length = np.mean(episode_lengths[-eval_freq:])
            success_rate = np.mean(success_history[-eval_freq:])
            avg_loss = np.mean(episode_losses[-eval_freq:])

            tqdm.write(
                f"\n📊 Episode {episode + 1}/{episodes} | "
                f"Avg Reward: {avg_reward:.2f} | "
                f"Avg Length: {avg_length:.1f} | "
                f"Success Rate: {success_rate:.2%} | "
                f"Epsilon: {agent.epsilon:.3f} | "
                f"Loss: {avg_loss:.4f}"
            )

        # Save model
        if (episode + 1) % save_freq == 0:
            model_path = os.path.join(run_dir, f"model_episode_{episode + 1}.pt")
            agent.save(model_path)

    # Save final model
    final_model_path = os.path.join(run_dir, "model_final.pt")
    agent.save(final_model_path)

    print("\n" + "=" * 70)
    print("✅ Training completed!")
    print("=" * 70)

    # Save training statistics
    stats = {
        "config": {
            "episodes": episodes,
            "grid_size": grid_size,
            "n_obstacles": n_obstacles,
            "learning_rate": learning_rate,
            "gamma": gamma,
            "epsilon_start": epsilon_start,
            "epsilon_end": epsilon_end,
            "epsilon_decay": epsilon_decay,
            "batch_size": batch_size
        },
        "results": {
            "final_epsilon": agent.epsilon,
            "total_training_steps": agent.training_steps,
            "final_avg_reward": float(np.mean(episode_rewards[-100:])),
            "final_success_rate": float(np.mean(success_history[-100:])),
            "best_episode_reward": float(np.max(episode_rewards))
        }
    }

    stats_path = os.path.join(run_dir, "training_stats.json")
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)

    # Plot training progress
    plot_training(episode_rewards, episode_lengths, success_history,
                 episode_losses, eval_rewards, run_dir)

    print(f"\n📁 Results saved to: {run_dir}")
    print(f"   - Model: {final_model_path}")
    print(f"   - Stats: {stats_path}")
    print(f"   - Plots: {run_dir}/training_*.png")

    env.close()

    return agent, stats


def evaluate_agent(env, agent, n_episodes: int = 10) -> float:
    """Evaluate agent performance."""
    total_reward = 0

    for _ in range(n_episodes):
        state, _ = env.reset()
        done = False
        episode_reward = 0

        while not done:
            action = agent.select_action(state, training=False)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward

        total_reward += episode_reward

    return total_reward / n_episodes


def plot_training(rewards, lengths, successes, losses, eval_rewards, save_dir):
    """Plot training metrics."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Rewards
    axes[0, 0].plot(rewards, alpha=0.3, label='Episode Reward')
    window = min(50, len(rewards))
    if len(rewards) >= window:
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        axes[0, 0].plot(range(window-1, len(rewards)), moving_avg,
                       label=f'{window}-Episode MA', linewidth=2)
    if eval_rewards:
        episodes, eval_r = zip(*eval_rewards)
        axes[0, 0].plot(episodes, eval_r, 'ro-', label='Eval Reward', linewidth=2)
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].set_title('Training Rewards')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Episode lengths
    axes[0, 1].plot(lengths, alpha=0.3, label='Episode Length')
    if len(lengths) >= window:
        moving_avg = np.convolve(lengths, np.ones(window)/window, mode='valid')
        axes[0, 1].plot(range(window-1, len(lengths)), moving_avg,
                       label=f'{window}-Episode MA', linewidth=2)
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Steps')
    axes[0, 1].set_title('Episode Lengths')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Success rate
    if len(successes) >= window:
        success_rate = np.convolve(successes, np.ones(window)/window, mode='valid')
        axes[1, 0].plot(range(window-1, len(successes)), success_rate, linewidth=2)
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Success Rate')
    axes[1, 0].set_title(f'Success Rate ({window}-Episode MA)')
    axes[1, 0].set_ylim([0, 1.1])
    axes[1, 0].grid(True, alpha=0.3)

    # Loss
    axes[1, 1].plot(losses, alpha=0.5, label='Loss')
    if len(losses) >= window:
        moving_avg = np.convolve(losses, np.ones(window)/window, mode='valid')
        axes[1, 1].plot(range(window-1, len(losses)), moving_avg,
                       label=f'{window}-Episode MA', linewidth=2)
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].set_title('Training Loss')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_progress.png'), dpi=150)
    print(f"\n📈 Saved training plot: {save_dir}/training_progress.png")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DQN agent in GridWorld")
    parser.add_argument("--episodes", type=int, default=1000, help="Number of episodes")
    parser.add_argument("--grid-size", type=int, default=5, help="Grid size")
    parser.add_argument("--obstacles", type=int, default=3, help="Number of obstacles")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--name", type=str, default=None, help="Run name")

    args = parser.parse_args()

    train_dqn(
        episodes=args.episodes,
        grid_size=args.grid_size,
        n_obstacles=args.obstacles,
        learning_rate=args.lr,
        gamma=args.gamma,
        batch_size=args.batch_size,
        name=args.name
    )
