import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
import glob
import json

from environment import GridWorldEnv
from agents import DQNAgent


def find_latest_model(base_dir: str = "results/training") -> str:
    """Find the latest trained model."""
    model_dirs = glob.glob(os.path.join(base_dir, "*"))
    if not model_dirs:
        raise FileNotFoundError(f"No trained models found in {base_dir}")

    latest_dir = max(model_dirs, key=os.path.getmtime)
    model_path = os.path.join(latest_dir, "model_final.pt")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No model found at {model_path}")

    return model_path, latest_dir


def load_agent_from_model(model_path: str, env) -> DQNAgent:
    """Load trained agent from model file."""
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n

    agent = DQNAgent(
        state_size=state_size,
        action_size=action_size
    )
    agent.load(model_path)
    agent.epsilon = 0.0  # No exploration during evaluation

    return agent


def evaluate_agent(
    model_path: str = None,
    n_episodes: int = 100,
    render: bool = False,
    save_dir: str = "results/evaluation"
):
    """
    Evaluate trained DQN agent.

    Args:
        model_path: Path to trained model (if None, finds latest)
        n_episodes: Number of evaluation episodes
        render: Whether to render episodes
        save_dir: Directory to save evaluation results
    """
    print("=" * 70)
    print("🎯 EVALUATING DQN AGENT")
    print("=" * 70)

    # Find model
    if model_path is None:
        model_path, training_dir = find_latest_model()
        print(f"Using latest model: {model_path}")
    else:
        training_dir = os.path.dirname(model_path)

    # Load training stats
    stats_path = os.path.join(training_dir, "training_stats.json")
    if os.path.exists(stats_path):
        with open(stats_path, 'r') as f:
            training_stats = json.load(f)
        config = training_stats.get('config', {})
        print(f"\nTraining Configuration:")
        print(f"  Grid size: {config.get('grid_size', 'N/A')}")
        print(f"  Obstacles: {config.get('n_obstacles', 'N/A')}")
        print(f"  Episodes trained: {config.get('episodes', 'N/A')}")
    else:
        config = {'grid_size': 5, 'n_obstacles': 3}

    # Create environment
    env = gym.make('GridWorld-v0',
                   grid_size=config.get('grid_size', 5),
                   n_obstacles=config.get('n_obstacles', 3),
                   render_mode='human' if render else None)

    # Load agent
    print("\n🤖 Loading agent...")
    agent = load_agent_from_model(model_path, env)

    # Evaluation metrics
    episode_rewards = []
    episode_lengths = []
    successes = []
    actions_taken = []

    print(f"\n🎮 Running {n_episodes} evaluation episodes...")
    print("-" * 70)

    for episode in range(n_episodes):
        state, _ = env.reset()
        done = False
        episode_reward = 0
        steps = 0
        episode_actions = []

        while not done:
            action = agent.select_action(state, training=False)
            episode_actions.append(action)
            state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            episode_reward += reward
            steps += 1

            if render:
                env.render()

        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)
        successes.append(1 if terminated else 0)
        actions_taken.extend(episode_actions)

        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            avg_length = np.mean(episode_lengths[-10:])
            success_rate = np.mean(successes[-10:])
            print(f"Episodes {episode - 9}-{episode + 1} | "
                  f"Avg Reward: {avg_reward:.2f} | "
                  f"Avg Length: {avg_length:.1f} | "
                  f"Success Rate: {success_rate:.2%}")

    env.close()

    # Calculate statistics
    print("\n" + "=" * 70)
    print("📊 EVALUATION RESULTS")
    print("=" * 70)
    print(f"Total Episodes: {n_episodes}")
    print(f"Average Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Average Steps: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")
    print(f"Success Rate: {np.mean(successes):.2%}")
    print(f"Best Episode Reward: {np.max(episode_rewards):.2f}")
    print(f"Worst Episode Reward: {np.min(episode_rewards):.2f}")
    print("=" * 70)

    # Save results
    os.makedirs(save_dir, exist_ok=True)
    eval_stats = {
        "model_path": model_path,
        "n_episodes": n_episodes,
        "avg_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "avg_length": float(np.mean(episode_lengths)),
        "std_length": float(np.std(episode_lengths)),
        "success_rate": float(np.mean(successes)),
        "best_reward": float(np.max(episode_rewards)),
        "worst_reward": float(np.min(episode_rewards))
    }

    eval_path = os.path.join(save_dir, "evaluation_results.json")
    with open(eval_path, 'w') as f:
        json.dump(eval_stats, f, indent=2)

    # Plot results
    plot_evaluation(episode_rewards, episode_lengths, successes,
                   actions_taken, save_dir)

    print(f"\n📁 Evaluation results saved to: {save_dir}")

    return eval_stats


def plot_evaluation(rewards, lengths, successes, actions, save_dir):
    """Plot evaluation metrics."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Rewards
    axes[0, 0].plot(rewards, 'b-', alpha=0.6)
    axes[0, 0].axhline(np.mean(rewards), color='r', linestyle='--',
                      label=f'Mean: {np.mean(rewards):.2f}')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Total Reward')
    axes[0, 0].set_title('Episode Rewards')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Episode lengths
    axes[0, 1].plot(lengths, 'g-', alpha=0.6)
    axes[0, 1].axhline(np.mean(lengths), color='r', linestyle='--',
                      label=f'Mean: {np.mean(lengths):.1f}')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Steps')
    axes[0, 1].set_title('Episode Lengths')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Success distribution
    success_counts = [sum(successes[:i+1]) for i in range(len(successes))]
    axes[1, 0].plot(success_counts, 'orange', linewidth=2)
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Cumulative Successes')
    axes[1, 0].set_title(f'Success Rate: {np.mean(successes):.2%}')
    axes[1, 0].grid(True, alpha=0.3)

    # Action distribution
    action_names = ['Up', 'Right', 'Down', 'Left']
    action_counts = [actions.count(i) for i in range(4)]
    axes[1, 1].bar(action_names, action_counts, color=['blue', 'green', 'red', 'orange'])
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].set_title('Action Distribution')
    axes[1, 1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'evaluation_results.png'), dpi=150)
    print(f"📈 Saved evaluation plot: {save_dir}/evaluation_results.png")
    plt.close()

    # Reward distribution histogram
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(rewards, bins=30, alpha=0.7, edgecolor='black')
    ax.axvline(np.mean(rewards), color='r', linestyle='--', linewidth=2,
              label=f'Mean: {np.mean(rewards):.2f}')
    ax.axvline(np.median(rewards), color='g', linestyle='--', linewidth=2,
              label=f'Median: {np.median(rewards):.2f}')
    ax.set_xlabel('Total Reward')
    ax.set_ylabel('Frequency')
    ax.set_title('Reward Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'reward_distribution.png'), dpi=150)
    print(f"📈 Saved reward distribution: {save_dir}/reward_distribution.png")
    plt.close()


def visualize_episode(model_path: str = None, save_dir: str = "results/evaluation"):
    """Visualize a single episode with the trained agent."""
    print("\n🎬 Visualizing single episode...")

    if model_path is None:
        model_path, training_dir = find_latest_model()
    else:
        training_dir = os.path.dirname(model_path)

    # Load config
    stats_path = os.path.join(training_dir, "training_stats.json")
    if os.path.exists(stats_path):
        with open(stats_path, 'r') as f:
            training_stats = json.load(f)
        config = training_stats.get('config', {})
    else:
        config = {'grid_size': 5, 'n_obstacles': 3}

    env = gym.make('GridWorld-v0',
                   grid_size=config.get('grid_size', 5),
                   n_obstacles=config.get('n_obstacles', 3))

    agent = load_agent_from_model(model_path, env)

    # Run episode
    state, _ = env.reset()
    done = False
    trajectory = []

    while not done:
        action = agent.select_action(state, training=False)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        trajectory.append({
            'position': info['agent_pos'].copy(),
            'action': action,
            'reward': reward
        })

        state = next_state

    # Visualize trajectory
    fig, ax = plt.subplots(figsize=(10, 10))

    # Create grid
    grid_size = config.get('grid_size', 5)
    grid = np.zeros((grid_size, grid_size))

    # Get obstacles from last state
    for i in range(grid_size):
        for j in range(grid_size):
            pos = np.array([i, j])
            if any(np.array_equal(pos, obs) for obs in env.unwrapped.obstacles):
                grid[i, j] = -1

    goal_pos = env.unwrapped.goal_pos
    grid[goal_pos[0], goal_pos[1]] = 2

    ax.imshow(grid, cmap='RdYlGn', vmin=-1, vmax=2, alpha=0.3)

    # Plot trajectory
    positions = [t['position'] for t in trajectory]
    y_coords = [p[0] for p in positions]
    x_coords = [p[1] for p in positions]

    ax.plot(x_coords, y_coords, 'b-', linewidth=2, alpha=0.6, label='Path')
    ax.plot(x_coords[0], y_coords[0], 'go', markersize=15, label='Start')
    ax.plot(x_coords[-1], y_coords[-1], 'r*', markersize=20, label='End')

    # Add action arrows
    action_arrows = {0: (0, -0.3), 1: (0.3, 0), 2: (0, 0.3), 3: (-0.3, 0)}
    for t in trajectory[::max(1, len(trajectory)//10)]:  # Show every nth arrow
        pos = t['position']
        action = t['action']
        dx, dy = action_arrows[action]
        ax.arrow(pos[1], pos[0], dx, dy, head_width=0.2, head_length=0.1,
                fc='blue', ec='blue', alpha=0.5)

    ax.set_title(f'Episode Trajectory\nSteps: {len(trajectory)} | '
                f'Total Reward: {sum(t["reward"] for t in trajectory):.2f}')
    ax.set_xticks(range(grid_size))
    ax.set_yticks(range(grid_size))
    ax.grid(True, color='black', linewidth=1)
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'episode_trajectory.png'), dpi=150)
    print(f"📈 Saved episode trajectory: {save_dir}/episode_trajectory.png")
    plt.close()

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DQN agent in GridWorld")
    parser.add_argument("--model", type=str, default=None,
                       help="Path to model file (default: use latest)")
    parser.add_argument("--episodes", type=int, default=100,
                       help="Number of evaluation episodes")
    parser.add_argument("--render", action="store_true",
                       help="Render episodes during evaluation")
    parser.add_argument("--visualize", action="store_true",
                       help="Visualize a single episode trajectory")

    args = parser.parse_args()

    # Run evaluation
    evaluate_agent(
        model_path=args.model,
        n_episodes=args.episodes,
        render=args.render
    )

    # Visualize episode if requested
    if args.visualize:
        visualize_episode(model_path=args.model)
