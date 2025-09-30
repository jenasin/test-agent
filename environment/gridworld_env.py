import numpy as np
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
from typing import Optional, Tuple


class GridWorldEnv(gym.Env):
    """
    Gymnasium-compatible GridWorld environment for reinforcement learning.

    The agent starts at (0,0) and needs to reach the goal at (grid_size-1, grid_size-1).
    There are obstacles that give negative rewards.

    Observation space: Flattened grid with agent position, goal position, and obstacles
    Action space: Discrete(4) - 0: up, 1: right, 2: down, 3: left
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(
        self,
        grid_size: int = 5,
        n_obstacles: int = 3,
        render_mode: Optional[str] = None,
        max_steps: int = 100
    ):
        super().__init__()

        self.grid_size = grid_size
        self.n_obstacles = n_obstacles
        self.max_steps = max_steps
        self.render_mode = render_mode

        # Define action and observation space
        # Action space: 0=up, 1=right, 2=down, 3=left
        self.action_space = spaces.Discrete(4)

        # Observation space: flattened grid + agent position + goal position
        # Each cell can be: 0=empty, 1=agent, 2=goal, -1=obstacle
        self.observation_space = spaces.Box(
            low=-1,
            high=2,
            shape=(grid_size * grid_size + 4,),  # grid + agent_x + agent_y + goal_x + goal_y
            dtype=np.float32
        )

        # Rewards
        self.goal_reward = 100.0
        self.obstacle_penalty = -50.0
        self.step_penalty = -1.0

        # State variables
        self.agent_pos = None
        self.goal_pos = None
        self.obstacles = []
        self.current_step = 0

        # For rendering
        self.fig = None
        self.ax = None

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None
    ) -> Tuple[np.ndarray, dict]:
        """Reset environment to initial state."""
        super().reset(seed=seed)

        self.agent_pos = np.array([0, 0])
        self.goal_pos = np.array([self.grid_size - 1, self.grid_size - 1])
        self.current_step = 0

        # Generate random obstacles
        self.obstacles = []
        while len(self.obstacles) < self.n_obstacles:
            obs = np.array([
                self.np_random.integers(0, self.grid_size),
                self.np_random.integers(0, self.grid_size)
            ])
            # Don't place obstacles at start or goal
            if not (np.array_equal(obs, self.agent_pos) or
                   np.array_equal(obs, self.goal_pos)):
                self.obstacles.append(obs)

        observation = self._get_obs()
        info = self._get_info()

        return observation, info

    def _get_obs(self) -> np.ndarray:
        """Get current observation."""
        # Create grid representation
        grid = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)

        # Mark obstacles
        for obs in self.obstacles:
            grid[obs[0], obs[1]] = -1

        # Mark goal
        grid[self.goal_pos[0], self.goal_pos[1]] = 2

        # Mark agent
        grid[self.agent_pos[0], self.agent_pos[1]] = 1

        # Flatten grid and append positions
        flat_grid = grid.flatten()
        positions = np.array([
            self.agent_pos[0] / self.grid_size,
            self.agent_pos[1] / self.grid_size,
            self.goal_pos[0] / self.grid_size,
            self.goal_pos[1] / self.grid_size
        ], dtype=np.float32)

        return np.concatenate([flat_grid, positions])

    def _get_info(self) -> dict:
        """Get additional info."""
        distance_to_goal = np.linalg.norm(self.agent_pos - self.goal_pos)
        return {
            "distance_to_goal": distance_to_goal,
            "agent_pos": self.agent_pos.copy(),
            "goal_pos": self.goal_pos.copy(),
            "steps": self.current_step
        }

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Execute action in environment."""
        # Store old position
        old_pos = self.agent_pos.copy()

        # Execute action
        if action == 0:  # up
            self.agent_pos[0] = max(0, self.agent_pos[0] - 1)
        elif action == 1:  # right
            self.agent_pos[1] = min(self.grid_size - 1, self.agent_pos[1] + 1)
        elif action == 2:  # down
            self.agent_pos[0] = min(self.grid_size - 1, self.agent_pos[0] + 1)
        elif action == 3:  # left
            self.agent_pos[1] = max(0, self.agent_pos[1] - 1)

        self.current_step += 1

        # Calculate reward
        reward = self.step_penalty
        terminated = False
        truncated = False

        # Check if hit obstacle
        for obs in self.obstacles:
            if np.array_equal(self.agent_pos, obs):
                reward = self.obstacle_penalty
                self.agent_pos = old_pos  # Stay in place
                break

        # Check if reached goal
        if np.array_equal(self.agent_pos, self.goal_pos):
            reward = self.goal_reward
            terminated = True

        # Check if max steps reached
        if self.current_step >= self.max_steps:
            truncated = True

        observation = self._get_obs()
        info = self._get_info()

        return observation, reward, terminated, truncated, info

    def render(self):
        """Render the environment."""
        if self.render_mode is None:
            return

        # Create grid visualization
        grid = np.zeros((self.grid_size, self.grid_size))

        # Mark obstacles
        for obs in self.obstacles:
            grid[obs[0], obs[1]] = -1

        # Mark goal
        grid[self.goal_pos[0], self.goal_pos[1]] = 2

        # Mark agent
        grid[self.agent_pos[0], self.agent_pos[1]] = 1

        if self.render_mode == "human":
            if self.fig is None:
                plt.ion()
                self.fig, self.ax = plt.subplots(figsize=(6, 6))

            self.ax.clear()
            self.ax.imshow(grid, cmap='RdYlGn', vmin=-1, vmax=2)
            self.ax.set_title(f'GridWorld Environment (Step: {self.current_step})')
            self.ax.set_xticks(range(self.grid_size))
            self.ax.set_yticks(range(self.grid_size))
            self.ax.grid(True, color='black', linewidth=1)

            plt.pause(0.1)

        elif self.render_mode == "rgb_array":
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.imshow(grid, cmap='RdYlGn', vmin=-1, vmax=2)
            ax.set_title(f'GridWorld Environment (Step: {self.current_step})')
            ax.set_xticks(range(self.grid_size))
            ax.set_yticks(range(self.grid_size))
            ax.grid(True, color='black', linewidth=1)

            fig.canvas.draw()
            image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            plt.close(fig)
            return image

    def close(self):
        """Close rendering windows."""
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
            self.ax = None


# Register environment with Gymnasium
gym.register(
    id='GridWorld-v0',
    entry_point='environment.gridworld_env:GridWorldEnv',
    max_episode_steps=100,
)
