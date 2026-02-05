import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
from pygame.locals import *
import sys
import math

# Ініціалізація Pygame
pygame.init()

class GridWorldEnv(gym.Env):
    """
    Просте GridWorld середовище для RL.
    Сітка 5x5: S - старт, G - мета (+1), X - перешкода (-1), порожньо -0.01.
    Дії: 0-Гора, 1-Права, 2-Низ, 3-Ліво.
    """
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 4}

    def __init__(self, render_mode=None):
        super(GridWorldEnv, self).__init__()
        self.size = 5  # 5x5 grid
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(4)  # 4 дії
        self.observation_space = spaces.Discrete(self.size * self.size)  # 25 станів

        # Сітка: 0-порожньо, -1-перешкода, 9-старт, 10-мета
        self.grid = np.array([
            [9, 0, 0, 0, 0],
            [0, -1, 0, -1, 0],
            [0, 0, 0, 0, 0],
            [0, -1, 0, -1, 0],
            [0, 0, 0, 0, 10]
        ])
        self.start_pos = np.array([0, 0])
        self.goal_pos = np.array([4, 4])
        self.agent_pos = self.start_pos.copy()

        assert self.render_mode is None or self.render_mode in self.metadata["render_modes"]

        self.cell_size = 100
        self.screen = None
        self.clock = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.agent_pos = self.start_pos.copy()
        return self._get_obs(), {}

    def _get_obs(self):
        return int(self.agent_pos[0] * self.size + self.agent_pos[1])

    def step(self, action):
        # Рух
        if action == 0:  # Гора
            self.agent_pos[0] = max(0, self.agent_pos[0] - 1)
        elif action == 1:  # Права
            self.agent_pos[1] = min(self.size - 1, self.agent_pos[1] + 1)
        elif action == 2:  # Низ
            self.agent_pos[0] = min(self.size - 1, self.agent_pos[0] + 1)
        elif action == 3:  # Ліво
            self.agent_pos[1] = max(0, self.agent_pos[1] - 1)

        # Нагорода
        cell = self.grid[self.agent_pos[0], self.agent_pos[1]]
        reward = 0.01 if cell == 0 else cell  # -0.01 порожньо, -1 X, +1 G
        terminated = (cell == 10)
        truncated = False
        return self._get_obs(), reward, terminated, truncated, {}

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()

        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((self.size * self.cell_size, self.size * self.cell_size))
        if self.clock is None:
            self.clock = pygame.time.Clock()

        self.surf = self._render_frame()
        self.screen.blit(self.surf, (0, 0))
        pygame.display.flip()
        self.clock.tick(self.metadata["render_fps"])

    def _render_frame(self):
        canvas = pygame.Surface((self.size * self.cell_size, self.size * self.cell_size))
        canvas.fill((255, 255, 255))  # Білий фон

        for row in range(self.size):
            for col in range(self.size):
                rect = pygame.Rect(col * self.cell_size, row * self.cell_size, self.cell_size, self.cell_size)
                cell = self.grid[row, col]
                if cell == 0:
                    pygame.draw.rect(canvas, (144, 238, 144), rect)  # Зелений
                elif cell == -1:
                    pygame.draw.rect(canvas, (139, 69, 19), rect)  # Коричневий X
                elif cell == 10:
                    pygame.draw.rect(canvas, (255, 215, 0), rect)  # Золотий G
                pygame.draw.rect(canvas, (0, 0, 0), rect, 2)  # Сітка

        # Агент
        agent_rect = pygame.Rect(
            self.agent_pos[1] * self.cell_size + 5,
            self.agent_pos[0] * self.cell_size + 5,
            self.cell_size - 10,
            self.cell_size - 10
        )
        pygame.draw.circle(canvas, (0, 0, 255), agent_rect.center, self.cell_size // 3)

        if self.render_mode == "human":
            pygame.event.pump()
            pygame.display.update()

        return canvas

    def close(self):
        if self.screen is not None:
            pygame.display.quit()
            pygame.quit()
            self.screen = None

# Тест гри
if __name__ == "__main__":
    env = GridWorldEnv(render_mode='human')
    obs, _ = env.reset()
    for _ in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, _ = env.step(action)
        env.render()
        if terminated or truncated:
            obs, _ = env.reset()
    env.close()
