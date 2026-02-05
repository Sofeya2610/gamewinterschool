import numpy as np
import gymnasium as gym
from gridworld_game import GridWorldEnv  # Імпорт вашої гри

env = GridWorldEnv()
n_states = 25
n_actions = 4
Q = np.zeros((n_states, n_actions))  # Q-таблиця
alpha, gamma, epsilon = 0.1, 0.99, 0.1

for episode in range(5000):
    state, _ = env.reset()
    done = False
    while not done:
        if np.random.rand() < epsilon:
            action = np.random.randint(n_actions)
        else:
            action = np.argmax(Q[state])
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        Q[state, action] += alpha * (reward + gamma * np.max(Q[next_state]) - Q[state, action])
        state = next_state

print("Q-таблиця навчена. Тест:")
state, _ = env.reset()
env.render_mode = 'human'
done = False
while not done:
    action = np.argmax(Q[state])
    state, reward, terminated, truncated, _ = env.step(action)
    done = terminated or truncated
    env.render()
env.close()
