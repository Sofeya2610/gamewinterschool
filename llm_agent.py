import gymnasium as gym
import requests
import json
from gridworld_game import GridWorldEnv  # Твоя гра

def get_llm_action(state, pos, grid_str):
    """
    Prompt engineering: Few-shot промпт для LLM.
    """
    prompt = f"""Ти RL-агент у GridWorld 5x5. Стан: позиція агента {pos}, сітка:
{grid_str}

Сітка: . - порожньо (маленька нагорода), X - перешкода (-1), G - мета (+1).
Дії: 0-Гора↑, 1-Права→, 2-Низ↓, 3-Ліво←.

Приклади:
- Близько до G без X: обери напрям до G.
- Перед X: обійди.
- Завжди максимізуй шанс досягти G.

Поточний стан: агент на {pos[0]},{pos[1]}.
Вибери дію (0,1,2,3):"""

    response = requests.post('http://localhost:11434/api/generate',
                             json={'model': 'llama3', 'prompt': prompt, 'stream': False})
    result = json.loads(response.text)['response']
    try:
        action = int(result.strip())
        return np.clip(action, 0, 3)
    except:
        return 0  # Fallback

env = GridWorldEnv(render_mode='human')
obs, _ = env.reset()

for episode in range(100):  # Тренування через самопокращення промптів
    total_reward = 0
    done = False
    while not done:
        grid_str = '\n'.join([' '.join(map(lambda x: 'G' if x==10 else 'X' if x==-1 else '.' for x in row)) for row in env.grid])
        action = get_llm_action(obs, env.agent_pos, grid_str)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        done = terminated or truncated
        env.render()
    print(f"Епізод {episode}: винагорода {total_reward}")
    obs, _ = env.reset()

env.close()
