import random
import numpy as np
import matplotlib.pyplot as plt
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim

# ============================
# CONSTANTS
# ============================
UNBURNED = 0
BURNING = 1
BURNED = 2
ENGINE = 3

MOVE_UP = 0
MOVE_DOWN = 1
MOVE_LEFT = 2
MOVE_RIGHT = 3
STAY = 4
EXTINGUISH = 5

ACTIONS = [MOVE_UP, MOVE_DOWN, MOVE_LEFT, MOVE_RIGHT, STAY, EXTINGUISH]
NUM_ACTIONS = len(ACTIONS)

GRID_SIZE = 8
NUM_ENGINES = 3

# ============================
# TERRAIN GENERATION (Dry Forest, No SciPy)
# ============================

def smooth_noise(arr, passes=3):
    """Simple smoothing using neighbor averaging (no SciPy)."""
    for _ in range(passes):
        arr = (
            arr +
            np.roll(arr, 1, axis=0) +
            np.roll(arr, -1, axis=0) +
            np.roll(arr, 1, axis=1) +
            np.roll(arr, -1, axis=1)
        ) / 5.0
    return arr

def generate_dry_forest_background(grid_size):
    noise = np.random.rand(grid_size, grid_size)
    noise = smooth_noise(noise, passes=3)

    cmap = np.zeros((grid_size, grid_size, 3))

    for i in range(grid_size):
        for j in range(grid_size):
            v = noise[i, j]
            if v < 0.3:
                cmap[i, j] = [0.75, 0.65, 0.45]   # dry tan
            elif v < 0.6:
                cmap[i, j] = [0.55, 0.45, 0.30]   # brown brush
            else:
                cmap[i, j] = [0.35, 0.50, 0.25]   # sparse green

    return cmap

TERRAIN = generate_dry_forest_background(GRID_SIZE)

# ============================
# FIRE SPREAD
# ============================
def spread_fire(grid, base_p=0.25):
    rows = len(grid)
    cols = len(grid[0])
    new_grid = [row[:] for row in grid]
    for i in range(rows):
        for j in range(cols):
            if grid[i][j] == BURNING:
                for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                    ni, nj = i + di, j + dj
                    if 0 <= ni < rows and 0 <= nj < cols:
                        if grid[ni][nj] == UNBURNED and random.random() < base_p:
                            new_grid[ni][nj] = BURNING
                new_grid[i][j] = BURNED
    return new_grid

# ============================
# ENGINE HELPERS
# ============================
def move_engine(ex, ey, action, grid_size):
    if action == MOVE_UP:
        ex = max(0, ex - 1)
    elif action == MOVE_DOWN:
        ex = min(grid_size - 1, ex + 1)
    elif action == MOVE_LEFT:
        ey = max(0, ey - 1)
    elif action == MOVE_RIGHT:
        ey = min(grid_size - 1, ey + 1)
    return ex, ey

def update_engine_on_grid(grid, engines):
    for i in range(len(grid)):
        for j in range(len(grid[0])):
            if grid[i][j] == ENGINE:
                grid[i][j] = UNBURNED
    for ex, ey in engines:
        grid[ex][ey] = ENGINE

def extinguish_fire(grid, ex, ey):
    if grid[ex][ey] == BURNING:
        grid[ex][ey] = BURNED
        return True
    return False

def nearest_fire(grid, ex, ey):
    rows = len(grid)
    cols = len(grid[0])
    best = None
    best_d = float('inf')
    for i in range(rows):
        for j in range(cols):
            if grid[i][j] == BURNING:
                d = abs(ex - i) + abs(ey - j)
                if d < best_d:
                    best_d = d
                    best = (i, j)
    if best is None:
        return -1, -1
    return best

def local_obs(grid, ex, ey):
    fx, fy = nearest_fire(grid, ex, ey)
    return np.array([ex, ey, fx, fy], dtype=np.float32)

# ============================
# VISUALIZATION (Google Maps Style)
# ============================
def visualize(grid, engines, step):
    rows = len(grid)
    cols = len(grid[0])

    img = TERRAIN.copy()

    for i in range(rows):
        for j in range(cols):
            if grid[i][j] == BURNED:
                img[i, j] = [0.15, 0.15, 0.15]
            elif grid[i][j] == BURNING:
                img[i, j] = [1.0, 0.2, 0.1]

    for ex, ey in engines:
        img[ex, ey] = [0.2, 0.4, 1.0]

    plt.imshow(img)
    plt.title(f"Shared-Policy Multi-Agent DQN (Dry Forest Terrain) - Step {step}")
    plt.axis("off")
    plt.draw()
    plt.pause(0.1)

# ============================
# REWARD
# ============================
def compute_reward(old_grid, new_grid):
    reward = 0
    old_burning = sum(row.count(BURNING) for row in old_grid)
    new_burning = sum(row.count(BURNING) for row in new_grid)
    reward -= 2 * max(0, new_burning - old_burning)

    old_burned = sum(row.count(BURNED) for row in old_grid)
    new_burned = sum(row.count(BURNED) for row in new_grid)
    reward -= 1 * max(0, new_burned - old_burned)

    reward -= 0.1
    return reward

# ============================
# ENVIRONMENT
# ============================
class WildfireSharedMultiEnv:
    def __init__(self, grid_size=GRID_SIZE, num_engines=NUM_ENGINES):
        self.grid_size = grid_size
        self.num_engines = num_engines
        self.max_steps = 100
        self.reset()

    def reset(self):
        self.steps = 0
        self.grid = [[UNBURNED for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        cx = cy = self.grid_size // 2
        self.grid[cx][cy] = BURNING

        self.engines = [
            (0, 0),
            (0, self.grid_size - 1),
            (self.grid_size - 1, 0)
        ][:self.num_engines]

        update_engine_on_grid(self.grid, self.engines)
        return self.get_global_state()

    def get_global_state(self):
        flat = []
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                flat.append(self.grid[i][j])
        for ex, ey in self.engines:
            flat.append(ex)
            flat.append(ey)
        return np.array(flat, dtype=np.float32)

    def step(self, actions):
        old_grid = [row[:] for row in self.grid]

        new_engines = []
        for idx, (ex, ey) in enumerate(self.engines):
            a = actions[idx]
            if a == EXTINGUISH:
                extinguish_fire(self.grid, ex, ey)
                new_engines.append((ex, ey))
            else:
                nx, ny = move_engine(ex, ey, a, self.grid_size)
                new_engines.append((nx, ny))

        self.engines = new_engines
        update_engine_on_grid(self.grid, self.engines)

        self.grid = spread_fire(self.grid)
        new_grid = [row[:] for row in self.grid]

        reward = compute_reward(old_grid, new_grid)

        self.steps += 1
        done = False
        if all(cell != BURNING for row in self.grid for cell in row):
            done = True
        if self.steps >= self.max_steps:
            done = True

        return reward, done

# ============================
# DQN NETWORK
# ============================
class DQN(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        return self.net(x)

# ============================
# REPLAY BUFFER
# ============================
class ReplayBuffer:
    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=capacity)

    def push(self, s, a, r, ns, d):
        self.buffer.append((s, a, r, ns, d))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, ns, d = zip(*batch)
        return (
            torch.tensor(np.array(s), dtype=torch.float32),
            torch.tensor(a, dtype=torch.long),
            torch.tensor(r, dtype=torch.float32),
            torch.tensor(np.array(ns), dtype=torch.float32),
            torch.tensor(d, dtype=torch.float32),
        )

    def __len__(self):
        return len(self.buffer)

# ============================
# TRAINING
# ============================
def train_dqn(
    episodes=150,
    batch_size=64,
    gamma=0.99,
    lr=1e-3,
    epsilon_start=1.0,
    epsilon_end=0.05,
    epsilon_decay=400,
    target_update=30
):
    env = WildfireSharedMultiEnv(grid_size=GRID_SIZE, num_engines=NUM_ENGINES)
    obs_dim = 4
    action_dim = NUM_ACTIONS

    policy_net = DQN(obs_dim, action_dim)
    target_net = DQN(obs_dim, action_dim)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    buffer = ReplayBuffer()

    steps_done = 0

    def select_action(obs, eps):
        if random.random() < eps:
            return random.randint(0, action_dim - 1)
        else:
            with torch.no_grad():
                q = policy_net(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
                return int(q.argmax().item())

    for ep in range(episodes):
        env.reset()
        total_reward = 0
        done = False

        while not done:
            eps = epsilon_end + (epsilon_start - epsilon_end) * np.exp(-steps_done / epsilon_decay)
            steps_done += 1

            obs_list = []
            for ex, ey in env.engines:
                obs_list.append(local_obs(env.grid, ex, ey))

            actions = []
            for obs in obs_list:
                a = select_action(obs, eps)
                actions.append(a)

            reward, done = env.step(actions)

            next_obs_list = []
            for ex, ey in env.engines:
                next_obs_list.append(local_obs(env.grid, ex, ey))

            for obs, a, next_obs in zip(obs_list, actions, next_obs_list):
                buffer.push(obs, a, reward, next_obs, float(done))

            total_reward += reward

            if len(buffer) >= batch_size:
                s, a, r, ns, d = buffer.sample(batch_size)
                q_vals = policy_net(s).gather(1, a.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    next_q = target_net(ns).max(1)[0]
                    targets = r + gamma * next_q * (1 - d)
                loss = nn.MSELoss()(q_vals, targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        if ep % target_update == 0:
            target_net.load_state_dict(policy_net.state_dict())
        print(f"Episode {ep}, total reward = {total_reward:.2f}")

    return policy_net

# ============================
# DEMO
# ============================
def demo_policy(policy_net):
    env = WildfireSharedMultiEnv(grid_size=GRID_SIZE, num_engines=NUM_ENGINES)
    env.reset()

    plt.figure(figsize=(5, 5))
    done = False
    step = 0

    while not done and step < 80:
        visualize(env.grid, env.engines, step)

        actions = []
        for ex, ey in env.engines:
            obs = local_obs(env.grid, ex, ey)
            with torch.no_grad():
                q = policy_net(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
                a = int(q.argmax().item())
            actions.append(a)

        reward, done = env.step(actions)
        step += 1

    plt.show()

if __name__ == "__main__":
    print("Training shared-policy multi-agent DQN (3 engines)...")
    policy = train_dqn(episodes=150)
    print("Demoing shared-policy multi-agent policy...")
    demo_policy(policy)
