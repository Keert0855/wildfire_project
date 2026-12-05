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

GRID_SIZE = 10  # can increase later

# ============================
# FIRE / WIND HELPERS
# ============================
def wind_effect(i, j, ni, nj, wind_dx, wind_dy):
    spread_dx = ni - i
    spread_dy = nj - j
    dot = spread_dx * wind_dx + spread_dy * wind_dy

    if dot > 0:
        return 1.5
    elif dot < 0:
        return 0.5
    else:
        return 1.0

def spread_fire(grid, fuel, wind_dx, wind_dy, base_p=0.25):
    rows = len(grid)
    cols = len(grid[0])
    new_grid = [row[:] for row in grid]

    for i in range(rows):
        for j in range(cols):
            if grid[i][j] == BURNING:
                for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                    ni, nj = i + di, j + dj
                    if 0 <= ni < rows and 0 <= nj < cols:
                        if grid[ni][nj] == UNBURNED:
                            fuel_mult = 0.1 * fuel[ni][nj]
                            wind_mult = wind_effect(i, j, ni, nj, wind_dx, wind_dy)
                            p = (base_p + fuel_mult) * wind_mult
                            if random.random() < p:
                                new_grid[ni][nj] = BURNING
                new_grid[i][j] = BURNED

    return new_grid

# ============================
# ENGINE MOVEMENT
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
    # clear old engine positions
    for i in range(len(grid)):
        for j in range(len(grid[0])):
            if grid[i][j] == ENGINE:
                grid[i][j] = UNBURNED

    # place engines
    for ex, ey in engines:
        grid[ex][ey] = ENGINE

def extinguish_fire(grid, ex, ey):
    if grid[ex][ey] == BURNING:
        grid[ex][ey] = BURNED
        return True
    return False

# ============================
# GREEDY HELPER ENGINE
# ============================
def greedy_move_toward_fire(grid, ex, ey):
    best = None
    best_dist = float('inf')

    for i in range(len(grid)):
        for j in range(len(grid[0])):
            if grid[i][j] == BURNING:
                d = abs(ex - i) + abs(ey - j)
                if d < best_dist:
                    best_dist = d
                    best = (i, j)

    if best is None:
        return ex, ey

    fx, fy = best

    if fx < ex: ex -= 1
    elif fx > ex: ex += 1
    if fy < ey: ey -= 1
    elif fy > ey: ey += 1

    return ex, ey

# ============================
# VISUALIZATION
# ============================
def visualize(grid, engines, step):
    rows = len(grid)
    cols = len(grid[0])

    color_map = {
        UNBURNED: [0.2, 0.8, 0.2],
        BURNING:  [1.0, 0.2, 0.2],
        BURNED:   [0.1, 0.1, 0.1],
        ENGINE:   [0.2, 0.4, 1.0]
    }

    rgb_grid = np.zeros((rows, cols, 3))

    for i in range(rows):
        for j in range(cols):
            rgb_grid[i, j] = color_map[grid[i][j]]

    plt.imshow(rgb_grid)
    plt.title(f"Multi-Agent DQN Demo - Step {step}")
    plt.axis("off")
    plt.draw()
    plt.pause(0.1)

# ============================
# REWARD FUNCTION
# ============================
def compute_reward(old_grid, new_grid, old_pos, new_pos, fuel, extinguished):
    reward = 0

    if extinguished:
        reward += 10

    old_burning = sum(row.count(BURNING) for row in old_grid)
    new_burning = sum(row.count(BURNING) for row in new_grid)
    reward -= 2 * max(0, new_burning - old_burning)

    old_burned = sum(row.count(BURNED) for row in old_grid)
    new_burned = sum(row.count(BURNED) for row in new_grid)
    reward -= 1 * max(0, new_burned - old_burned)

    rows = len(old_grid)
    cols = len(old_grid[0])
    for i in range(rows):
        for j in range(cols):
            if old_grid[i][j] != BURNED and new_grid[i][j] == BURNED:
                if fuel[i][j] == 3:
                    reward -= 3

    reward -= 0.1

    def dist_to_fire(grid, pos):
        ex, ey = pos
        d = float('inf')
        for i in range(len(grid)):
            for j in range(len(grid[0])):
                if grid[i][j] == BURNING:
                    d = min(d, abs(ex - i) + abs(ey - j))
        return d

    old_dist = dist_to_fire(old_grid, old_pos)
    new_dist = dist_to_fire(new_grid, new_pos)

    if new_dist < old_dist:
        reward += 0.2
    elif new_dist > old_dist:
        reward -= 0.5

    return reward

# ============================
# MULTI-AGENT ENVIRONMENT
# ============================
class WildfireMultiEnv:
    def __init__(self, grid_size=GRID_SIZE):
        self.grid_size = grid_size
        self.max_steps = 200
        self.reset()

    def reset(self):
        self.steps = 0

        self.grid = [[UNBURNED for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        self.fuel = [[random.choice([1, 2, 3]) for _ in range(self.grid_size)]
                     for _ in range(self.grid_size)]

        self.wind_dx = 0
        self.wind_dy = 1

        cx = cy = self.grid_size // 2
        self.grid[cx][cy] = BURNING

        # RL engine + 2 helpers
        self.engines = [
            (0, 0),               # RL agent
            (0, self.grid_size-1),# helper 1
            (self.grid_size-1, 0) # helper 2
        ]

        update_engine_on_grid(self.grid, self.engines)

        return self.get_state()

    def get_state(self):
        flat = []
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                flat.append(self.grid[i][j])

        for ex, ey in self.engines:
            flat.append(ex)
            flat.append(ey)

        return np.array(flat, dtype=np.float32)

    def step(self, action):
        old_grid = [row[:] for row in self.grid]
        rl_old = self.engines[0]

        extinguished = False
        if action == EXTINGUISH:
            extinguished = extinguish_fire(self.grid, rl_old[0], rl_old[1])
        else:
            new_x, new_y = move_engine(rl_old[0], rl_old[1], action, self.grid_size)
            self.engines[0] = (new_x, new_y)

        # Greedy helpers
        for i in range(1, len(self.engines)):
            ex, ey = self.engines[i]
            new_ex, new_ey = greedy_move_toward_fire(self.grid, ex, ey)
            self.engines[i] = (new_ex, new_ey)

        update_engine_on_grid(self.grid, self.engines)

        self.grid = spread_fire(self.grid, self.fuel, self.wind_dx, self.wind_dy)

        new_grid = [row[:] for row in self.grid]
        rl_new = self.engines[0]

        reward = compute_reward(old_grid, new_grid, rl_old, rl_new, self.fuel, extinguished)

        self.steps += 1
        done = False

        if all(cell != BURNING for row in self.grid for cell in row):
            done = True
        if self.steps >= self.max_steps:
            done = True

        return self.get_state(), reward, done, {}

# ============================
# DQN NETWORK
# ============================
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim)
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
# DQN TRAINING
# ============================
def train_dqn(
    episodes=1200,
    batch_size=64,
    gamma=0.99,
    lr=1e-3,
    epsilon_start=1.0,
    epsilon_end=0.05,
    epsilon_decay=600,
    target_update=50
):
    env = WildfireMultiEnv(grid_size=GRID_SIZE)
    state_dim = env.get_state().shape[0]
    action_dim = NUM_ACTIONS

    policy_net = DQN(state_dim, action_dim)
    target_net = DQN(state_dim, action_dim)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    buffer = ReplayBuffer()

    steps_done = 0

    def select_action(state):
        nonlocal steps_done
        eps = epsilon_end + (epsilon_start - epsilon_end) * \
              np.exp(-steps_done / epsilon_decay)
        steps_done += 1

        if random.random() < eps:
            return random.randint(0, action_dim - 1)
        else:
            with torch.no_grad():
                q = policy_net(torch.tensor(state, dtype=torch.float32).unsqueeze(0))
                return int(q.argmax().item())

    for ep in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False

        while not done:
            action = select_action(state)
            next_state, reward, done, _ = env.step(action)

            buffer.push(state, action, reward, next_state, float(done))
            state = next_state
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

        if ep % 50 == 0:
            print(f"Episode {ep}, total reward = {total_reward:.2f}")

    return policy_net

# ============================
# DEMO
# ============================
def demo_policy(policy_net):
    env = WildfireMultiEnv(grid_size=GRID_SIZE)
    state = env.reset()

    plt.figure(figsize=(5, 5))
    done = False
    step = 0

    while not done and step < 150:
        visualize(env.grid, env.engines, step)

        with torch.no_grad():
            q = policy_net(torch.tensor(state, dtype=torch.float32).unsqueeze(0))
            action = int(q.argmax().item())

        next_state, reward, done, _ = env.step(action)
        state = next_state
        step += 1

    plt.show()

if __name__ == "__main__":
    print("Training multi-agent DQN...")
    policy = train_dqn(episodes=1200)
    print("Demoing learned multi-agent policy...")
    demo_policy(policy)
