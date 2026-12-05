import random
import numpy as np
import matplotlib.pyplot as plt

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

# Use a smaller grid for Q-learning
GRID_SIZE = 10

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

def update_engine_on_grid(grid, old_x, old_y, new_x, new_y):
    if grid[old_x][old_y] == ENGINE:
        grid[old_x][old_y] = UNBURNED
    grid[new_x][new_y] = ENGINE

def extinguish_fire(grid, ex, ey):
    if grid[ex][ey] == BURNING:
        grid[ex][ey] = BURNED
        return True
    return False

# ============================
# VISUALIZATION
# ============================
def visualize(grid, step):
    rows = len(grid)
    cols = len(grid[0])

    color_map = {
        UNBURNED: [0.2, 0.8, 0.2],   # green
        BURNING:  [1.0, 0.2, 0.2],   # red
        BURNED:   [0.1, 0.1, 0.1],   # black
        ENGINE:   [0.2, 0.4, 1.0]    # blue
    }

    rgb_grid = np.zeros((rows, cols, 3))

    for i in range(rows):
        for j in range(cols):
            rgb_grid[i, j] = color_map[grid[i][j]]

    plt.imshow(rgb_grid)
    plt.title(f"Wildfire Q-learning Demo - Step {step}")
    plt.axis("off")
    plt.draw()
    plt.pause(0.1)

# ============================
# REWARD FUNCTION
# ============================
def compute_reward(old_grid, new_grid, old_pos, new_pos, fuel, extinguished):
    reward = 0

    # 1. Reward for extinguishing fire
    if extinguished:
        reward += 10

    # 2. Penalty for fire spreading
    old_burning = sum(row.count(BURNING) for row in old_grid)
    new_burning = sum(row.count(BURNING) for row in new_grid)
    reward -= 2 * max(0, new_burning - old_burning)

    # 3. Penalty for burned area
    old_burned = sum(row.count(BURNED) for row in old_grid)
    new_burned = sum(row.count(BURNED) for row in new_grid)
    reward -= 1 * max(0, new_burned - old_burned)

    # 4. Extra penalty for losing high-fuel cells
    rows = len(old_grid)
    cols = len(old_grid[0])
    for i in range(rows):
        for j in range(cols):
            if old_grid[i][j] != BURNED and new_grid[i][j] == BURNED:
                if fuel[i][j] == 3:
                    reward -= 3

    # 5. Small penalty per timestep
    reward -= 0.1

    # 6 & 7. Movement shaping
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
# RL ENVIRONMENT
# ============================
class WildfireEnv:
    def __init__(self, grid_size=GRID_SIZE):
        self.grid_size = grid_size
        self.max_steps = 200
        self.reset()

    def reset(self):
        self.steps = 0

        # Grid and fuel
        self.grid = [[UNBURNED for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        self.fuel = [[random.choice([1, 2, 3]) for _ in range(self.grid_size)]
                     for _ in range(self.grid_size)]

        # Wind
        self.wind_dx = 0
        self.wind_dy = 1

        # Start fire in center
        self.fire_x, self.fire_y = self.grid_size // 2, self.grid_size // 2
        self.grid[self.fire_x][self.fire_y] = BURNING

        # Engine at corner
        self.ex, self.ey = 0, 0
        self.grid[self.ex][self.ey] = ENGINE

        return self.get_state()

    def get_state(self):
        flat = []
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                flat.append(self.grid[i][j])
        flat.append(self.ex)
        flat.append(self.ey)
        return np.array(flat, dtype=np.float32)

    def get_simple_state(self):
        # engine position + nearest burning cell
        nearest = None
        best_dist = float('inf')

        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if self.grid[i][j] == BURNING:
                    d = abs(self.ex - i) + abs(self.ey - j)
                    if d < best_dist:
                        best_dist = d
                        nearest = (i, j)

        if nearest is None:
            return (self.ex, self.ey, -1, -1)

        fx, fy = nearest
        return (self.ex, self.ey, fx, fy)

    def step(self, action):
        old_grid = [row[:] for row in self.grid]
        old_pos = (self.ex, self.ey)

        extinguished = False
        if action == EXTINGUISH:
            extinguished = extinguish_fire(self.grid, self.ex, self.ey)
        else:
            new_x, new_y = move_engine(self.ex, self.ey, action, self.grid_size)
            update_engine_on_grid(self.grid, self.ex, self.ey, new_x, new_y)
            self.ex, self.ey = new_x, new_y

        # Spread fire
        self.grid = spread_fire(self.grid, self.fuel, self.wind_dx, self.wind_dy)

        new_grid = [row[:] for row in self.grid]
        new_pos = (self.ex, self.ey)

        reward = compute_reward(old_grid, new_grid, old_pos, new_pos, self.fuel, extinguished)

        self.steps += 1
        done = False

        # Done if no burning cells
        if all(cell != BURNING for row in self.grid for cell in row):
            done = True
        if self.steps >= self.max_steps:
            done = True

        return self.get_state(), reward, done, {}

# ============================
# Q-LEARNING TRAINING
# ============================
def train_q_learning(episodes=2000, alpha=0.1, gamma=0.95, epsilon=0.2):
    env = WildfireEnv(grid_size=GRID_SIZE)
    Q = {}

    for ep in range(episodes):
        env.reset()
        simple_state = env.get_simple_state()
        done = False
        total_reward = 0

        while not done:
            if simple_state not in Q:
                Q[simple_state] = np.zeros(NUM_ACTIONS)

            # epsilon-greedy
            if random.random() < epsilon:
                action = random.randint(0, NUM_ACTIONS - 1)
            else:
                action = int(np.argmax(Q[simple_state]))

            _, reward, done, _ = env.step(action)
            next_simple_state = env.get_simple_state()

            if next_simple_state not in Q:
                Q[next_simple_state] = np.zeros(NUM_ACTIONS)

            Q[simple_state][action] += alpha * (
                reward + gamma * np.max(Q[next_simple_state]) - Q[simple_state][action]
            )

            simple_state = next_simple_state
            total_reward += reward

        if ep % 100 == 0:
            print(f"Episode {ep}, total reward = {total_reward:.2f}")

    return Q

# ============================
# DEMO LEARNED POLICY
# ============================
def demo_policy(Q):
    env = WildfireEnv(grid_size=GRID_SIZE)
    env.reset()

    plt.figure(figsize=(5, 5))
    step = 0
    done = False

    while not done and step < 100:
        visualize(env.grid, step)
        simple_state = env.get_simple_state()

        if simple_state in Q:
            action = int(np.argmax(Q[simple_state]))
        else:
            action = random.randint(0, NUM_ACTIONS - 1)

        _, _, done, _ = env.step(action)
        step += 1

    plt.show()

if __name__ == "__main__":
    print("Training Q-learning agent...")
    Q = train_q_learning(episodes=1000)
    print("Demoing learned policy...")
    demo_policy(Q)
