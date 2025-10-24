import numpy as np
import random
import heapq
import rps.robotarium as robotarium
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle, Circle
from pprint import pprint
import numpy as _np
import csv

# 1) Imports for learning-based residual prediction
import torch
import torch.nn as nn
import torch.optim as optim

# BEFORE your loop (or right before you print):
np.set_printoptions(
    threshold=np.inf,    # show every element
    edgeitems=10,        # how many items at the start/end to show if threshold < size
    linewidth=200        # max characters per line before breaking
)

# -----------------------------
# Global Parameters and Map Setup
# -----------------------------
GRID_DOMAIN_X = (-1.6, 1.6)
GRID_DOMAIN_Y = (-1, 1)
NUM_ROBOTS = 5
DT = 0.1  # time step used across simulation / dynamics

# Obstacles for visualization (x, y, width, height)
obstacles = [
    (-0.8, 0.6, 0.2, 0.2),
    (0.8, 0.6, 0.2, 0.2),
    (0.8, -0.8, 0.2, 0.2),
    (-0.8, -0.8, 0.2, 0.2),
    (0.0, 0.6, 0.2, 0.2),
]

COMMUNICATION_THRESHOLD = 0.5
DwellTime_min = 5

CELLS_PER_METER_X = 5
CELLS_PER_METER_Y = 5

GRID_SIZE = (int((GRID_DOMAIN_Y[1] - GRID_DOMAIN_Y[0]) * CELLS_PER_METER_Y),
             int((GRID_DOMAIN_X[1] - GRID_DOMAIN_X[0]) * CELLS_PER_METER_X))
print(GRID_SIZE, "GRID_SIZE")

initial_positions = np.array([
    [-0.5, -0.9, 0],
    [ 0.9, -0.9, np.pi],
    [ 1.0,  0.9, np.pi],
    [-0.9,  0.9, 0],
    [ -0.9, -0.2, 0.0]
]).T

# Initialize Robotarium
r = robotarium.Robotarium(
    number_of_robots=NUM_ROBOTS,
    show_figure=True,
    initial_conditions=initial_positions
)

# -----------------------------
# Dynamic Target Class
# -----------------------------
class DynamicTarget:
    _next_id = 0
    def __init__(self, pos, vel=(0.0, 0.0), id=None):
        self.pos = np.array(pos, dtype=float)
        self.vel = np.array(vel, dtype=float)
        if id is None:
            self.id = DynamicTarget._next_id
            DynamicTarget._next_id += 1
        else:
            self.id = id

    def update(self, dt=DT):
        # Simple constant-velocity model with small Gaussian noise
        noise = np.random.randn(2) * 0.005
        self.pos = self.pos + self.vel * dt + noise
        # keep inside domain (reflective)
        self.pos[0] = np.clip(self.pos[0], GRID_DOMAIN_X[0] + 0.01, GRID_DOMAIN_X[1] - 0.01)
        self.pos[1] = np.clip(self.pos[1], GRID_DOMAIN_Y[0] + 0.01, GRID_DOMAIN_Y[1] - 0.01)

    def predict(self, dt_future):
        # simple linear prediction
        return self.pos + self.vel * dt_future

    def get_position(self):
        return tuple(self.pos)

    def __repr__(self):
        return f"DynamicTarget(id={self.id}, pos={self.pos}, vel={self.vel})"

# create dynamic targets with small velocities (customize as needed)
dynamic_targets = [
    DynamicTarget((0.1, 0.1), vel=(0.01, 0.005)),
    DynamicTarget((-0.1, 0.1), vel=(0.005, 0.01)),
    DynamicTarget((0.1, -0.1), vel=(-0.01, 0.005)),
    DynamicTarget((-0.1, -0.1), vel=(0.005, -0.01)),
]

# -----------------------------
# Utility Functions
# -----------------------------
def euclidean_distance(a, b):
    a_arr = np.array(a[:2]) if hasattr(a, '__len__') and len(a) >= 2 else np.array(a)
    b_arr = np.array(b[:2]) if hasattr(b, '__len__') and len(b) >= 2 else np.array(b)
    return np.linalg.norm(a_arr - b_arr)

def compute_adversarial_probability(position, dummy_zones=None):
    return 0.0

# -----------------------------
# Learning-Based Residual Prediction Code (unchanged)
# -----------------------------
class MoDeRNN(nn.Module):
    def __init__(self, state_dim=3, input_dim=2, map_patch_dim=25, hidden_size=64, num_layers=2):
        super(MoDeRNN, self).__init__()
        self.gru = nn.GRU(input_size=state_dim + input_dim + map_patch_dim,
                          hidden_size=hidden_size,
                          num_layers=num_layers,
                          batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, state_dim + 1)
        )

    def forward(self, x_u_patch_seq, h):
        out, h_next = self.gru(x_u_patch_seq, h)
        delta_and_p = self.fc(out[:, -1, :])
        delta = delta_and_p[:, :3]
        p_z = torch.sigmoid(delta_and_p[:, 3:])
        return delta.squeeze(0).detach().numpy(), p_z.item(), h_next

def nominal_dynamics(x, u):
    dt = DT
    return np.array([
        x[0] + u[0] * np.cos(x[2]) * dt,
        x[1] + u[0] * np.sin(x[2]) * dt,
        x[2] + u[1] * dt
    ])

# -----------------------------
# Extended Robot Class (minor keepers)
# -----------------------------
class Robot:
    def __init__(self, id, position, start, goal, device='cpu'):
        self.id = id
        self.position = np.array(position)
        self.communication_quality = random.uniform(0, 1)
        self.target = None   # will hold DynamicTarget instance or None
        self.current_layer = "search"
        self.partner = None
        self.selfDiscoveredTargets = set()
        self.start = np.array(start)
        self.goal = np.array(goal)
        self.initial_theta = position[2]
        self.mode_dwell = 0
        self.state_dim = 3
        self.input_dim = 2
        self.map_patch_dim = 5 * 5
        self.model = MoDeRNN(self.state_dim, self.input_dim, self.map_patch_dim).to(device)
        self.hidden = torch.zeros(2, 1, 64, device=device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-3)
        self.replay_buffer = []
        self.device = device
        self.status = 0
        self.local_map = SharedMap(GRID_SIZE)

    def discover_target(self, target_obj):
        # store by id (dynamic targets move)
        self.selfDiscoveredTargets.add(target_obj.id)

    def get_local_map_patch(self, shared_map, patch_size=5):
        i, j = shared_map.to_index(self.position[0], self.position[1])
        half = patch_size // 2
        patch = shared_map.exploration_map[
            max(i - half, 0):i + half + 1,
            max(j - half, 0):j + half + 1
        ]
        patch = np.pad(patch,
                       ((max(0, half - i), max(0, i + half + 1 - shared_map.grid_dimensions[0])),
                        (max(0, half - j), max(0, j + half + 1 - shared_map.grid_dimensions[1]))),
                       'constant', constant_values=0)
        return patch.flatten()

    def predict_residual(self, x, u, shared_map):
        patch = self.get_local_map_patch(shared_map)
        inp = np.hstack([x, u, patch])[None, None, :]
        inp_t = torch.from_numpy(inp).float().to(self.device)
        delta, p_z, h_next = self.model(inp_t, self.hidden)
        self.hidden = h_next.detach()
        return delta, p_z

    def store_transition(self, x, u, patch, x_next):
        self.replay_buffer.append((x, u, patch, x_next))
        if len(self.replay_buffer) > 1000:
            self.replay_buffer.pop(0)

    def update_model(self, batch_size=32, seq_len=5):
        if len(self.replay_buffer) < seq_len:
            return
        seq = self.replay_buffer[-seq_len:]
        xs, us, patches, x_nexts = zip(*seq)
        inp_seq = [np.hstack([x, u, patch]) for x, u, patch in zip(xs, us, patches)]
        inp_seq = np.stack(inp_seq)[None, :, :]
        target = np.array(x_nexts) - np.array(xs)
        target = torch.from_numpy(target).float().to(self.device)[None, :, :self.state_dim]
        inp_t = torch.from_numpy(inp_seq).float().to(self.device)
        self.optimizer.zero_grad()
        out, _ = self.model.gru(inp_t, self.hidden)
        preds = self.model.fc(out)
        pred_res = preds[:, :, :self.state_dim]
        loss = nn.MSELoss()(pred_res, target)
        loss.backward()
        self.optimizer.step()

# -----------------------------
# SharedMap Class (Revised to accept dynamic targets)
# -----------------------------
class SharedMap:
    def __init__(self, grid_dimensions):
        self.grid_dimensions = grid_dimensions
        self.obstacle_map = np.zeros(grid_dimensions)
        self.exploration_map = np.zeros(grid_dimensions)
        self.target_map = np.zeros(grid_dimensions)
        self.comm_map = np.zeros(grid_dimensions)

    def to_index(self, x, y):
        i = int((y - GRID_DOMAIN_Y[0]) * CELLS_PER_METER_Y)
        j = int((x - GRID_DOMAIN_X[0]) * CELLS_PER_METER_X)
        i = max(0, min(i, self.grid_dimensions[0] - 1))
        j = max(0, min(j, self.grid_dimensions[1] - 1))
        return i, j

    def update_obstacle_map(self, obstacles_list):
        self.obstacle_map.fill(0)
        for x, y, width, height in obstacles_list:
            xc = x + width / 2.0
            yc = y + height / 2.0
            i, j = self.to_index(xc, yc)
            self.obstacle_map[i, j] = 1

    def update_comm_map(self, robots, center_comm):
        self.comm_map.fill(0)
        num_rows = int((GRID_DOMAIN_Y[1] - GRID_DOMAIN_Y[0]) * CELLS_PER_METER_Y)
        num_cols = int((GRID_DOMAIN_X[1] - GRID_DOMAIN_X[0]) * CELLS_PER_METER_X)
        step_y = (GRID_DOMAIN_Y[1] - GRID_DOMAIN_Y[0]) / num_rows
        step_x = (GRID_DOMAIN_X[1] - GRID_DOMAIN_X[0]) / num_cols
        for i in range(num_rows):
            for j in range(num_cols):
                x = GRID_DOMAIN_X[0] + (j + 0.5) * step_x
                y = GRID_DOMAIN_Y[0] + (i + 0.5) * step_y
                self.comm_map[i, j] = 0
                if compute_communication_quality([x, y], center_comm) < COMMUNICATION_THRESHOLD:
                    self.comm_map[i, j] = 1

    def update_target_map(self, GRID_DOMAIN_X, GRID_DOMAIN_Y, CELLS_PER_METER_X, CELLS_PER_METER_Y, target_list, sigma=0.01, threshold=0.1):
        # target_list: iterable of DynamicTarget instances or (x,y) tuples
        num_rows = int((GRID_DOMAIN_Y[1] - GRID_DOMAIN_Y[0]) * CELLS_PER_METER_Y)
        num_cols = int((GRID_DOMAIN_X[1] - GRID_DOMAIN_X[0]) * CELLS_PER_METER_X)
        step_y = (GRID_DOMAIN_Y[1] - GRID_DOMAIN_Y[0]) / num_rows
        step_x = (GRID_DOMAIN_X[1] - GRID_DOMAIN_X[0]) / num_cols
        gauss_target_map = np.zeros((num_rows, num_cols), dtype=int)
        for i in range(num_rows):
            for j in range(num_cols):
                x = GRID_DOMAIN_X[0] + (j + 0.5) * step_x
                y = GRID_DOMAIN_Y[0] + (i + 0.5) * step_y
                value = 0.0
                for t in target_list:
                    if hasattr(t, "get_position"):
                        x_t, y_t = t.get_position()
                    else:
                        x_t, y_t = t
                    d2 = (x - x_t) ** 2 + (y - y_t) ** 2
                    value += np.exp(-d2 / (2 * sigma ** 2))
                if value >= threshold:
                    gauss_target_map[i, j] = 1
                else:
                    gauss_target_map[i, j] = 0
        return np.flipud(gauss_target_map)

    def update_exploration_map(self, robots, comm_threshold):
        self.exploration_map.fill(0)
        for robot in robots:
            pos = robot.position
            x = pos[0]
            y = pos[1]
            i = int((y - GRID_DOMAIN_Y[0]) * CELLS_PER_METER_Y)
            j = int((x - GRID_DOMAIN_X[0]) * CELLS_PER_METER_X)
            if robot.communication_quality >= comm_threshold:
                if 0 <= i < self.exploration_map.shape[0] and 0 <= j < self.exploration_map.shape[1]:
                    self.exploration_map[i, j] = 1
        self.exploration_map = np.flipud(self.exploration_map)

# -----------------------------
# ACC-HDMPC–inspired Functions (unchanged except small type handling)
# -----------------------------
def is_obstacle(position, obstacles_list):
    x, y = position[:2]
    for obs in obstacles_list:
        obs_x, obs_y, obs_width, obs_height = obs
        if obs_x <= x <= obs_x + obs_width and obs_y <= y <= obs_y + obs_height:
            return True
    return False

def adaptive_communication(robots, center_comm, shared_map, comm_threshold):
    for robot in robots:
        robot.communication_quality = compute_communication_quality(robot.position[:2], center_comm)
        if (robot.communication_quality < comm_threshold):
            robot.current_layer = "prediction"
            robot.partner = None
            robot.mode_dwell = 0
        else:
            robot.current_layer = "search"
            robot.partner = select_best_partner(robot, robots, build_communication_matrix(robots, center_comm))
            robot.mode_dwell = 0

def calculate_search_profit(robot, path):
    if not path or len(path) < 2:
        return -np.inf
    path_length = sum(euclidean_distance(path[i], path[i+1]) for i in range(len(path)-1))
    turning_penalty = 0.0
    for i in range(1, len(path)-1):
        v1 = np.array(path[i]) - np.array(path[i-1])
        v2 = np.array(path[i+1]) - np.array(path[i])
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 > 1e-6 and norm2 > 1e-6:
            cos_angle = np.clip(np.dot(v1, v2) / (norm1 * norm2), -1, 1)
            angle = np.arccos(cos_angle)
            turning_penalty += angle
    neighbor_penalty = 1
    ω1, ω2, ω3 = 10, 1.0, 1.0
    profit = ω1 * path_length - ω2 * turning_penalty - ω3 * neighbor_penalty
    return profit

def compute_communication_quality(pos, center_comm, max_quality=1.0, min_quality=0.1):
    distance = np.linalg.norm(np.array(pos) - np.array(center_comm))
    max_radius = 0.4
    return min_quality + (max_quality - min_quality) * (1 - np.exp(-1 * distance / max_radius))

def is_in_communication_range(robot_i, robot_j, max_comm_range=5.0):
    return np.linalg.norm(robot_i.position - robot_j.position) <= max_comm_range

def build_communication_matrix(robots, center_comm, max_comm_range=5.0):
    num_robots = len(robots)
    communication_matrix = np.zeros((num_robots, num_robots))
    for i, robot_i in enumerate(robots):
        for j, robot_j in enumerate(robots):
            if i != j and is_in_communication_range(robot_i, robot_j, max_comm_range):
                communication_matrix[i, j] = compute_communication_quality(robot_i.position[:2], center_comm)
    return communication_matrix

def virtual_force_avoidance(robot, obstacles, repulsive_strength=1.0):
    force = np.array([0.0, 0.0])
    for obs in obstacles:
        obs_x, obs_y, obs_width, obs_height = obs
        distance = np.linalg.norm(robot.position[:2] - np.array([obs_x, obs_y]))
        if distance < 0.1:
            direction = robot.position[:2] - np.array([obs_x, obs_y])
            force += repulsive_strength * direction / (distance**2 + 1e-6)
    return force

def select_best_partner(robot, robots, communication_matrix, threshold=0.1):
    best_partner = None
    best_score = threshold
    for j, other_robot in enumerate(robots):
        if robot.id != other_robot.id:
            score = communication_matrix[robot.id, other_robot.id]
            if score > best_score:
                best_score = score
                best_partner = other_robot
    return best_partner

# -----------------------------
# Local MPC Prediction Using Learned Residuals (updated for dynamic targets)
# -----------------------------
def compute_reward(traj, other_positions_traj, shared_map,
                   target_obj, w_cov, w_track, w_head, d_min, obstacles, w_coll, horizon_steps=5):
    visited = set()
    cover_gain = 0
    for x_state in traj:
        i, j = shared_map.to_index(x_state[0], x_state[1])
        i = np.clip(i, 0, shared_map.grid_dimensions[0] - 1)
        j = np.clip(j, 0, shared_map.grid_dimensions[1] - 1)
        if shared_map.exploration_map[i, j] == 0 and (i, j) not in visited:
            cover_gain += 1
            visited.add((i, j))

    final_pos = np.array(traj[-1][:2])
    # if dynamic target, use predicted future position for tracking cost (predict to horizon)
    if hasattr(target_obj, "predict"):
        target_pred = np.array(target_obj.predict((horizon_steps - 1) * DT))
    elif hasattr(target_obj, "get_position"):
        target_pred = np.array(target_obj.get_position())
    else:
        target_pred = np.array(target_obj)
    track_cost = np.linalg.norm(final_pos - target_pred)

    heading_cost = 0.0
    for x_state in traj:
        theta = x_state[2]
        vec = target_pred - x_state[:2]
        theta_des = np.arctan2(vec[1], vec[0])
        err = np.abs(np.arctan2(np.sin(theta - theta_des), np.cos(theta - theta_des)))
        heading_cost += err

    coll_cost = 0.0
    for step, x_state in enumerate(traj):
        pos = x_state[:2]
        for other_pos in other_positions_traj[step]:
            d = np.linalg.norm(pos - other_pos)
            if d < d_min:
                coll_cost += (d_min - d)**2
        for obs in obstacles:
            ox, oy, w, h = obs
            dx = max(ox - pos[0], 0, pos[0] - (ox + w))
            dy = max(oy - pos[1], 0, pos[1] - (oy + h))
            d_obs = np.hypot(dx, dy)
            if d_obs < d_min:
                coll_cost += (d_min - d_obs)**2

    reward = -(w_cov * cover_gain) - (w_track * track_cost) + (w_head * heading_cost) + (w_coll * coll_cost)
    return reward, w_cov * cover_gain, w_track * track_cost, w_head * heading_cost, w_coll * coll_cost

def local_mpc_control(robot, robots, shared_map,
                      horizon=5, num_samples=50,
                      w_cov=1.0, w_track=0.1, w_head=0.1, w_coll=0.5,
                      d_min=0.1, obstacles=None,
                      use_residual=True):
    if obstacles is None:
        raise ValueError("Obstacles list must be provided for collision avoidance")

    best_u0 = np.zeros(2)
    best_J = -np.inf

    other_init = [r.position.copy() for r in robots if r.id != robot.id]

    best_J_coverage = 0.0
    best_J_tracking = 0.0
    best_J_heading = 0.0
    best_J_collsion = 0.0

    for _ in range(num_samples):
        u_seq = []
        for _ in range(horizon):
            v = abs(np.random.randn())
            omega = np.random.randn()
            u_seq.append(np.array([v, omega]))

        x_pred = robot.position.copy()
        traj = [x_pred.copy()]
        for u in u_seq:
            x_nom = nominal_dynamics(x_pred, u)
            if use_residual:
                delta, _ = robot.predict_residual(x_pred, u, shared_map)
                # delta is residual for full state; apply as correction to nominal
                x_next =  nominal_dynamics(x_pred, 0*u)
            else:
                x_next = x_nom
            traj.append(x_next.copy())
            x_pred = x_next

        # other robots trajectory (assumed static over the short horizon)
        others_traj = [[pos[:2] for pos in other_init] for _ in range(horizon + 1)]

        J_total, J_coverage, J_tracking, J_heading, J_collsion = compute_reward(
            traj, others_traj, shared_map,
            robot.target, w_cov, w_track, w_head,
            d_min, obstacles, w_coll, horizon_steps=horizon)

        if J_total > best_J:
            best_J = J_total
            best_u0 = u_seq[0]
            best_J_coverage = J_coverage
            best_J_tracking = J_tracking
            best_J_heading = J_heading
            best_J_collsion = J_collsion

    if best_J == -np.inf and robot.target is not None:
        Δ = np.array(robot.target.get_position()) - robot.position[:2] if hasattr(robot.target, "get_position") else np.array(robot.target) - robot.position[:2]
        θ_to = np.arctan2(Δ[1], Δ[0])
        u_fallback = np.array([0.2, 2.0 * (θ_to - robot.position[2])])
        return u_fallback, -1e6, 0.0, 0.0, 0.0, 0.0

    return best_u0, best_J, best_J_coverage, best_J_tracking, best_J_heading, best_J_collsion

# -----------------------------
# Plotting Function (updated for dynamic targets)
# -----------------------------
def plot_scene(poses, dynamic_targets, obstacles, shared_map=None):
    """
    Robust per-frame plotting for Robotarium scene:
      - removes dynamic artists from previous frame
      - redraws grid, comm zone, dynamic targets (with velocity arrows), obstacles
      - draws legend only once
    Args:
      poses: robot poses returned by r.get_poses() (not used for robot markers here)
      dynamic_targets: list of DynamicTarget instances or (x,y) tuples
      obstacles: list of (x,y,width,height)
      shared_map: optional SharedMap (not required by this plot function)
    """
    # --- initialize storage on the Robotarium object if missing ---
    if not hasattr(r, 'scene_artists'):
        r.scene_artists = []          # artists to remove next frame
    if not hasattr(r, 'legend_drawn'):
        r.legend_drawn = False

    # --- remove previous dynamic artists ---
    for art in list(r.scene_artists):
        try:
            art.remove()
        except Exception:
            # ignore removal errors (artist may be gone)
            pass
    r.scene_artists = []

    # --- base axes settings (kept each frame) ---
    r.axes.set_xlim(-2, 2)
    r.axes.set_ylim(-2, 2)
    r.axes.set_title('Robot Path with Waypoints (dynamic targets)')
    r.axes.set_xlabel('X Coordinate')
    r.axes.set_ylabel('Y Coordinate')

    # draw faint cross-lines and store them (so they're removed next frame)
    hline = r.axes.axhline(0, color='black', linewidth=0.1, ls='--')
    vline = r.axes.axvline(0, color='black', linewidth=0.1, ls='--')
    r.scene_artists.extend([hline, vline])

    # --- lightweight grid cells (draw & store for removal) ---
    grid_size_width = 10
    grid_size_height = 16
    cell_width = 0.2
    for i in range(grid_size_height):
        for j in range(grid_size_width):
            x_offset = -1.6 + i * cell_width
            y_offset = -1 + j * cell_width
            rect = Rectangle((x_offset, y_offset), cell_width, cell_width,
                             linewidth=0.5, edgecolor='gray', facecolor='lightgray', alpha=0.01)
            r.axes.add_patch(rect)
            r.scene_artists.append(rect)

    # --- communication danger-zone concentric circles (store artists) ---
        # Draw grid cells (for illustrative purposes)
    grid_size_width = 10
    grid_size_height = 16
    cell_width = 0.2
    for i in range(grid_size_height):
        for j in range(grid_size_width):
            x_offset = -1.6 + i * cell_width
            y_offset = -1 + j * cell_width
            rect = Rectangle((x_offset, y_offset), cell_width, cell_width,
                             linewidth=0.5, edgecolor='gray', facecolor='lightgray', alpha=0.01)
            r.axes.add_patch(rect)
    
    # Draw Communication Danger Zone (hierarchical strategy visualization)
    center_comm = np.array([0.0, 0.0])
    communication_colors = ['#66B3FF', '#99CCFF', '#CCE5FF', '#E6F0FF', '#B3D9FF']
    for i in range(5, 0, -1):
        radius =  0.4 * (i / 5)
        circle = plt.Circle(center_comm, radius, color=communication_colors[i - 1],
                            alpha=0.01, edgecolor='black', linewidth=0.1)
        r.axes.add_patch(circle)
    r.axes.text(center_comm[0], center_comm[1] + 0.5 * 0.6, 'Communication Danger Zone',
                fontsize=10, ha='center', color='red')
    for i in range(5, 0, -1):
        radius = 0.4 * (i / 5)
        circle = plt.Circle(center_comm, radius, color=communication_colors[i - 1],
                            alpha=0.01, edgecolor='black', linewidth=0.1)
        r.axes.add_patch(circle)
        r.scene_artists.append(circle)
    comm_text = r.axes.text(center_comm[0], center_comm[1] + 0.5 * 0.6, 'Communication Danger Zone',
                fontsize=10, ha='center', color='red')
    r.scene_artists.append(comm_text)

    # --- draw dynamic targets (circle + velocity arrow + id text) ---
    for t in dynamic_targets:
        # support either object with get_position() or a plain (x,y) tuple
        if hasattr(t, "get_position"):
            pos = t.get_position()
            vel = getattr(t, "vel", (0.0, 0.0))
            tid = getattr(t, "id", '')
        else:
            pos = tuple(t)
            vel = (0.0, 0.0)
            tid = ''
        # target circle
        circ = plt.Circle(pos, 0.05, color='red', edgecolor='black', linewidth=0.5, zorder=5)
        r.axes.add_patch(circ)
        r.scene_artists.append(circ)
        # velocity arrow (FancyArrow patch)
        arrow = r.axes.arrow(pos[0], pos[1], vel[0] * 0.5, vel[1] * 0.5,
                             head_width=0.02, length_includes_head=True)
        r.scene_artists.append(arrow)
        # id/text
        txt = r.axes.text(pos[0], pos[1] + 0.08, f'T{tid}', fontsize=8, ha='center', color='red')
        r.scene_artists.append(txt)

    # --- draw obstacles (rectangles) and store them ---
    for obs in obstacles:
        obs_rect = Rectangle((obs[0], obs[1]), obs[2], obs[3],
                             linewidth=1, edgecolor='black', facecolor='brown', alpha=0.7)
        r.axes.add_patch(obs_rect)
        r.scene_artists.append(obs_rect)

    # --- legend: draw once (avoid stacking legends each frame) ---
    if not getattr(r, 'legend_drawn', False):
        legend_elements = [
            Patch(facecolor='red', edgecolor='black', label='Target'),
            Patch(facecolor=communication_colors[-1], edgecolor='black', label='Comm. Zone'),
            Patch(facecolor='brown', edgecolor='black', label='Obstacle')
        ]
        leg = r.axes.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0.2, 0.2))
        # keep the legend (do not add to scene_artists so it persists)
        r._scene_legend = leg
        r.legend_drawn = True

# -----------------------------
# Target Assignment using Shared Map (updated to accept dynamic targets)
# -----------------------------
def assign_targets_shared(shared_map, robots, targets_objs, alpha, beta, d_max):
    assignments = {robot: [] for robot in robots}
    for t in targets_objs:
        best_robot = None
        max_affinity = -np.inf
        # use current predicted position for assignment
        t_pos = np.array(t.get_position())
        for robot in random.sample(robots, len(robots)):
            distance = np.linalg.norm(robot.position[:2] - t_pos)
            if t.id in robot.selfDiscoveredTargets:
                affinity = alpha * (1 - distance / d_max)
            else:
                i, j = shared_map.to_index(t_pos[0], t_pos[1])
                if shared_map.target_map[i, j] == 1:
                    affinity = beta * (1 - distance / d_max)
                else:
                    affinity = 0
            if affinity > max_affinity:
                max_affinity = affinity
                best_robot = robot
        if best_robot is not None:
            assignments[best_robot].append(t)
    return assignments

# -----------------------------
# Initialization of Robots and SharedMap
# -----------------------------
robots = [Robot(i, initial_positions[:, i], start=(0, 0), goal=(5, 5)) for i in range(NUM_ROBOTS)]

shared_map = SharedMap(GRID_SIZE)
shared_map.target_map = shared_map.update_target_map(GRID_DOMAIN_X, GRID_DOMAIN_Y, CELLS_PER_METER_X, CELLS_PER_METER_Y, dynamic_targets)
assignments = assign_targets_shared(shared_map, robots, dynamic_targets, alpha=50, beta=10, d_max=0.5)
for robot in robots:
    if assignments[robot]:
        robot.target = assignments[robot][0]

# -----------------------------
# Simulation Loop
# -----------------------------
plt.ion()
velocities = np.zeros((2, NUM_ROBOTS))
cost_history = []
cost_coverage = []
cost_tracking = []
cost_heading = []
cost_collsion = []
tracking_error_history = []
trajectory_history = {i: [] for i in range(NUM_ROBOTS)}
comm_quality_history = {i: [] for i in range(NUM_ROBOTS)}
status_robot = {robot.id: [] for robot in robots}
for i in range(NUM_ROBOTS):
    trajectory_history[i].append(robots[i].position[:2].copy())

csv_filename = 'metrics_baseline1_dynamic_targets.csv'
csv_file = open(csv_filename, 'w', newline='')
csv_writer = csv.writer(csv_file)

# per-robot columns
header = ['step']
per_robot_cols = ['x', 'y', 'comm', 'status', 'v_cmd', 'omega_cmd', 'J', 'J_coverage', 'J_tracking', 'J_heading', 'J_collision', 'tracking_error']
for rid in range(NUM_ROBOTS):
    for c in per_robot_cols:
        header.append(f'robot{rid}_{c}')

# Add dynamic target position columns (two cols per target: x,y)
target_cols = []
for t in dynamic_targets:
    tid = getattr(t, 'id', '')
    target_cols.extend([f'T{tid}_x', f'T{tid}_y'])
header += target_cols

# final summary columns
header += ['mean_tracking_error', 'num_targets_assigned']
csv_writer.writerow(header)

n_steps = 200
for step in range(n_steps):
    # update dynamic targets first
    for t in dynamic_targets:
        t.update(DT)

    poses = r.get_poses()
    for i, robot in enumerate(robots):
        robot.position = np.array([poses[0, i], poses[1, i], poses[2, i]])
        trajectory_history[robot.id].append(robot.position[:2].copy())

    center_comm = np.array([0.0, 0.0])
    shared_map.update_obstacle_map(obstacles)
    shared_map.update_comm_map(robots, center_comm)
    shared_map.target_map = shared_map.update_target_map(GRID_DOMAIN_X, GRID_DOMAIN_Y, CELLS_PER_METER_X, CELLS_PER_METER_Y, dynamic_targets)
    shared_map.update_exploration_map(robots, COMMUNICATION_THRESHOLD)

    adaptive_communication(robots, center_comm, shared_map, COMMUNICATION_THRESHOLD)

    if step % 5 == 0:
        assignments = assign_targets_shared(shared_map, robots, dynamic_targets, alpha=50, beta=10, d_max=0.5)
        for robot in robots:
            if assignments[robot]:
                robot.target = assignments[robot][0]

    per_step_values = {rid: {c: np.nan for c in per_robot_cols} for rid in range(NUM_ROBOTS)}
    step_tracking_errors = []

    for i, robot in enumerate(robots):
        if robot.target is None:
            continue

        comm_quality_history[robot.id].append(robot.communication_quality)

        if robot.current_layer == "prediction":
            u_star, J, J_coverage, J_tracking, J_heading, J_collsion = local_mpc_control(
                robot,
                robots,
                shared_map,
                horizon=3,
                num_samples=50,
                w_cov=1000,
                w_track=1000,
                w_head=10,
                w_coll=2000,
                d_min=0.1,
                obstacles=obstacles,
                use_residual=True
            )
            robot.status = 0
        else:
            u_star, J, J_coverage, J_tracking, J_heading, J_collsion = local_mpc_control(
                robot,
                robots,
                shared_map,
                horizon=3,
                num_samples=50,
                w_cov=1000,
                w_track=1000,
                w_head=10,
                w_coll=2000,
                d_min=0.1,
                obstacles=obstacles,
                use_residual=False
            )
            robot.status = 1

                # after computing u_star for robot in the loop:
        sign_vel = (1 if robot.id == 1 else
                1 if robot.id == 2 else
                1 if robot.id == 3 else
                1 if robot.id == 4 else
            1)
        
        sign_ang = (-1 if robot.id == 1 else
                1 if robot.id == 2 else
                -1 if robot.id == 3 else
                1 if robot.id == 4 else
            1)
        v_cmd  = sign_vel *  abs(u_star[0])

        omega_cmd =  sign_ang* abs(u_star[1])
        #print(omega_cmd, "omega_cmd")

        v_max = getattr(robot, "v_max", 2.0)
        omega_max = getattr(robot, "omega_max", 2.0)
        v_cmd = float(np.clip(v_cmd, 0.0, v_max))    # keep forward-only if desired
        omega_cmd = float(np.clip(omega_cmd, -omega_max, omega_max))

        velocities[0, robot.id] = 10*v_cmd
        velocities[1, robot.id] = 10*omega_cmd


        cost_history.append(J)
        cost_coverage.append(J_coverage)
        cost_tracking.append(J_tracking)
        cost_heading.append(J_heading)
        cost_collsion.append(J_collsion)
        status_robot[robot.id].append(robot.status)

        # tracking error to current target position
        if hasattr(robot.target, "get_position"):
            te = np.linalg.norm(robot.position[:2] - np.array(robot.target.get_position()))
        else:
            te = np.linalg.norm(robot.position[:2] - np.array(robot.target))
        tracking_error_history.append(te)
        step_tracking_errors.append(te)

        per_step_values[robot.id]['x'] = robot.position[0]
        per_step_values[robot.id]['y'] = robot.position[1]
        per_step_values[robot.id]['comm'] = robot.communication_quality
        per_step_values[robot.id]['status'] = robot.status
        per_step_values[robot.id]['v_cmd'] = v_cmd
        per_step_values[robot.id]['omega_cmd'] = omega_cmd
        per_step_values[robot.id]['J'] = J
        per_step_values[robot.id]['J_coverage'] = J_coverage
        per_step_values[robot.id]['J_tracking'] = J_tracking
        per_step_values[robot.id]['J_heading'] = J_heading
        per_step_values[robot.id]['J_collision'] = J_collsion
        per_step_values[robot.id]['tracking_error'] = te

    # Write CSV row
    row = [step]
    for rid in range(NUM_ROBOTS):
        for c in per_robot_cols:
            val = per_step_values[rid].get(c, np.nan)
            # convert numpy scalars/arrays to native python floats when possible
            if isinstance(val, np.ndarray):
                val = float(val.item()) if val.size == 1 else float(val[0])
            elif np.isscalar(val):
                val = float(val)
            row.append(val)

    # Append dynamic target positions (x, y) in the same order as target_cols/header
    for t in dynamic_targets:
        if hasattr(t, 'get_position'):
            pos = t.get_position()
        else:
            pos = tuple(t)
        # Safeguard types
        tx = float(pos[0]) if pos is not None else np.nan
        ty = float(pos[1]) if pos is not None else np.nan
        row.extend([tx, ty])

    mean_te = float(np.nanmean(step_tracking_errors)) if len(step_tracking_errors) > 0 else np.nan
    n_targets = len([t for t in dynamic_targets if t is not None])
    row += [mean_te, n_targets]
    csv_writer.writerow(row)


    # actuate and plot
    r.set_velocities(np.arange(NUM_ROBOTS), velocities)
    plot_scene(poses, dynamic_targets, obstacles, shared_map)
    r.step()
    plt.pause(0.01)

r.call_at_scripts_end()
csv_file.close()

# Post-processing plots (same as before; use smoothed visualization)
window = 10
def smooth(data): return _np.convolve(data, _np.ones(window)/window, mode='valid') if len(data) >= window else np.array(data)

plt.figure(figsize=(10, 6))
for i, q_hist in comm_quality_history.items():
    plt.plot(q_hist, label=f'Robot {i}')
plt.title('Communication Quality per Robot Over Time')
plt.xlabel('Simulation Step')
plt.ylabel('Communication Quality')
plt.legend()
plt.grid(True)
plt.show()

if len(cost_history) >= window:
    plt.figure()
    plt.plot(smooth(cost_history), label='Total Cost')
    plt.plot(smooth(cost_coverage), label='Coverage Cost')
    plt.plot(smooth(cost_tracking), label='Tracking Cost')
    plt.plot(smooth(cost_heading), label='Heading Cost')
    plt.plot(smooth(cost_collsion), label='Collision Cost')
    plt.title('MPC Costs Over Time')
    plt.xlabel('Step')
    plt.ylabel('Cost')
    plt.legend()
    plt.grid(True)
    plt.savefig('cost_components_dynamic.png')

window_err = 10
def smooth_err(data): return _np.convolve(data, _np.ones(window_err)/window_err, mode='valid') if len(data) >= window_err else np.array(data)
if len(tracking_error_history) > 0:
    plt.figure()
    plt.plot(_np.arange(len(smooth_err(tracking_error_history))) + window_err//2, smooth_err(tracking_error_history), label='Tracking Error')
    plt.title('Tracking Error')
    plt.xlabel('Step')
    plt.ylabel('Error (m)')
    plt.legend()
    plt.grid(True)
    plt.savefig('tracking_error_dynamic.png')

plt.figure(figsize=(10, 6))
for robot_id, statuses in status_robot.items():
    steps = np.arange(len(statuses))
    plt.plot(steps, statuses, marker='o', markersize=4, label=f'Robot {robot_id}')
plt.xlabel('Simulation Step')
plt.ylabel('Status (0 = Prediction, 1 = Search)')
plt.title('Robot Status Over Simulation Steps')
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 6))
for robot_id, traj in trajectory_history.items():
    traj = np.array(traj)
    plt.plot(traj[:, 0], traj[:, 1], label=f'Robot {robot_id}')
    plt.plot(traj[0, 0], traj[0, 1], 'go')
    plt.plot(traj[-1, 0], traj[-1, 1], 'rx')

for t in dynamic_targets:
    plt.plot(t.pos[0], t.pos[1], 'r*', markersize=10)

for obs in obstacles:
    rect = plt.Rectangle((obs[0], obs[1]), obs[2], obs[3], linewidth=1, edgecolor='black', facecolor='gray', alpha=0.5)
    plt.gca().add_patch(rect)

plt.xlabel('X')
plt.ylabel('Y')
plt.title('2D Robot Trajectories (dynamic targets)')
plt.grid(True)
plt.legend()
plt.axis('equal')
plt.savefig('robot_trajectories_2D_dynamic.png')
plt.show()

input("Press Enter to close...")
