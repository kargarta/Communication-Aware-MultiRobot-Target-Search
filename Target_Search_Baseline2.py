# Updated script: integrates OR-LSTM based prediction + ambush generation
# while keeping Robotarium and CSV logging from your original file.
import numpy as np
import random
import heapq
import rps.robotarium as robotarium
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle, Circle
from pprint import pprint
import numpy as _np
import csv
import torch
import torch.nn as nn
import torch.optim as optim

np.set_printoptions(
    threshold=np.inf,
    edgeitems=10,
    linewidth=200
)

# -----------------------------
# Global Parameters and Map Setup
# -----------------------------
GRID_DOMAIN_X = (-1.6, 1.6)
GRID_DOMAIN_Y = (-1, 1)
NUM_ROBOTS = 5
targets = [(0.5, 0.3), (-0.25, 0.3), (0.3, -0.3), (-0.1, -0.3)]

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
    [ 1,  0.9, np.pi],
    [-0.9,  0.9, 0],
    [ 0.0, 0.0, 0.0]
]).T

r = robotarium.Robotarium(
    number_of_robots=NUM_ROBOTS,
    show_figure=True,
    initial_conditions=initial_positions
)

# -----------------------------
# Utility Functions (unchanged)
# -----------------------------
def euclidean_distance(a, b):
    return np.linalg.norm(np.array(a[:2]) - np.array(b))

def compute_adversarial_probability(position, dummy_zones=None):
    return 0.0

# -----------------------------
# (New) OR-LSTM pipeline: preprocessing, Do, OR-LSTM, Kalman, virtual-structure
# -----------------------------

# 1) Preprocess: univariate nonlinear regression (polynomial + sin basis)
def preprocess_univariate_regression(trajectory, poly_degree=3, n_sin_terms=2):
    if len(trajectory) < 3:
        return np.array(trajectory)
    T = len(trajectory)
    t = np.linspace(0, 1, T)
    def build_X(t):
        cols = []
        for d in range(poly_degree, -1, -1):
            cols.append(t ** d)
        for k in range(1, n_sin_terms + 1):
            cols.append(np.sin(k * 2 * np.pi * t))
            cols.append(np.cos(k * 2 * np.pi * t))
        X = np.vstack(cols).T
        return X
    X = build_X(t)
    Yx = np.array([p[0] for p in trajectory])
    Yy = np.array([p[1] for p in trajectory])
    coeffs_x, *_ = np.linalg.lstsq(X, Yx, rcond=None)
    coeffs_y, *_ = np.linalg.lstsq(X, Yy, rcond=None)
    fitted_x = X.dot(coeffs_x)
    fitted_y = X.dot(coeffs_y)
    fitted = np.stack([fitted_x, fitted_y], axis=1)
    return fitted

# 2) Obstacle-relation scalar Do (paper eq style)
def compute_Do_at_point(pt, obstacles, rho_o=0.5, xi=1.0):
    x, y = pt
    if len(obstacles) == 0:
        return 0.0
    centers = []
    for obs in obstacles:
        if len(obs) >= 4:
            xo = obs[0] + obs[2] / 2.0
            yo = obs[1] + obs[3] / 2.0
        else:
            xo, yo = obs[:2]
        centers.append((xo, yo))
    dists = [np.hypot(x - xo, y - yo) for xo, yo in centers]
    eta = (1.0 / xi) * np.mean(dists) if len(dists) > 0 else 1.0
    Do_total = 0.0
    for dist in dists:
        if dist < rho_o and dist > 1e-6:
            Do_total += 0.5 * (1.0 / eta) * (1.0 / dist - 1.0 / rho_o) ** 2
    return float(Do_total)

def compute_Do_sequence(traj_points, obstacles, rho_o=0.5, xi=1.0):
    return np.array([compute_Do_at_point(p, obstacles, rho_o=rho_o, xi=xi) for p in traj_points])

# 3) OR-LSTM PyTorch module and wrapper
class OR_LSTM(nn.Module):
    def __init__(self, input_dim=3, hidden_size=128, num_layers=1, output_dim=2):
        super(OR_LSTM, self).__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, output_dim)
        )
    def forward(self, inp_seq, hx=None):
        out, h = self.lstm(inp_seq, hx)
        last = out[:, -1, :]
        delta = self.fc(last)
        return delta, h

class ORLSTMWrapper:
    def __init__(self, device='cpu'):
        self.device = torch.device(device)
        self.model = OR_LSTM(input_dim=3, hidden_size=128).to(self.device)
        self.optim = torch.optim.RMSprop(self.model.parameters(), lr=1e-3)
        self.criterion = nn.MSELoss()
    def train_on_sequence(self, hist_positions, do_sequence, target_next, epochs=6):
        inp = np.hstack([hist_positions, do_sequence.reshape(-1,1)])
        inp_t = torch.from_numpy(inp).float().unsqueeze(0).to(self.device)
        target = torch.from_numpy(np.asarray(target_next, dtype=np.float32)).unsqueeze(0).to(self.device)
        self.model.train()
        loss_val = 0.0
        for _ in range(epochs):
            self.optim.zero_grad()
            pred, _ = self.model(inp_t)
            loss = self.criterion(pred, target)
            loss.backward()
            self.optim.step()
            loss_val = float(loss.item())
        return loss_val
    def predict_sequence_delta(self, hist_positions, do_sequence):
        inp = np.hstack([hist_positions, do_sequence.reshape(-1,1)])
        inp_t = torch.from_numpy(inp).float().unsqueeze(0).to(self.device)
        self.model.eval()
        with torch.no_grad():
            pred, h = self.model(inp_t)
        return pred.cpu().numpy().reshape(-1)

# 4) Kalman smoothing (simple per-coordinate smoother)
def kalman_smooth_trajectory(predictions, Q=1e-4, R=1e-2):
    H = len(predictions)
    if H == 0:
        return predictions
    X = np.zeros_like(predictions)
    P = 1.0
    for coord in [0,1]:
        Xc = np.zeros(H)
        Pprev = P
        Xc[0] = predictions[0, coord]
        for i in range(1, H):
            K = (Pprev + Q) / (Pprev + Q + R)
            Xc[i] = (1 - K) * Xc[i-1] + K * predictions[i, coord]
            Pprev = (1 - K) * Pprev
        X[:, coord] = Xc
    return X

# 5) Virtual structure / ambush generation (paper-inspired)
def generate_virtual_structure_points(predicted_traj, n_agents, ships_positions, v_target=1.0, v_ships=None, psi=1.0, eta_form=0.5, mu=1.0):
    H = len(predicted_traj)
    if H == 0:
        centroid = np.mean(ships_positions, axis=0)
        angles = np.linspace(0, 2*np.pi, n_agents+1)[:-1]
        radius = 0.5
        return [(centroid[0] + radius*np.cos(a), centroid[1] + radius*np.sin(a)) for a in angles]
    idx = min(max(int(H//3), 1), H-1)
    Pg = predicted_traj[idx]
    if v_ships is None:
        v_ships = [1.0] * n_agents
    theta_base = np.linspace(-np.pi/2, np.pi/2, n_agents)
    lookahead_dist = np.linalg.norm(predicted_traj[-1] - Pg) + 0.01
    width = max(0.5, eta_form * lookahead_dist)
    virtual_points = []
    for i in range(n_agents):
        offset_x = (i - (n_agents-1)/2.0) * (width / max(1, n_agents-1))
        offset_y = -0.2 * (offset_x**2) / (width + 1e-6) - 0.2
        Pvi = np.array([Pg[0] + offset_x, Pg[1] + offset_y])
        virtual_points.append(tuple(Pvi))
    sum_vships = np.sum(v_ships)
    Rv = mu * (n_agents * v_target + 0.0) / (sum_vships + 1e-6)
    if Rv <= 0 or np.isnan(Rv) or np.isinf(Rv):
        Rv = 0.8
    center = predicted_traj[min(len(predicted_traj)-1, idx)]
    circle_points = []
    for i in range(n_agents):
        ang = 2.0 * np.pi * i / n_agents
        circle_points.append((center[0] + Rv * np.cos(ang), center[1] + Rv * np.sin(ang)))
    avg_ship_dist = np.mean([np.linalg.norm(np.array(s) - Pg) for s in ships_positions])
    if avg_ship_dist < 1.0 + Rv:
        return circle_points
    else:
        return virtual_points

# instantiate wrapper
orlstm_wrapper = ORLSTMWrapper(device='cpu')

# 6) helper: predict + assign ambush points (we'll call this in main loop)
target_history = []   # keeps recent observed target positions
PRED_HORIZON = 8

def predict_and_assign_ambush(target_history, obstacles, robots, orlstm_wrapper, pred_horizon=PRED_HORIZON):
    if len(target_history) < 4:
        return {}
    hist = np.array(target_history)
    hist_fitted = preprocess_univariate_regression(hist, poly_degree=3, n_sin_terms=2)
    T_in = min(8, len(hist_fitted))
    hist_in = hist_fitted[-T_in:]
    do_seq = compute_Do_sequence(hist_in, obstacles, rho_o=0.5, xi=1.0)
    predicted = []
    current_hist = hist_in.copy()
    current_do_seq = do_seq.copy()
    for k in range(pred_horizon):
        delta = orlstm_wrapper.predict_sequence_delta(current_hist, current_do_seq)
        last_pos = current_hist[-1]
        next_pos = last_pos + delta
        predicted.append(next_pos.copy())
        if len(current_hist) >= T_in:
            current_hist = np.vstack([current_hist[1:], next_pos])
        else:
            current_hist = np.vstack([current_hist, next_pos])
        new_Do = compute_Do_at_point(next_pos, obstacles, rho_o=0.5, xi=1.0)
        if len(current_do_seq) >= T_in:
            current_do_seq = np.hstack([current_do_seq[1:], new_Do])
        else:
            current_do_seq = np.hstack([current_do_seq, new_Do])
    predicted = np.vstack(predicted) if len(predicted) > 0 else np.zeros((0,2))
    predicted_smooth = kalman_smooth_trajectory(predicted, Q=1e-4, R=1e-2)
    ships_positions = [r.position[:2].copy() for r in robots]
    v_ships = [1.0 for _ in robots]
    virtual_points = generate_virtual_structure_points(predicted_smooth, len(robots), ships_positions, v_target=0.5, v_ships=v_ships)
    assigned = {}
    pts_remaining = virtual_points.copy()
    for r in robots:
        if len(pts_remaining) == 0:
            assigned[r] = None
            continue
        dists = [np.linalg.norm(r.position[:2] - np.array(p)) for p in pts_remaining]
        best_idx = int(np.argmin(dists))
        assigned[r] = pts_remaining.pop(best_idx)
    return assigned

# -----------------------------
# Nominal Dynamics (unchanged)
# -----------------------------
def nominal_dynamics(x, u):
    dt = 0.1
    return np.array([
        x[0] + u[0] * np.cos(x[2]) * dt,
        x[1] + u[0] * np.sin(x[2]) * dt,
        x[2] + u[1] * dt
    ])

# -----------------------------
# SharedMap (same as your original)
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
            xc = x + width  / 2.0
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
                self.comm_map[i,j] = 0
                if compute_communication_quality([x, y], center_comm) < COMMUNICATION_THRESHOLD:
                        self.comm_map[i,j] = 1
    def update_target_map(self, GRID_DOMAIN_X, GRID_DOMAIN_Y, CELLS_PER_METER_X, CELLS_PER_METER_Y, targets, sigma=0.01, threshold=0.1):
        num_rows = int((GRID_DOMAIN_Y[1] - GRID_DOMAIN_Y[0]) * CELLS_PER_METER_Y)
        num_cols = int((GRID_DOMAIN_X[1] - GRID_DOMAIN_X[0]) * CELLS_PER_METER_X)
        step_y = (GRID_DOMAIN_Y[1] - GRID_DOMAIN_Y[0]) / num_rows
        step_x = (GRID_DOMAIN_X[1] - GRID_DOMAIN_X[0]) / num_cols
        gauss_target_map = np.zeros((num_rows, num_cols), dtype=int)
        for i in range(num_rows):
            for j in range(num_cols):
                x = GRID_DOMAIN_X[0] + (j + 0.5) * step_x
                y = GRID_DOMAIN_Y[0] + (i + 0.5) * step_y
                value = 0
                for (x_t, y_t) in targets:
                    d2 = (x - x_t)**2 + (y - y_t)**2
                    value += np.exp(-d2 / (2 * sigma**2))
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
# Robot class (keeps learning fields but OR-LSTM wrapper is used externally)
# -----------------------------
class Robot:
    def __init__(self, id, position, start, goal, device='cpu'):
        self.id = id
        self.position = np.array(position)
        self.communication_quality = random.uniform(0, 1)
        self.target = None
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
        # keep a small local model if desired (unused in current pipeline)
        self.hidden = torch.zeros(2, 1, 64, device=device)
        self.replay_buffer = []
        self.device = device
        self.status = 0
        self.local_map = SharedMap(GRID_SIZE)
        self.v_max = 2.0
        self.omega_max = 2.0

    def discover_target(self, target):
        self.selfDiscoveredTargets.add(target)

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

# -----------------------------
# ACC-HDMPC inspired functions (unchanged)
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
            if (robot.communication_quality >= comm_threshold):
                robot.current_layer = "search"
                robot.partner = None
                robot.mode_dwell = 0

def calculate_search_profit(robot, path):
    if not path or len(path) < 2:
        return -np.inf
    path_length = sum(euclidean_distance(path[i], path[i+1]) for i in range(len(path)-1))
    turning_penalty = 0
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
    max_radius = 0.8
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
# Local MPC and policy functions (same)
# -----------------------------
def compute_reward(traj, other_positions_traj, shared_map,
                   target, w_cov, w_track, w_head, d_min, obstacles, w_coll):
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
    track_cost = np.linalg.norm(final_pos - np.array(target))
    heading_cost = 0.0
    for x_state in traj:
        theta = x_state[2]
        vec = np.array(target) - x_state[:2]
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
    reward = -(w_cov * cover_gain) \
           - (w_track * track_cost) \
           + (w_head * heading_cost) \
           + (w_coll * coll_cost)
    return reward, w_cov * cover_gain, w_track * track_cost, w_head * heading_cost, w_coll * coll_cost

def default_predict_control(robot, state, shared_map=None):
    if getattr(robot, "target", None) is None:
        return np.array([0.0, 0.0], dtype=float)
    Δ = np.array(robot.target) - state[:2]
    θ_to = np.arctan2(Δ[1], Δ[0])
    v = 0.2
    omega = 2.0 * (θ_to - state[2])
    omega = (omega + np.pi) % (2 * np.pi) - np.pi
    v_max = getattr(robot, "v_max", 2.0)
    omega_max = getattr(robot, "omega_max", 2.0)
    v = float(np.clip(v, 0.0, v_max))
    omega = float(np.clip(omega, -omega_max, omega_max))
    return np.array([v, omega], dtype=float)

# Ensure Robot has predict_control if not defined
if not hasattr(Robot, "predict_control"):
    Robot.predict_control = lambda self, state, shared_map=None: default_predict_control(self, state, shared_map)

def rnn_only_control(robot, robots, shared_map,
                     horizon=5, num_samples=1,
                     w_cov=1.0, w_track=0.1, w_head=0.1, w_coll=0.5,
                     d_min=0.1, obstacles=None):
    if obstacles is None:
        raise ValueError("Obstacles list must be provided for collision avoidance")
    try:
        u0 = robot.predict_control(robot.position, shared_map)
    except AttributeError:
        u0 = default_predict_control(robot, robot.position, shared_map)
    v_max = getattr(robot, "v_max", 2.0)
    omega_max = getattr(robot, "omega_max", 2.0)
    u0[0] = float(np.clip(u0[0], 0.0, v_max))
    u0[1] = float(np.clip(u0[1], -omega_max, omega_max))
    x_pred = robot.position.copy()
    traj = [x_pred.copy()]
    for t in range(horizon):
        x_pred = nominal_dynamics(x_pred, u0)
        traj.append(x_pred.copy())
    other_init = [r.position.copy() for r in robots if r.id != robot.id]
    others_traj = [[pos[:2] for pos in other_init] for _ in range(horizon+1)]
    J_total, J_coverage, J_tracking, J_heading, J_collsion = compute_reward(
        traj, others_traj, shared_map,
        robot.target, w_cov, w_track, w_head,
        d_min, obstacles, w_coll)
    return u0, J_total, J_coverage, J_tracking, J_heading, J_collsion

# -----------------------------
# Plotting (same)
# -----------------------------
def plot_scene(poses, targets, obstacles, shared_map=None):
    r.axes.set_xlim(-2, 2)
    r.axes.set_ylim(-2, 2)
    r.axes.set_title('Robot Path with Waypoints')
    r.axes.set_xlabel('X Coordinate')
    r.axes.set_ylabel('Y Coordinate')
    r.axes.axhline(0, color='black', linewidth=0.1, ls='--')
    r.axes.axvline(0, color='black', linewidth=0.1, ls='--')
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
    center_comm = np.array([0.0, 0.0])
    communication_colors = ['#66B3FF', '#99CCFF', '#CCE5FF', '#E6F0FF', '#B3D9FF']
    for i in range(5, 0, -1):
        radius =  0.8 * (i / 5)
        circle = plt.Circle(center_comm, radius, color=communication_colors[i - 1],
                            alpha=0.01, edgecolor='black', linewidth=0.1)
        r.axes.add_patch(circle)
    r.axes.text(center_comm[0], center_comm[1] + 0.5 * 0.6, 'Communication Danger Zone',
                fontsize=10, ha='center', color='red')
    for target in targets:
        target_circle = plt.Circle(target, 0.05, color='red', edgecolor='black', linewidth=0.5)
        r.axes.add_patch(target_circle)
        r.axes.text(target[0], target[1] + 0.1, 'Target', fontsize=8, ha='center', color='red')
    for obs in obstacles:
        obs_rect = Rectangle((obs[0], obs[1]), obs[2], obs[3],
                             linewidth=1, edgecolor='black', facecolor='brown', alpha=0.7)
        r.axes.add_patch(obs_rect)
    legend_elements = [
        Patch(facecolor='red', edgecolor='black', label='Target'),
        Patch(facecolor=communication_colors[-1], edgecolor='black', label='Comm. Zone'),
        Patch(facecolor='brown', edgecolor='black', label='Obstacle')
    ]
    r.axes.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0.2, 0.2))

# -----------------------------
# Target assignment (same)
# -----------------------------
def assign_targets_shared(shared_map, robots, targets, alpha, beta, d_max):
    assignments = {robot: [] for robot in robots}
    for target in targets:
        best_robot = None
        max_affinity = -np.inf
        for robot in random.sample(robots, len(robots)):
            distance = euclidean_distance(robot.position, target)
            if target in robot.selfDiscoveredTargets:
                affinity = alpha * (1 - distance / d_max)
            else:
                i, j = shared_map.to_index(target[0], target[1])
                if shared_map.target_map[i, j] == 1:
                    affinity = beta * (1 - distance / d_max)
                else:
                    affinity = 0
            if affinity > max_affinity:
                max_affinity = affinity
                best_robot = robot
        if best_robot is not None:
            assignments[best_robot].append(target)
    return assignments

# -----------------------------
# Initialization: robots, shared_map, csv
# -----------------------------
robots = [Robot(i, initial_positions[:, i], start=(0, 0), goal=(5, 5)) for i in range(NUM_ROBOTS)]
shared_map = SharedMap(GRID_SIZE)
shared_map.update_target_map(GRID_DOMAIN_X, GRID_DOMAIN_Y, CELLS_PER_METER_X, CELLS_PER_METER_Y, targets)
assignments = assign_targets_shared(shared_map, robots, targets, alpha=0, beta=0, d_max=0.5)
for robot in robots:
    if assignments[robot]:
        robot.target = assignments[robot][0]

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
for robot in robots:
    trajectory_history[robot.id].append(robot.position[:2].copy())

csv_filename = 'metrics_baseline2.csv'
csv_file = open(csv_filename, 'w', newline='')
csv_writer = csv.writer(csv_file)
header = ['step']
per_robot_cols = ['x', 'y', 'comm', 'status', 'v_cmd', 'omega_cmd', 'J', 'J_coverage', 'J_tracking', 'J_heading', 'J_collision', 'tracking_error']
for rid in range(NUM_ROBOTS):
    for c in per_robot_cols:
        header.append(f'robot{rid}_{c}')
header += ['mean_tracking_error', 'num_targets_assigned']
csv_writer.writerow(header)

# -----------------------------
# Main Simulation Loop (modified to call predict_and_assign_ambush)
# -----------------------------
for step in range(140):
    poses = r.get_poses()
    for i, robot in enumerate(robots):
        robot.position = np.array([poses[0, i], poses[1, i], poses[2, i]])
        trajectory_history[robot.id].append(robot.position[:2].copy())

    # Update shared map
    center_comm = np.array([0.0, 0.0])
    shared_map.update_obstacle_map(obstacles)
    shared_map.update_comm_map(robots, center_comm)
    shared_map.update_target_map(GRID_DOMAIN_X, GRID_DOMAIN_Y, CELLS_PER_METER_X, CELLS_PER_METER_Y, targets)
    shared_map.update_exploration_map(robots, COMMUNICATION_THRESHOLD)

    # Mode switching
    adaptive_communication(robots, center_comm, shared_map, COMMUNICATION_THRESHOLD)

    # Re-assign static targets occasionally (keep original behavior)
    if step % 50 == 0:
        assignments = assign_targets_shared(
            shared_map, robots, targets,
            alpha=100, beta=0, d_max=0.5
        )
        for robot in robots:
            if assignments[robot]:
                robot.target = assignments[robot][0]

    per_step_values = {rid: {c: np.nan for c in per_robot_cols} for rid in range(NUM_ROBOTS)}
    step_tracking_errors = []

    # --- NEW: update observed target history (here we append the first true target as "observation")
    # If you have a moving target sensor feed, replace this with the measured position
    observed_target = np.array(targets[0])  # simulate observation; replace as needed
    # you can add sensor noise if desired:
    # observed_target = observed_target + np.random.normal(0, 0.01, size=2)
    target_history.append(observed_target.copy())
    # Run prediction & ambush assignment every few steps
    if step % 3 == 0 and len(target_history) >= 4:
        assigned_vpoints = predict_and_assign_ambush(target_history, obstacles, robots, orlstm_wrapper)
        # Assign the returned virtual points to robots so their controllers will head there
        for robot, vp in assigned_vpoints.items():
            if vp is not None:
                robot.target = vp
                robot.current_layer = "ambush"
            else:
                # fall back to previous target or search mode
                robot.current_layer = "search"

    # Compute control for each robot with a target
    for i, robot in enumerate(robots):
        if not robot.target:
            continue

        comm_quality_history[robot.id].append(robot.communication_quality)

        if robot.current_layer == "prediction":
            u_star, J, J_coverage, J_tracking, J_heading, J_collsion = rnn_only_control(
                robot, robots, shared_map,
                horizon=5, num_samples=1,
                w_cov=5000, w_track=2000, w_head=10, w_coll=200,
                d_min=0.1, obstacles=obstacles)
            robot.Status = 0
        elif robot.current_layer == "ambush":
            # during ambush we still use the robot.predict_control to head to assigned virtual point
            u_star, J, J_coverage, J_tracking, J_heading, J_collsion = rnn_only_control(
                robot, robots, shared_map,
                horizon=5, num_samples=1,
                w_cov=5000, w_track=2000, w_head=1000, w_coll=2000,
                d_min=0.1, obstacles=obstacles)
            robot.Status = 2
        else:
            u_star, J, J_coverage, J_tracking, J_heading, J_collsion = rnn_only_control(
                robot, robots, shared_map,
                horizon=5, num_samples=1,
                w_cov=5000, w_track=2000, w_head=1000, w_coll=2000,
                d_min=0.1, obstacles=obstacles)
            robot.Status = 1

                # --- PRESERVE SIGN and clip properly (no abs)
        v_raw = float(u_star[0])
        omega_raw = float(u_star[1])
        # clip using robot limits
        v_cmd = float(np.clip(v_raw, -robot.v_max, robot.v_max))
        omega_cmd = float(np.clip(omega_raw, -robot.omega_max, robot.omega_max))

        # Add small cohesion (attraction) toward centroid to avoid scattering
        # cohesion_gain is small so it only nudges, not overrides behavior.
        cohesion_gain = 0.00
        centroid = np.mean([r.position[:2] for r in robots], axis=0)
        vec_to_centroid = centroid - robot.position[:2]
        dist_to_centroid = np.linalg.norm(vec_to_centroid)
        if dist_to_centroid > 1e-6:
            dir_to_centroid = vec_to_centroid / dist_to_centroid
            # convert a small attraction to forward/omega via simple projection onto heading
            # forward_cohesion: positive forward velocity correction
            forward_cohesion = cohesion_gain * np.dot(dir_to_centroid, [np.cos(robot.position[2]), np.sin(robot.position[2])])
            # rotational cohesion: small angular correction toward centroid bearing
            desired_theta = np.arctan2(vec_to_centroid[1], vec_to_centroid[0])
            angle_diff = np.arctan2(np.sin(desired_theta - robot.position[2]), np.cos(desired_theta - robot.position[2]))
            omega_cohesion = cohesion_gain * angle_diff
        else:
            forward_cohesion = 0.0
            omega_cohesion = 0.0

        v_cmd = float(np.clip(v_cmd + forward_cohesion, -robot.v_max, robot.v_max))
        omega_cmd = float(np.clip(omega_cmd + omega_cohesion, -robot.omega_max, robot.omega_max))

        # Fill velocities to send to Robotarium
        velocities[0, robot.id] = v_cmd
        velocities[1, robot.id] = omega_cmd


        cost_history.append(J)
        cost_coverage.append(J_coverage)
        cost_tracking.append(J_tracking)
        cost_heading.append(J_heading)
        cost_collsion.append(J_collsion)
        status_robot[robot.id].append(robot.Status)

        te = np.linalg.norm(robot.position[:2] - np.array(robot.target))
        tracking_error_history.append(te)
        step_tracking_errors.append(te)

        # CSV per-robot storage (same layout)
        per_step_values[robot.id]['x'] = float(robot.position[0])
        per_step_values[robot.id]['y'] = float(robot.position[1])
        per_step_values[robot.id]['comm'] = float(robot.communication_quality)
        per_step_values[robot.id]['status'] = int(robot.Status)
        per_step_values[robot.id]['v_cmd'] = float(v_cmd)
        per_step_values[robot.id]['omega_cmd'] = float(omega_cmd)
        per_step_values[robot.id]['J'] = float(J)
        per_step_values[robot.id]['J_coverage'] = float(J_coverage)
        per_step_values[robot.id]['J_tracking'] = float(J_tracking)
        per_step_values[robot.id]['J_heading'] = float(J_heading)
        per_step_values[robot.id]['J_collision'] = float(J_collsion)
        per_step_values[robot.id]['tracking_error'] = float(te)

    # Write CSV row (preserved)
    row = [step]
    for rid in range(NUM_ROBOTS):
        for c in per_robot_cols:
            val = per_step_values[rid].get(c, np.nan)
            if isinstance(val, np.ndarray):
                val = float(val[0]) if val.size > 0 else np.nan
            row.append(val)
    mean_te = float(np.nanmean(step_tracking_errors)) if len(step_tracking_errors) > 0 else np.nan
    n_targets = sum(1 for robot in robots if robot.target is not None)
    row += [mean_te, n_targets]
    csv_writer.writerow(row)

    # Send to Robotarium, plot, step (preserved)
    r.set_velocities(np.arange(NUM_ROBOTS), velocities)
    plot_scene(poses, targets, obstacles, shared_map)
    r.step()
    plt.pause(0.01)

r.call_at_scripts_end()

# Close CSV cleanly
csv_file.close()

# Post-simulation plotting (same as original)
window = 10
def smooth(data): return _np.convolve(data, _np.ones(window)/window, mode='valid')
plt.figure(figsize=(10, 6))
for i, q_hist in comm_quality_history.items():
    plt.plot(q_hist, label=f'Robot {i}')
plt.title('Communication Quality per Robot Over Time')
plt.xlabel('Simulation Step')
plt.ylabel('Communication Quality')
plt.legend()
plt.grid(True)
plt.show()

plt.figure()
if len(cost_history) >= window:
    plt.plot(smooth(cost_history), label='Total Cost')
if len(cost_coverage) >= window:
    plt.plot(smooth(cost_coverage), label='Coverage Cost')
if len(cost_tracking) >= window:
    plt.plot(smooth(cost_tracking), label='Tracking Cost')
if len(cost_heading) >= window:
    plt.plot(smooth(cost_heading), label='Heading Cost')
if len(cost_collsion) >= window:
    plt.plot(smooth(cost_collsion), label='Collision Cost')
plt.title('MPC Costs Over Time')
plt.xlabel('Step')
plt.ylabel('Cost')
plt.legend()
plt.grid(True)
plt.savefig('cost_components.png')

window_err = 10
def smooth_err(data): return _np.convolve(data, _np.ones(window_err)/window_err, mode='valid')
plt.figure()
if len(tracking_error_history) >= window_err:
    plt.plot(_np.arange(len(smooth_err(tracking_error_history))) + window_err//2, smooth_err(tracking_error_history), label='Tracking Error')
plt.title('Tracking Error')
plt.xlabel('Step')
plt.ylabel('Error (m)')
plt.legend()
plt.grid(True)
plt.savefig('tracking_error.png')

plt.figure(figsize=(10, 6))
for robot_id, statuses in status_robot.items():
    steps = np.arange(len(statuses))
    plt.plot(steps, statuses, marker='o', markersize=4, label=f'Robot {robot_id}')
plt.xlabel('Simulation Step')
plt.ylabel('Status (0 = Prediction, 1 = Search, 2 = Ambush)')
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
for target in targets:
    plt.plot(target[0], target[1], 'r*', markersize=10, label='Target' if 'Target' not in plt.gca().get_legend_handles_labels()[1] else "")
for obs in obstacles:
    rect = plt.Rectangle((obs[0], obs[1]), obs[2], obs[3],
                         linewidth=1, edgecolor='black', facecolor='gray', alpha=0.5)
    plt.gca().add_patch(rect)
plt.xlabel('X')
plt.ylabel('Y')
plt.title('2D Robot Trajectories')
plt.grid(True)
plt.legend()
plt.axis('equal')
plt.savefig('robot_trajectories_2D.png')
plt.show()

input("Press Enter to close...")

