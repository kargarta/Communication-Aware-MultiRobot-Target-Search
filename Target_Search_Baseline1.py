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
GRID_DOMAIN_X = (-1.6, 1.6)         # Domain in each axis (x and y from -2 to 2)
GRID_DOMAIN_Y = (-1, 1)         # Domain in each axis (x and y from -2 to 2)
NUM_ROBOTS = 5                # Number of robots
targets = [(0.5, 0.3), (-0.25, 0.3), (0.3, -0.3), (-0.1, -0.3) ]  # Target locations in meters

# Obstacles for visualization (x, y, width, height)
obstacles = [
    (-0.8, 0.6, 0.2, 0.2),
    (0.8, 0.6, 0.2, 0.2),
    (0.8, -0.8, 0.2, 0.2),
    (-0.8, -0.8, 0.2, 0.2),
    (0.0, 0.6, 0.2, 0.2),
]

COMMUNICATION_THRESHOLD = 0.5  # Threshold for good communication
DwellTime_min = 5              # Minimum dwell time (in steps) for mode switching

# Resolution for shared maps: 10 cells per meter.
CELLS_PER_METER_X = 5
CELLS_PER_METER_Y = 5

GRID_SIZE = (int((GRID_DOMAIN_Y[1] - GRID_DOMAIN_Y[0]) * CELLS_PER_METER_Y),
             int((GRID_DOMAIN_X[1] - GRID_DOMAIN_X[0]) * CELLS_PER_METER_X))
print(GRID_SIZE, "GRID_SIZE")
# Define fixed initial positions (x, y, θ) for each robot
initial_positions = np.array([
    [-0.5, -0.9, 0],      # Robot 1: initial theta = 0
    [ 0.9, -0.9, np.pi],  # Robot 2: initial theta = pi
    [ 1,  0.9, np.pi],  # Robot 3: initial theta = pi
    [-0.9,  0.9, 0],      # Robot 4: initial theta = 0
    [ 0.0, 0.0, 0.0]    # Robot 5: initial theta = 0
]).T  # shape: (3, N)

# Initialize Robotarium
r = robotarium.Robotarium(
    number_of_robots=NUM_ROBOTS,
    show_figure=True,
    initial_conditions=initial_positions
)

# -----------------------------
# Utility Functions
# -----------------------------
def euclidean_distance(a, b):
    return np.linalg.norm(np.array(a[:2]) - np.array(b))

def compute_adversarial_probability(position, dummy_zones=None):
    """
    This function is retained for legacy purposes but is not used anymore since
    the adversary map is now derived from the communication map.
    """
    return 0.0




# -----------------------------
# Learning‑Based Residual Prediction Code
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
            nn.Linear(hidden_size // 2, state_dim + 1)  # residual (state_dim) + Pz forecast
        )

    def forward(self, x_u_patch_seq, h):
        out, h_next = self.gru(x_u_patch_seq, h)
        delta_and_p = self.fc(out[:, -1, :])
        delta = delta_and_p[:, :3]
        p_z = torch.sigmoid(delta_and_p[:, 3:])
        return delta.squeeze(0).detach().numpy(), p_z.item(), h_next

# -----------------------------
# Nominal Dynamics Function (stub)
# -----------------------------
def nominal_dynamics(x, u):
    dt = 0.1  # time step
    return np.array([
        x[0] + u[0] * np.cos(x[2]) * dt,
        x[1] + u[0] * np.sin(x[2]) * dt,
        x[2] + u[1] * dt
    ])

# -----------------------------
# Extended Robot Class
# -----------------------------
class Robot:
    def __init__(self, id, position, start, goal, device='cpu'):
        self.id = id
        self.position = np.array(position)
        self.communication_quality = random.uniform(0, 1)
        self.target = None
        self.current_layer = "search"    # "search" or "prediction"
        self.partner = None
        self.selfDiscoveredTargets = set()
        self.start = np.array(start)
        self.goal = np.array(goal)
        self.initial_theta = position[2]
        self.mode_dwell = 0              # Counter for mode dwell time
        # Attributes for learning-based residual prediction:
        self.state_dim = 3  # [x, y, θ]
        self.input_dim = 2  # For control input [v, ω]
        self.map_patch_dim = 5 * 5  # e.g. 5x5 patch flattened
        self.model = MoDeRNN(self.state_dim, self.input_dim, self.map_patch_dim).to(device)
        self.hidden = torch.zeros(2, 1, 64, device=device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-3)
        self.replay_buffer = []  # for online training
        self.device = device
        self.status = 0
        self.local_map = SharedMap(GRID_SIZE)

        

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
# SharedMap Class (Revised)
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
        """
        Mark exactly one cell per obstacle: the cell containing its center.
        """
        self.obstacle_map.fill(0)

        for x, y, width, height in obstacles_list:
            # compute obstacle center in world‐coords
            xc = x + width  / 2.0
            yc = y + height / 2.0

            # map that center into a single grid cell
            i, j = self.to_index(xc, yc)

            # mark it occupied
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

                # Sum the Gaussian influence of all targets at (x, y)
                value = 0
                for (x_t, y_t) in targets:
                    d2 = (x - x_t)**2 + (y - y_t)**2
                    value += np.exp(-d2 / (2 * sigma**2))

                # Apply threshold to make it binary
                if value >= threshold:
                    gauss_target_map[i, j] = 1
                else:
                    gauss_target_map[i, j] = 0

        return np.flipud(gauss_target_map)



    def update_exploration_map(self, robots, comm_threshold):
        """
        Only robots with communication_quality >= comm_threshold
        contribute to the shared map. Low-comm robots never see others’ data.
        """
        # clear the global exploration map
        self.exploration_map.fill(0)

        for robot in robots:
            # explicit indexing instead of unpacking
            pos = robot.position      # e.g. an array like [x, y, theta]
            x = pos[0]
            y = pos[1]
            
            # convert to grid indices
            i = int((y - GRID_DOMAIN_Y[0]) * CELLS_PER_METER_Y)
            j = int((x - GRID_DOMAIN_X[0]) * CELLS_PER_METER_X)

            # only mark cells for robots with good comms
            if robot.communication_quality >= comm_threshold:
                # sanity‐check bounds
                if 0 <= i < self.exploration_map.shape[0] and 0 <= j < self.exploration_map.shape[1]:
                    self.exploration_map[i, j] = 1

        # if you need to flip for display:
        self.exploration_map = np.flipud(self.exploration_map)



    
    

# -----------------------------
# ACC-HDMPC–inspired Functions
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
        #print(robot.communication_quality, "robot.communication_quality")
        if (robot.communication_quality < comm_threshold):
                robot.current_layer = "prediction"
                robot.partner = None
                robot.mode_dwell = 0
                #print(f"Robot {robot.id} switched to prediction mode.")
        else:
            if (robot.communication_quality >= comm_threshold):
                robot.current_layer = "search"
                robot.partner = select_best_partner(robot, robots, build_communication_matrix(robots, center_comm))
                robot.mode_dwell = 0
                #print(f"Robot {robot.id} switched to search mode.")
        #robot.mode_dwell += 1
        #print(robot.mode_dwell, "robot.mode_dwell")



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
    #print(profit, "profit")
    return profit

def compute_communication_quality(pos, center_comm, max_quality=1.0, min_quality=0.1):
    distance = np.linalg.norm(pos - center_comm)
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
# Local MPC Prediction Using Learned Residuals
# -----------------------------
# -----------------------------
# Local MPC Prediction Using Learned Residuals
# -----------------------------
def compute_reward(traj, other_positions_traj, shared_map,
                   target, w_cov, w_track, w_head, d_min, obstacles, w_coll):
    """
    Compute a combined reward with:
      - Coverage gain
      - Target-tracking cost
      - Heading-angle cost
      - Collision-avoidance cost (soft)

    Args:
        traj: list of states [x, y, theta] over horizon T+1
        other_positions_traj: list of lists of other robots' [x, y] at each step
        shared_map: SharedMap instance
        target: (x, y) position to track
        w_cov: weight for coverage gain
        w_track: weight for target-tracking cost
        w_head: weight for heading-angle cost
        d_min: minimum safe distance for collision avoidance
        obstacles: list of obstacles [(x, y, width, height), ...]
        w_coll: weight for collision-avoidance cost
    Returns:
        reward (float)
    """
    # 1) Coverage gain: count new cells visited
    visited = set()
    cover_gain = 0
    for x_state in traj:
        i, j = shared_map.to_index(x_state[0], x_state[1])
        i = np.clip(i, 0, shared_map.grid_dimensions[0] - 1)
        j = np.clip(j, 0, shared_map.grid_dimensions[1] - 1)
        if shared_map.exploration_map[i, j] == 0 and (i, j) not in visited:
            cover_gain += 1
            visited.add((i, j))

    # 2) Target-tracking cost: distance from final position to target
    final_pos = np.array(traj[-1][:2])
    track_cost = np.linalg.norm(final_pos - np.array(target))

    # 3) Heading-angle cost: sum of angular error to target over trajectory
    heading_cost = 0.0
    for x_state in traj:
        theta = x_state[2]
        vec = np.array(target) - x_state[:2]
        theta_des = np.arctan2(vec[1], vec[0])
        err = np.abs(np.arctan2(np.sin(theta - theta_des), np.cos(theta - theta_des)))
        heading_cost += err

    # 4) Collision-avoidance cost: penalize proximity to other robots & obstacles
    coll_cost = 0.0
    for step, x_state in enumerate(traj):
        pos = x_state[:2]
        # other robots
        for other_pos in other_positions_traj[step]:
            d = np.linalg.norm(pos - other_pos)
            if d < d_min:
                coll_cost += (d_min - d)**2
        # obstacles
        for obs in obstacles:
            ox, oy, w, h = obs
            # distance from point to rectangle
            dx = max(ox - pos[0], 0, pos[0] - (ox + w))
            dy = max(oy - pos[1], 0, pos[1] - (oy + h))
            d_obs = np.hypot(dx, dy)
            if d_obs < d_min:
                coll_cost += (d_min - d_obs)**2

    # Combine terms
    reward = -(w_cov * cover_gain) \
           - (w_track * track_cost) \
           + (w_head * heading_cost) \
           + (w_coll * coll_cost)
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

    # static other-robots positions
    other_init = [r.position.copy() for r in robots if r.id != robot.id]

    # initialize best-J components so we always return 6 values
    best_J_coverage = 0.0
    best_J_tracking = 0.0
    best_J_heading = 0.0
    best_J_collsion = 0.0

    for _ in range(num_samples):
        # sample control sequence (v >= 0)
        u_seq = []
        for _ in range(horizon):
            v = abs(np.random.randn())
            omega = np.random.randn()
            u_seq.append(np.array([v, omega]))

        # simulate trajectory
        x_pred = robot.position.copy()
        traj = [x_pred.copy()]
        for u in u_seq:
            x_nom = nominal_dynamics(x_pred, u)
            if use_residual:
                delta, _ = robot.predict_residual(x_pred, u, shared_map)
                # apply residual as additive correction to nominal prediction
                x_next = nominal_dynamics(x_pred, 0*u)
            else:
                x_next = x_nom
            traj.append(x_next.copy())
            x_pred = x_next

        # other robots trajectory (static)
        others_traj = [[pos[:2] for pos in other_init] for _ in range(horizon + 1)]

        # compute reward
        J_total, J_coverage, J_tracking, J_heading, J_collsion = compute_reward(
            traj, others_traj, shared_map,
            robot.target, w_cov, w_track, w_head,
            d_min, obstacles, w_coll)

        if J_total > best_J:
            best_J = J_total
            best_u0 = u_seq[0]
            best_J_coverage = J_coverage
            best_J_tracking = J_tracking
            best_J_heading = J_heading
            best_J_collsion = J_collsion

    # fallback if all infeasible
    if best_J == -np.inf and robot.target is not None:
        Δ = np.array(robot.target) - robot.position[:2]
        θ_to = np.arctan2(Δ[1], Δ[0])
        u_fallback = np.array([0.2, 2.0 * (θ_to - robot.position[2])])
        # return fallback + placeholder costs (consistent shape)
        return u_fallback, -1e6, 0.0, 0.0, 0.0, 0.0

    return best_u0, best_J, best_J_coverage, best_J_tracking, best_J_heading, best_J_collsion


# -----------------------------
# Plotting Function (with SharedMap overlay)
# -----------------------------
def plot_scene(poses, targets, obstacles, shared_map=None):
    r.axes.set_xlim(-2, 2)
    r.axes.set_ylim(-2, 2)
    r.axes.set_title('Robot Path with Waypoints')
    r.axes.set_xlabel('X Coordinate')
    r.axes.set_ylabel('Y Coordinate')
    r.axes.axhline(0, color='black', linewidth=0.1, ls='--')
    r.axes.axvline(0, color='black', linewidth=0.1, ls='--')
    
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
        radius =  0.8 * (i / 5)
        circle = plt.Circle(center_comm, radius, color=communication_colors[i - 1],
                            alpha=0.01, edgecolor='black', linewidth=0.1)
        r.axes.add_patch(circle)
    r.axes.text(center_comm[0], center_comm[1] + 0.5 * 0.6, 'Communication Danger Zone',
                fontsize=10, ha='center', color='red')
    
    # Draw targets
    for target in targets:
        target_circle = plt.Circle(target, 0.05, color='red', edgecolor='black', linewidth=0.5)
        r.axes.add_patch(target_circle)
        r.axes.text(target[0], target[1] + 0.1, 'Target', fontsize=8, ha='center', color='red')
    
    # Draw obstacles for visualization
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
# Target Assignment using Shared Map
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
# Initialization of Robots and SharedMap
# -----------------------------
robots = [Robot(i, initial_positions[:, i], start=(0, 0), goal=(5, 5)) for i in range(NUM_ROBOTS)]
#print(initial_positions[:, 1], "initial_positions[:, 1]")

shared_map = SharedMap(GRID_SIZE)
shared_map.update_target_map(GRID_DOMAIN_X, GRID_DOMAIN_Y, CELLS_PER_METER_X, CELLS_PER_METER_Y, targets)
assignments = assign_targets_shared(shared_map, robots, targets, alpha=5, beta=50, d_max=0.5)
for robot in robots:
    if assignments[robot]:
        robot.target = assignments[robot][0]

# -----------------------------
# Simulation Loop
# -----------------------------
plt.ion()
velocities = np.zeros((2, NUM_ROBOTS))
# Initialize metric storage
cost_history = []             # will hold total cost per step per robot
cost_coverage = []
cost_tracking = []
cost_heading = []
cost_collsion = []
tracking_error_history = []   # will hold average tracking error per step
trajectory_history = {i: [] for i in range(NUM_ROBOTS)}  # record poses
comm_quality_history = {i: [] for i in range(NUM_ROBOTS)}
status_robot = {robot.id: [] for robot in robots}
trajectory_history[robot.id].append(robot.position[:2].copy())

csv_filename = 'metrics_baseline1.csv'
csv_file = open(csv_filename, 'w', newline='')
csv_writer = csv.writer(csv_file)

# Build header: step + per-robot columns
header = ['step']
per_robot_cols = ['x', 'y', 'comm', 'status', 'v_cmd', 'omega_cmd', 'J', 'J_coverage', 'J_tracking', 'J_heading', 'J_collision', 'tracking_error']
for rid in range(NUM_ROBOTS):
    for c in per_robot_cols:
        header.append(f'robot{rid}_{c}')
# add some aggregated columns
header += ['mean_tracking_error', 'num_targets_assigned']
csv_writer.writerow(header)



for step in range(140):
    # 1) Read poses and reset velocities
    poses = r.get_poses()  # (3 x NUM_ROBOTS)
    for i, robot in enumerate(robots):
        robot.position = np.array([poses[0, i], poses[1, i], poses[2, i]])
        trajectory_history[robot.id].append(robot.position[:2].copy())

    # 2) Update shared map
    center_comm = np.array([0.0, 0.0])
    shared_map.update_obstacle_map(obstacles)
    shared_map.update_comm_map(robots, center_comm)
    shared_map.update_target_map(GRID_DOMAIN_X, GRID_DOMAIN_Y, CELLS_PER_METER_X, CELLS_PER_METER_Y, targets)
    shared_map.update_exploration_map(robots, COMMUNICATION_THRESHOLD)

    #print(f"\nStep {step} — shared_map contents:")
    #pprint(vars(shared_map))

    # 3) Mode‐switching based on communication/adversary risk
    adaptive_communication(robots, center_comm, shared_map, COMMUNICATION_THRESHOLD)

    # 4) Re‐assign targets every 5 steps
    if step % 5 == 0:
        assignments = assign_targets_shared(
            shared_map, robots, targets,
            alpha=5, beta=50, d_max=0.5
        )
        for robot in robots:
            if assignments[robot]:
                robot.target = assignments[robot][0]
                #print(f"Step {step}: Robot {robot.id} assigned new target {robot.target}")
    per_step_values = {rid: {c: np.nan for c in per_robot_cols} for rid in range(NUM_ROBOTS)}
    step_tracking_errors = []


   # 5) Compute control for each robot with a target
    for i, robot in enumerate(robots):
        if not robot.target:
            continue
        
        comm_quality_history[robot.id].append(robot.communication_quality)

        # Branch on mode
        if robot.current_layer == "prediction":
            # full shooting‐MPC (with residuals)
            u_star, J, J_coverage, J_tracking, J_heading, J_collsion = local_mpc_control(
            robot,
            robots,
            shared_map,
            horizon=5,
            num_samples=50,
            w_cov=5000,        # coverage weight
            w_track=2000,      # target‐tracking weight
            w_head=1000,       # heading‐angle weight
            w_coll=2000,       # collision‐avoidance weight
            d_min=0.1,        # minimum safe distance
            obstacles=obstacles,
            use_residual=True
        )
            #u_star = [0, 0]
            robot.Status = 0

        else:
            # search mode: simple “go‐to‐target” P‐controller
            u_star, J, J_coverage, J_tracking, J_heading, J_collsion = local_mpc_control(
            robot,
            robots,
            shared_map,
            horizon=5,
            num_samples=50,
            w_cov=5000,        # coverage weight
            w_track=2000,      # target‐tracking weight
            w_head=1000,       # heading‐angle weight
            w_coll=2000,       # collision‐avoidance weight
            d_min=0.1,        # minimum safe distance
            obstacles=obstacles,
            use_residual=False
        )
            robot.Status = 1
        
        # convert to planar velocity + obstacle‐avoidance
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

        velocities[0, robot.id] = v_cmd
        velocities[1, robot.id] = omega_cmd

        mode_str = robot.current_layer.capitalize()
        #print(f"Robot {robot.id} ({mode_str} mode) → u = {u_star}, vel = {velocities[:, i]}")

        # log metrics
        cost_history.append(J)
        cost_coverage.append(J_coverage)
        cost_tracking.append(J_tracking)
        cost_heading.append(J_heading)
        cost_collsion.append(J_collsion)
        status_robot[robot.id].append(robot.Status)
        #print(status_robot, "status_robot")

        tracking_error_history.append(np.linalg.norm(robot.position[:2] - np.array(robot.target)))


        te = np.linalg.norm(robot.position[:2] - np.array(robot.target))
        tracking_error_history.append(te)
        step_tracking_errors.append(te)

        # store per-robot values for CSV
        per_step_values[robot.id]['x'] = robot.position[0]
        per_step_values[robot.id]['y'] = robot.position[1]
        per_step_values[robot.id]['comm'] = robot.communication_quality
        per_step_values[robot.id]['status'] = robot.Status
        per_step_values[robot.id]['v_cmd'] = v_cmd
        per_step_values[robot.id]['omega_cmd'] = omega_cmd
        per_step_values[robot.id]['J'] = J
        per_step_values[robot.id]['J_coverage'] = J_coverage
        per_step_values[robot.id]['J_tracking'] = J_tracking
        per_step_values[robot.id]['J_heading'] = J_heading
        per_step_values[robot.id]['J_collision'] = J_collsion
        per_step_values[robot.id]['tracking_error'] = te

    # 6) Send to Robotarium, plot, and step
    # Write CSV row for this step
    row = [step]
    for rid in range(NUM_ROBOTS):
        for c in per_robot_cols:
            val = per_step_values[rid].get(c, np.nan)
            # ensure scalar
            if isinstance(val, np.ndarray):
                val = float(val[0]) if val.size > 0 else np.nan
            row.append(val)
    mean_te = float(np.nanmean(step_tracking_errors)) if len(step_tracking_errors) > 0 else np.nan
    n_targets = sum(1 for robot in robots if robot.target is not None)
    row += [mean_te, n_targets]
    csv_writer.writerow(row)

    # 6) Send to Robotarium, plot, and step
    r.set_velocities(np.arange(NUM_ROBOTS), velocities)
    plot_scene(poses, targets, obstacles, shared_map)
    r.step()
    plt.pause(0.01)

r.call_at_scripts_end()

# Smoothing helper: moving average
window = 10
def smooth(data): return _np.convolve(data, _np.ones(window)/window, mode='valid')

# Plot communication quality per robot
plt.figure(figsize=(10, 6))
for i, q_hist in comm_quality_history.items():
    plt.plot(q_hist, label=f'Robot {i}')
plt.title('Communication Quality per Robot Over Time')
plt.xlabel('Simulation Step')
plt.ylabel('Communication Quality')
plt.legend()
plt.grid(True)
plt.show()

# Plot smoothed cost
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
plt.savefig('cost_components.png')


window_err = 10
def smooth_err(data): return _np.convolve(data, _np.ones(window_err)/window_err, mode='valid')
plt.figure()
steps_e = _np.arange(len(tracking_error_history))
plt.plot(_np.arange(len(smooth_err(tracking_error_history))) + window_err//2, smooth_err(tracking_error_history), label='Tracking Error')
plt.title('Tracking Error')
plt.xlabel('Step')
plt.ylabel('Error (m)')
plt.legend()
plt.grid(True)
plt.savefig('tracking_error.png')

plt.figure(figsize=(10, 6))

# Plot the status history for each robot using its own list from the dictionary
for robot_id, statuses in status_robot.items():
    steps = np.arange(len(statuses))  # Simulation steps as x-axis
    plt.plot(steps, statuses, marker='o', markersize=4, label=f'Robot {robot_id}')

plt.xlabel('Simulation Step')
plt.ylabel('Status (0 = Prediction, 1 = Search)')
plt.title('Robot Status Over Simulation Steps')
plt.legend()
plt.grid(True)
plt.show()

# Plot 2D trajectories of all robots
plt.figure(figsize=(8, 6))
for robot_id, traj in trajectory_history.items():
    traj = np.array(traj)
    plt.plot(traj[:, 0], traj[:, 1], label=f'Robot {robot_id}')
    plt.plot(traj[0, 0], traj[0, 1], 'go')  # Start point
    plt.plot(traj[-1, 0], traj[-1, 1], 'rx')  # End point

# Add targets and obstacles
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



input("Press Enter to close...")  # Pause until user input
