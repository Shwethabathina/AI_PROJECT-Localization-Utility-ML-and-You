import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
import random
from collections import deque
import pickle

# cap every trial at 1000 moves
MAX_MOVES = 1000

# Load data
df = pd.read_csv('results_engineered.csv')
print("Loaded dataframe shape:", df.shape)
print(df.head())

# Prepare X and y
X = df[['L_size', 'mean_x', 'mean_y', 'std_x', 'std_y', 'max_dist']].values.astype(np.float32)
y = df['avg_moves'].values.astype(np.float32).reshape(-1, 1)
print("Feature matrix X shape:", X.shape)
print("Target vector y shape:", y.shape)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Standardize
scaler_X = StandardScaler()
scaler_y = StandardScaler()
X_train = scaler_X.fit_transform(X_train)
X_test  = scaler_X.transform(X_test)
pickle.dump((scaler_X, scaler_y), open("scaler_sec3_new.pkl", "wb"))
print("Scaler expects:", scaler_X.n_features_in_, "features")

# DataLoaders
train_ds = torch.utils.data.TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
test_ds  = torch.utils.data.TensorDataset(torch.from_numpy(X_test),  torch.from_numpy(y_test))
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=16, shuffle=True)
test_loader  = torch.utils.data.DataLoader(test_ds,  batch_size=16)

# Grid parameters
n = 30
ship = [[0]*(n+2) for _ in range(n+2)]
openCells = []
canChange = []

def checkValidChoices():
    i = 0
    while i < len(canChange):
        x,y = canChange[i]
        cnt = sum(ship[x+dx][y+dy] for dx,dy in [(-1,0),(1,0),(0,-1),(0,1)])
        if cnt > 1:
            canChange.pop(i)
        else:
            i += 1

def generate_map():
    global ship, openCells, canChange
    ship[:] = [[0]*(n+2) for _ in range(n+2)]
    openCells.clear(); canChange.clear()
    x = random.randint(1, n); y = random.randint(1, n)
    ship[x][y] = 1; openCells.append((x, y))
    for dx,dy in [(-1,0),(1,0),(0,-1),(0,1)]:
        nx, ny = x+dx, y+dy
        if 1<=nx<=n and 1<=ny<=n:
            canChange.append((nx, ny))
    while canChange:
        cx,cy = canChange.pop(random.randrange(len(canChange)))
        if ship[cx][cy]: continue
        ship[cx][cy] = 1; openCells.append((cx, cy))
        for dx,dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            nx, ny = cx+dx, cy+dy
            if 1<=nx<=n and 1<=ny<=n and not ship[nx][ny] and (nx,ny) not in canChange:
                canChange.append((nx,ny))
        checkValidChoices()

def open_half_dead_ends():
    dead = []
    for i in range(1,n+1):
        for j in range(1,n+1):
            if ship[i][j]:
                cnt = sum(ship[i+dx][j+dy] for dx,dy in [(-1,0),(1,0),(0,-1),(0,1)])
                if cnt == 1:
                    dead.append((i,j))
    keep = len(dead)//2
    while len(dead) > keep:
        cx,cy = dead.pop(random.randrange(len(dead)))
        neigh = [(cx+dx,cy+dy) for dx,dy in [(-1,0),(1,0),(0,-1),(0,1)]
                 if 1<=cx+dx<=n and 1<=cy+dy<=n and not ship[cx+dx][cy+dy]]
        if neigh:
            nx,ny = random.choice(neigh)
            ship[nx][ny] = 1; openCells.append((nx,ny))

# Movement deltas
deltas = {'up':(-1,0),'down':(1,0),'left':(0,-1),'right':(0,1)}

def update_location_set(L, direction):
    dx,dy = deltas[direction]
    newL = set()
    for x,y in L:
        nx,ny = x+dx, y+dy
        if 1<=nx<=n and 1<=ny<=n and ship[nx][ny]==1:
            newL.add((nx,ny))
        else:
            newL.add((x,y))
    return newL

def bfs_shortest_path(start, goal):
    queue = deque([[start]])
    seen = {start}
    while queue:
        path = queue.popleft()
        x,y = path[-1]
        if (x,y)==goal:
            return path
        for dx,dy in [(0,1),(0,-1),(1,0),(-1,0)]:
            nx,ny = x+dx, y+dy
            if (1<=nx<=n and 1<=ny<=n and (nx,ny) in openCells and (nx,ny) not in seen):
                seen.add((nx,ny))
                queue.append(path+[(nx,ny)])
    return []

def find_targets():
    targs = []
    for x,y in openCells:
        nbrs = [(x+dx,y+dy) for dx,dy in deltas.values()
                if 1<=x+dx<=n and 1<=y+dy<=n and ship[x+dx][y+dy]]
        if len(nbrs)==1:
            targs.append((x,y))
    return targs

# Regression model for Section 3
class RegressionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x)

# Load trained Section 3 model
scaler_X, scaler_y = pickle.load(open("scaler_sec3_new.pkl", "rb"))
net = RegressionModel()
net.load_state_dict(torch.load("best_model.pt"))
net.eval()

def compute_features(L):
    xs = [x for x, y in L]
    ys = [y for x, y in L]
    L_size = len(xs)
    mean_x = np.mean(xs) if xs else 0
    mean_y = np.mean(ys) if ys else 0
    std_x = np.std(xs) if xs else 0
    std_y = np.std(ys) if ys else 0
    max_dist = 0
    for i in range(len(xs)):
        for j in range(i+1, len(xs)):
            dist = abs(xs[i] - xs[j]) + abs(ys[i] - ys[j])
            max_dist = max(max_dist, dist)
    return [L_size, mean_x, mean_y, std_x, std_y, max_dist]

def predict_cost(L):
    features = np.array(compute_features(L), dtype=np.float32).reshape(1, -1)
    scaled = scaler_X.transform(features)
    with torch.no_grad():
        pred = net(torch.from_numpy(scaled)).item()
    return pred

def choose_best_first_move(L):
    costs = {}
    for move in deltas.keys():
        Lnext = update_location_set(L, move)
        costs[move] = predict_cost(Lnext)
    return min(costs, key=costs.get)

# π₁ trial
def run_trial_pi1(L0, target):
    L = set(L0)
    moves = 0

    if len(L) > 1:
        best_move = choose_best_first_move(L)
        L = update_location_set(L, best_move)
        moves += 1

    while len(L) > 1 and moves < MAX_MOVES:
        start = random.choice(list(L))
        path = bfs_shortest_path(start, target)
        for (cx, cy), (nx, ny) in zip(path, path[1:]):
            if moves >= MAX_MOVES:
                break
            if nx == cx-1: d = 'up'
            elif nx == cx+1: d = 'down'
            elif ny == cy-1: d = 'left'
            else: d = 'right'
            L = update_location_set(L, d)
            moves += 1
            if len(L) == 1:
                break
        else:
            continue
        break

    return moves

# Load Section 4 model
scaler_X, scaler_y = pickle.load(open("scaler_sec4.pkl", "rb"))
model_C1 = RegressionModel()
model_C1.load_state_dict(torch.load("C_hat_1_NN_sec4.pth"))
model_C1.eval()

def predict_C1_cost(L):
    feat = compute_features(L)
    feat_scaled = scaler_X.transform([feat])
    with torch.no_grad():
        return model_C1(torch.from_numpy(feat_scaled).float()).item()

def choose_best_move_pi2(L):
    costs = {}
    for move in deltas.keys():
        Lnext = update_location_set(L, move)
        costs[move] = predict_C1_cost(Lnext)
    return min(costs, key=costs.get)

# π₂ trial
def run_trial_pi2(L0, target):
    L = set(L0)
    moves = 0

    while len(L) > 5 and moves < MAX_MOVES:
        best_move = choose_best_move_pi2(L)
        Lnext = update_location_set(L, best_move)
        if Lnext == L:
            break
        L = Lnext
        moves += 1

    while len(L) > 1 and moves < MAX_MOVES:
        start = random.choice(list(L))
        path = bfs_shortest_path(start, target)
        if not path:
            moves += 100
            break
        for (cx, cy), (nx, ny) in zip(path, path[1:]):
            if moves >= MAX_MOVES:
                break
            if nx == cx-1: d = 'up'
            elif nx == cx+1: d = 'down'
            elif ny == cy-1: d = 'left'
            else: d = 'right'
            L = update_location_set(L, d)
            moves += 1
            if len(L) == 1:
                break
        else:
            continue
        break

    return moves

# General πₖ trial
def choose_best_move(L, model, scaler):
    costs = {}
    for move in deltas.keys():
        Lnext = update_location_set(L, move)
        if Lnext == L:
            costs[move] = float('inf')
        else:
            feat = compute_features(Lnext)
            feat_scaled = scaler.transform([feat])
            with torch.no_grad():
                costs[move] = model(torch.from_numpy(feat_scaled).float()).item()
    if all(v == float('inf') for v in costs.values()):
        return random.choice(list(deltas.keys()))
    return min(costs, key=costs.get)

def run_trial(L0, target, model, scaler):
    L = set(L0)
    moves = 0

    while len(L) > 5 and moves < MAX_MOVES:
        best_move = choose_best_move(L, model, scaler)
        Lnext = update_location_set(L, best_move)
        if Lnext == L:
            break
        L = Lnext
        moves += 1

    while len(L) > 1 and moves < MAX_MOVES:
        start = random.choice(list(L))
        path = bfs_shortest_path(start, target)
        if not path:
            moves += 100
            break
        for (cx, cy), (nx, ny) in zip(path, path[1:]):
            if moves >= MAX_MOVES:
                break
            if nx == cx-1: d = 'up'
            elif nx == cx+1: d = 'down'
            elif ny == cy-1: d = 'left'
            else: d = 'right'
            L = update_location_set(L, d)
            moves += 1
            if len(L) == 1:
                break
        else:
            continue
        break

    return moves

# Example map & run
generate_map()
open_half_dead_ends()
target = random.choice(openCells)

# Reinforcement loop to generate π₃, π₄, π₅...
TRIALS_PER_SIZE = 100
maxL = len(openCells)
sizes = sorted(set(list(np.linspace(1, maxL, 50).astype(int))))

current_model = model_C1
current_scaler = scaler_X

for k in range(2, 5):
    print(f"\n--- Running policy π{k} ---")
    data = []
    for size in sizes:
        for _ in range(TRIALS_PER_SIZE):
            L0 = set(random.sample(openCells, size))
            moves = run_trial(L0, target, current_model, current_scaler)
            feats = compute_features(L0)
            data.append(feats + [moves])
    df_k = pd.DataFrame(data, columns=['L_size','mean_x','mean_y','std_x','std_y','max_dist','avg_moves'])
    df_k.to_csv(f"results_section5_pi{k}.csv", index=False)
    # retrain
    def train_new_cost_model(dataframe):
        X = dataframe[['L_size','mean_x','mean_y','std_x','std_y','max_dist']].values.astype(np.float32)
        y = dataframe['avg_moves'].values.astype(np.float32).reshape(-1,1)
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        model = RegressionModel()
        opt = optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        for epoch in range(300):
            model.train()
            opt.zero_grad()
            preds = model(torch.from_numpy(Xs))
            loss = loss_fn(preds, torch.from_numpy(y))
            loss.backward()
            opt.step()
        model.eval()
        return model, scaler
    current_model, current_scaler = train_new_cost_model(df_k)
    torch.save(current_model.state_dict(), f"C_hat_{k+1}_NN_sec5.pth")
    pickle.dump((current_scaler, scaler_y), open(f"scaler_sec5_pi{k+1}.pkl", "wb"))

# Plotting
df_pi0 = pd.read_csv("results.csv")
df_pi1 = pd.read_csv("results_section4_pi1.csv")

plt.plot(df_pi0["L_size"], df_pi0["avg_moves"], label="π₀")
plt.plot(df_pi1["L_size"], df_pi1["avg_moves_pi1"], label="π₁")
for k in range(2, 5):
    df_pi = pd.read_csv(f"results_section5_pi{k}.csv")
    plt.plot(df_pi["L_size"], df_pi["avg_moves"], label=f"π{k}")

plt.xlabel("|L|")
plt.ylabel("Average Moves")
plt.legend()
plt.grid(True)
plt.title("Policy Performance: π₀ to π₅")
plt.show()
