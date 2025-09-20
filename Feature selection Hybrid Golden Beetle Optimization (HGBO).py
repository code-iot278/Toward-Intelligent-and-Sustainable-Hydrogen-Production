import pandas as pd
import numpy as np

# -------------------------------
# 1. Load CSV
# -------------------------------
input_file = "hydrogen_production_features_full.csv"
df = pd.read_csv(input_file)

# Ensure Catalyst_Name exists
if 'Catalyst_Name' not in df.columns:
    raise ValueError("Catalyst_Name column is missing!")

# Numeric columns for optimization
numeric_cols = ['Temperature (°C)','Pressure (bar)','Reaction_Time (min)',
                'Conversion (%)','Selectivity (%)','Yield_H2 (mmol/g_cat/h)','Stability (h)','Byproducts (%)']

X = df[numeric_cols].values

# -------------------------------
# 2. Objective function
# -------------------------------
def obj_func(x):
    return np.sum(x**2)  # example objective
# -------------------------------
# 2. HGBO Class (Hybrid GJO + DBO)
# -------------------------------
class HGBO:
    def __init__(self, obj_func, dim, n_agents=30, max_iter=50, lb=None, ub=None):
        self.obj_func = obj_func
        self.dim = dim
        self.n_agents = n_agents
        self.max_iter = max_iter
        self.lb = lb if lb is not None else np.zeros(dim)
        self.ub = ub if ub is not None else np.ones(dim)
        self.positions = np.random.uniform(self.lb, self.ub, (n_agents, dim))
        self.fitness = np.array([obj_func(pos) for pos in self.positions])
        self.best_idx = np.argmin(self.fitness)
        self.best_pos = self.positions[self.best_idx].copy()
        self.best_fit = self.fitness[self.best_idx]

    # Exploration (Golden Jackal Optimization)
    def golden_jackal_update(self, pos, best_pos):
        r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
        new_pos = pos + r1 * (best_pos - r2 * pos)
        return np.clip(new_pos, self.lb, self.ub)

    # Exploitation (Dung Beetle Optimizer)
    def dung_beetle_update(self, pos, best_pos):
        r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
        new_pos = pos + r1 * (best_pos - pos) + r2 * (pos - best_pos)
        return np.clip(new_pos, self.lb, self.ub)

    # Main optimization loop
    def optimize(self):
        for _ in range(self.max_iter):
            for i in range(self.n_agents):
                if np.random.rand() < 0.5:
                    self.positions[i] = self.golden_jackal_update(self.positions[i], self.best_pos)
                else:
                    self.positions[i] = self.dung_beetle_update(self.positions[i], self.best_pos)
                self.fitness[i] = self.obj_func(self.positions[i])
            best_idx = np.argmin(self.fitness)
            if self.fitness[best_idx] < self.best_fit:
                self.best_fit = self.fitness[best_idx]
                self.best_pos = self.positions[best_idx].copy()
        return self.best_pos, self.best_fit, self.positions, self.fitness

# -------------------------------
# 3. Objective function (example)
# -------------------------------
def obj_func(x):
    # Example: minimize sum-of-squares
    return np.sum(x**2)

# -------------------------------
# 4. Run HGBO
# -------------------------------
dim = X.shape[1]
hgbo = HGBO(obj_func, dim, n_agents=30, max_iter=50, lb=np.min(X, axis=0), ub=np.max(X, axis=0))
best_pos, best_fit, all_positions, all_fitness = hgbo.optimize()
# -------------------------------
# 3. Compute fitness for each row
# -------------------------------
fitness = np.apply_along_axis(obj_func, 1, X)

# -------------------------------
# 4. VIKOR ranking (using all rows)
# -------------------------------
def vikor(decision_matrix, weights, criteria):
    decision_matrix = np.array(decision_matrix)
    weights = np.array(weights)
    criteria = np.array(criteria)
    f_star = np.max(decision_matrix, axis=0)*criteria + np.min(decision_matrix, axis=0)*(1-criteria)
    f_minus = np.min(decision_matrix, axis=0)*criteria + np.max(decision_matrix, axis=0)*(1-criteria)
    
    S = np.sum(weights * (f_star - decision_matrix)/(f_star - f_minus + 1e-12), axis=1)
    R = np.max(weights * (f_star - decision_matrix)/(f_star - f_minus + 1e-12), axis=1)
    v = 0.5
    Q = v*(S - np.min(S))/(np.max(S)-np.min(S)+1e-12) + (1-v)*(R - np.min(R))/(np.max(R)-np.min(R)+1e-12)
    ranking = np.argsort(Q)
    return Q, ranking

dim = X.shape[1]
weights = [1/dim]*dim
criteria = [1]*dim  # all benefit
Q, ranking = vikor(X, weights, criteria)

# -------------------------------
# 5. Prepare selected columns for output
# -------------------------------
selected_columns = numeric_cols + ['Catalyst_Name']
results = df[selected_columns].copy()
results['HGBO_Fitness'] = fitness
results['VIKOR_Score'] = Q
results['VIKOR_Rank'] = ranking + 1  # 1 = best

# -------------------------------
# 6. Save results
# -------------------------------
results.to_csv("hgbo_vikor_selected_columns.csv", index=False)
print("Results saved to hgbo_vikor_selected_columns.csv")
results