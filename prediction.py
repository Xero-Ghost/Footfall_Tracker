"""
Traffic Demand Prediction System (SQLite Version)
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
import itertools

DB_PATH = "traffic_data.db"
TRAIN_TABLE = "train_data"
TEST_TABLE = "test_data"
SUBMISSION_TABLE = "submission"


def init_database(train_csv_path="train.csv", test_csv_path="test.csv", db_path=DB_PATH):
    """
    CSV files ko SQLite database me import karta hai.
    """
    print("Creating / updating SQLite database...")
    train_df = pd.read_csv(train_csv_path)
    test_df = pd.read_csv(test_csv_path)

    with sqlite3.connect(db_path) as conn:
        train_df.to_sql(TRAIN_TABLE, conn, if_exists="replace", index=False)
        test_df.to_sql(TEST_TABLE, conn, if_exists="replace", index=False)

    print(f"Database ready: {db_path}")
    print(f"Tables created: {TRAIN_TABLE}, {TEST_TABLE}")


def load_data_from_database(db_path=DB_PATH):
    """
    SQLite database se train aur test data load karta hai.
    """
    with sqlite3.connect(db_path) as conn:
        train_df = pd.read_sql_query(f"SELECT * FROM {TRAIN_TABLE}", conn)
        test_df = pd.read_sql_query(f"SELECT * FROM {TEST_TABLE}", conn)

    return train_df, test_df


def preprocess_data(train_df, test_df):
    print("Starting data preprocessing...")

    train_df = train_df.copy()
    test_df = test_df.copy()

    # 1. Fill missing numerical values with median
    num_cols = ['day', 'NumberofLanes', 'Temperature']
    for col in num_cols:
        if col in train_df.columns:
            median_val = train_df[col].median()
            train_df[col] = train_df[col].fillna(median_val)
            test_df[col] = test_df[col].fillna(median_val)

    # 2. Handle geohash
    print("Processing geohash and spatial features...")

    def decode_geohash(gh):
        if pd.isna(gh):
            return 0.0, 0.0
        lat, lon = pgh.decode(gh)
        return lat, lon

    train_df['lat'], train_df['lon'] = zip(*train_df['geohash'].apply(decode_geohash))
    test_df['lat'], test_df['lon'] = zip(*test_df['geohash'].apply(decode_geohash))

    # Spatial KNN demand coefficient
    knn = KNeighborsRegressor(n_neighbors=5, weights='distance')
    knn.fit(train_df[['lat', 'lon']], train_df['demand'])

    train_df['demand_relation_coefficient_according_to_spatial_position'] = knn.predict(train_df[['lat', 'lon']])
    test_df['demand_relation_coefficient_according_to_spatial_position'] = knn.predict(test_df[['lat', 'lon']])

    # Drop geohash
    train_df = train_df.drop(columns=['geohash'])
    test_df = test_df.drop(columns=['geohash'])

    # 3. Handle time (timestamp -> hour, minute)
    print("Processing timestamp...")

    def parse_time(ts):
        if pd.isna(ts):
            return 0, 0
        parts = str(ts).split(':')
        if len(parts) == 2:
            return int(parts[0]), int(parts[1])
        return 0, 0

    train_df['hour'], train_df['minute'] = zip(*train_df['timestamp'].apply(parse_time))
    test_df['hour'], test_df['minute'] = zip(*test_df['timestamp'].apply(parse_time))

    # Drop timestamp
    train_df = train_df.drop(columns=['timestamp'])
    test_df = test_df.drop(columns=['timestamp'])

    # 4. Categorical handling
    print("Processing categorical states...")
    cat_cols = ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather']

    for col in cat_cols:
        train_df[col] = train_df[col].fillna('Unknown')
        test_df[col] = test_df[col].fillna('Unknown')

        unique_states = train_df[col].unique()
        state_map = {state: i + 1 for i, state in enumerate(unique_states)}
        max_state = len(state_map)

        train_df[col] = train_df[col].map(state_map)
        test_df[col] = test_df[col].apply(lambda x: state_map.get(x, max_state + 1))

    print("Preprocessing complete.")
    return train_df, test_df


class CustomGradientDescentRegressor:
    def __init__(self, learning_rate=0.01, epochs=1000, batch_size=256):
        self.lr = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.weights = None
        self.bias = 0.0

# --- geohash ---
import pygeohash as gh

# ===========================================================================
# CONFIGURATION
# ===========================================================================
DATA_DIR = "."
DB_FILE = os.path.join(DATA_DIR, "traffic_system.db")

# Path to the source CSVs (used only once to populate the DB)
TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
TEST_CSV = os.path.join(DATA_DIR, "test.csv")

SPATIAL_K = 5          # K nearest neighbours for spatial graph
VAL_FRACTION = 0.2     # validation split ratio
RANDOM_SEED = 42

# PCA variance threshold
PCA_VARIANCE_THRESHOLD = 0.995

np.random.seed(RANDOM_SEED)

# ===========================================================================
# DATABASE INITIALIZATION
# ===========================================================================
def setup_database():
    """Reads the CSV files once and creates SQLite tables for them."""
    print("=" * 70)
    print("PHASE 0 -- DATABASE INITIALIZATION")
    print("=" * 70)

    conn = sqlite3.connect(DB_FILE)

    if os.path.exists(TRAIN_CSV):
        train_df = pd.read_csv(TRAIN_CSV)
        train_df.to_sql("train_data", conn, if_exists="replace", index=False)
        print(f"  [DB] Loaded {TRAIN_CSV} into table 'train_data'")
    else:
        print(f"  [WARNING] {TRAIN_CSV} not found! Hoping 'train_data' table already exists in DB.")

    if os.path.exists(TEST_CSV):
        test_df = pd.read_csv(TEST_CSV)
        test_df.to_sql("test_data", conn, if_exists="replace", index=False)
        print(f"  [DB] Loaded {TEST_CSV} into table 'test_data'")
    else:
        print(f"  [WARNING] {TEST_CSV} not found! Hoping 'test_data' table already exists in DB.")

    conn.close()

# ===========================================================================
# PURE NUMPY UTILITIES (no sklearn dependency)
# ===========================================================================
class NumpyStandardScaler:
    """Pure NumPy StandardScaler: z = (x - mean) / std."""

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)
        self.std_[self.std_ < 1e-12] = 1.0  # avoid division by zero
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)


def numpy_r2_score(y_true, y_pred):
    """Pure NumPy R2 score calculation."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot < 1e-15:
        return 0.0
    return 1.0 - ss_res / ss_tot


class NumpyPCA:
    """Pure NumPy PCA using SVD."""

    def __init__(self, n_components=None):
        self.n_components = n_components
        self.components_ = None
        self.explained_variance_ratio_ = None
        self.mean_ = None

    def fit(self, X):
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_
        # Economy SVD
        U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
        explained_var = (S ** 2) / (X.shape[0] - 1)
        total_var = np.sum(explained_var)
        self.explained_variance_ratio_ = explained_var / total_var
        if self.n_components is not None:
            self.components_ = Vt[:self.n_components]
            self.explained_variance_ratio_ = self.explained_variance_ratio_[:self.n_components]
        else:
            self.components_ = Vt
        return self

    def transform(self, X):
        X_centered = X - self.mean_
        return X_centered @ self.components_.T

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)


# ===========================================================================
# PHASE 1 -- DATA CLEANING & FEATURE ENGINEERING
# ===========================================================================
def load_data():
    """Load train and test data directly from the SQLite database."""
    print()
    print("=" * 70)
    print("PHASE 1 -- DATA CLEANING & FEATURE ENGINEERING")
    print("=" * 70)

    conn = sqlite3.connect(DB_FILE)
    train = pd.read_sql_query("SELECT * FROM train_data", conn)
    test = pd.read_sql_query("SELECT * FROM test_data", conn)
    conn.close()

    print(f"  Loaded train from DB: {train.shape}, test: {test.shape}")
    return train, test


def clean_numerical(df, col, fill_value):
    """Fill NaN in a numerical column with the given fill value."""
    n_missing = df[col].isna().sum()
    if n_missing > 0:
        df[col] = df[col].fillna(fill_value)
        print(f"    {col}: filled {n_missing} NaNs with median={fill_value:.4f}")
    return df


def encode_categorical_states(train, test):
    """
    Assign integer node IDs to each categorical state.
    Unknown / NaN states get max_known_id + 1.
    """
    state_maps = {}
    for col in ["Weather", "RoadType"]:
        known = sorted(train[col].dropna().unique().tolist())
        mapping = {state: idx for idx, state in enumerate(known)}
        unknown_id = len(known)
        mapping["Unknown"] = unknown_id
        state_maps[col] = mapping
        print(f"    {col} state map: {mapping}")
        new_col = f"{col}_state"
        for df in [train, test]:
            df[col] = df[col].fillna("Unknown")
            df[new_col] = df[col].map(mapping).astype(int)
    return train, test, state_maps


def encode_binary_columns(train, test):
    """Encode binary string columns to 0/1 integers."""
    binary_maps = {
        "LargeVehicles": {"Not Allowed": 0, "Allowed": 1},
        "Landmarks": {"No": 0, "Yes": 1},
    }
    for col, mapping in binary_maps.items():
        for df in [train, test]:
            df[col] = df[col].map(mapping).astype(int)
        print(f"    {col}: encoded as {mapping}")
    return train, test


def extract_time_features(train, test):
    """Parse timestamp 'H:MM' -> hour, minute columns. Remove timestamp."""
    for df in [train, test]:
        parts = df["timestamp"].astype(str).str.split(":", expand=True)
        df["hour"] = parts[0].astype(int)
        df["minute"] = parts[1].astype(int)
        df.drop(columns=["timestamp"], inplace=True)
    print("    timestamp -> hour + minute (timestamp column removed)")
    return train, test


def decode_geohashes(train, test):
    """Decode geohash -> latitude, longitude."""
    for df in [train, test]:
        coords = df["geohash"].apply(lambda g: gh.decode(g))
        df["latitude"] = coords.apply(lambda c: c.latitude)
        df["longitude"] = coords.apply(lambda c: c.longitude)
    print("    geohash -> latitude + longitude")
    return train, test


def build_spatial_graph(train, test):
    """
    Phase 2: Build KNN spatial graph from unique geohash locations.
    Compute spatial_demand_coeff = inverse-distance-weighted avg demand of K nearest neighbours.
    """
    print()
    print("=" * 70)
    print("PHASE 2 -- SPATIAL GRAPH SYSTEM (KNN)")
    print("=" * 70)

    loc_stats = train.groupby("geohash").agg(
        lat=("latitude", "first"),
        lon=("longitude", "first"),
        mean_demand=("demand", "mean"),
    ).reset_index()
    print(f"  Location nodes: {len(loc_stats)}")

    coords_rad = np.deg2rad(loc_stats[["lat", "lon"]].values)
    tree = BallTree(coords_rad, metric="haversine")

    k_query = min(SPATIAL_K + 1, len(loc_stats))
    distances, indices = tree.query(coords_rad, k=k_query)

    spatial_coeffs = {}
    earth_r = 6371.0

    for i in range(len(loc_stats)):
        gh_val = loc_stats.iloc[i]["geohash"]
        neighbour_demands = []
        inv_weights = []
        for j in range(1, k_query):
            dist_km = distances[i, j] * earth_r
            if dist_km < 1e-6:
                dist_km = 1e-6
            nd = loc_stats.iloc[indices[i, j]]["mean_demand"]
            w = 1.0 / dist_km
            neighbour_demands.append(nd * w)
            inv_weights.append(w)
        if inv_weights:
            spatial_coeffs[gh_val] = sum(neighbour_demands) / sum(inv_weights)
        else:
            spatial_coeffs[gh_val] = loc_stats.iloc[i]["mean_demand"]

    print(f"  Spatial demand coefficients computed for {len(spatial_coeffs)} locations")

    for df in [train, test]:
        df["spatial_demand_coeff"] = df["geohash"].map(spatial_coeffs)

    unmapped_mask = test["spatial_demand_coeff"].isna()
    n_unmapped = unmapped_mask.sum()
    if n_unmapped > 0:
        print(f"  Mapping {n_unmapped} unseen test geohashes to nearest known location")
        unmapped_coords = np.deg2rad(test.loc[unmapped_mask, ["latitude", "longitude"]].values)
        nn_dist, nn_idx = tree.query(unmapped_coords, k=1)
        for idx_pos, df_idx in enumerate(test.index[unmapped_mask]):
            nearest_gh = loc_stats.iloc[nn_idx[idx_pos, 0]]["geohash"]
            test.loc[df_idx, "spatial_demand_coeff"] = spatial_coeffs[nearest_gh]

    for df in [train, test]:
        df.drop(columns=["geohash"], inplace=True)

    print("  geohash column removed (replaced by lat, lon, spatial_demand_coeff)")
    return train, test


def run_data_cleaning():
    """Execute full Phase 1 + Phase 2 pipeline."""
    train, test = load_data()

    print()
    print("  [Numerical cleaning]")
    temp_median = train["Temperature"].median()
    lanes_median = train["NumberofLanes"].median()
    for df in [train, test]:
        clean_numerical(df, "Temperature", temp_median)
        clean_numerical(df, "NumberofLanes", lanes_median)

    print()
    print("  [Binary encoding]")
    train, test = encode_binary_columns(train, test)

    print()
    print("  [Categorical state encoding]")
    train, test, state_maps = encode_categorical_states(train, test)

    print()
    print("  [Time features]")
    train, test = extract_time_features(train, test)

    print()
    print("  [Geohash decoding]")
    train, test = decode_geohashes(train, test)

    train, test = build_spatial_graph(train, test)

    for col in ["Weather", "RoadType"]:
        for df in [train, test]:
            if col in df.columns:
                df.drop(columns=[col], inplace=True)

    # Save cleaned data to database tables instead of CSV files
    conn = sqlite3.connect(DB_FILE)
    train.to_sql("cleaned_train_data", conn, if_exists="replace", index=False)
    test.to_sql("cleaned_test_data", conn, if_exists="replace", index=False)
    conn.close()

    print(f"\n  Saved to DB table 'cleaned_train_data': {train.shape}")
    print(f"  Saved to DB table 'cleaned_test_data': {test.shape}")
    print(f"  Train columns: {list(train.columns)}")
    print(f"  Test columns:  {list(test.columns)}")

    return train, test, state_maps


# ===========================================================================
# PHASE 3 -- RELATIONAL FEATURE GRAPH  C(x, 2) cross-feature interactions
# ===========================================================================
def build_relation_features(X_df, feature_cols, verbose=True):
    """
    Build C(n,2) pairwise interaction features from the cleaned feature columns.
    Each interaction = col_A * col_B  (element-wise multiplication).
    """
    relation_cols = []
    pairs = list(combinations(feature_cols, 2))
    if verbose:
        print()
        print("=" * 70)
        print("PHASE 3 -- RELATIONAL FEATURE GRAPH")
        print("=" * 70)
        print(f"  Base features: {len(feature_cols)}")
        print(f"  C({len(feature_cols)}, 2) = {len(pairs)} cross-feature relations")

    X_out = X_df.copy()
    for col_a, col_b in pairs:
        rel_name = f"rel__{col_a}_x_{col_b}"
        X_out[rel_name] = X_out[col_a].values * X_out[col_b].values
        relation_cols.append(rel_name)

    if verbose:
        print(f"  Total features after relations: {len(feature_cols) + len(relation_cols)}")
    return X_out, relation_cols


# ===========================================================================
# PHASE 4 -- CUSTOM GRAPH-BASED RELATIONAL DEMAND MODEL
#             Pure NumPy Multi-Layer Neural Network with Adam Optimizer
# ===========================================================================
class RelationalGraphDemandModel:
    """
    Pure NumPy multi-layer neural network for demand prediction.

    Architecture:
      Input(78) -> Dense(256, ReLU) -> Dense(128, ReLU) -> Dense(64, ReLU) -> Dense(1, linear)

    Features:
      - He initialization for weights
      - Adam optimizer (per-parameter adaptive learning rates)
      - Mini-batch training
      - L2 regularization
      - Gradient clipping
      - Early stopping with patience
      - Built-in standardization (pure NumPy)

    The model takes as input:
      - Direct feature weights (12 base features)
      - Cross-feature relation weights (66 C(12,2) interaction features)
      - spatial_demand_coeff baked into both direct and relational features

    NO sklearn dependency -- everything is pure NumPy.
    """

    def __init__(self, layer_sizes, lr=0.001, epochs=300, batch_size=4096,
                 l2_reg=1e-4, clip=5.0, patience=25):
        self.layer_sizes = layer_sizes   # e.g. [78, 128, 64, 1]
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2_reg = l2_reg
        self.clip = clip
        self.patience = patience

        # Built-in scaler (pure NumPy)
        self.scaler = NumpyStandardScaler()

        # Initialize weights and biases (He initialization) -- float32 for speed
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            fan_in = layer_sizes[i]
            fan_out = layer_sizes[i + 1]
            w = (np.random.randn(fan_in, fan_out) * np.sqrt(2.0 / fan_in)).astype(np.float32)
            b = np.zeros(fan_out, dtype=np.float32)
            self.weights.append(w)
            self.biases.append(b)

        self.n_layers = len(self.weights)

        # Adam optimizer state (per-parameter)
        self.m_w = [np.zeros_like(w) for w in self.weights]
        self.v_w = [np.zeros_like(w) for w in self.weights]
        self.m_b = [np.zeros_like(b) for b in self.biases]
        self.v_b = [np.zeros_like(b) for b in self.biases]

        self.train_losses = []
        self._dtype = np.float32

    @staticmethod
    def _relu(x):
        return np.maximum(0, x)

    @staticmethod
    def _relu_deriv(x):
        return (x > 0).astype(np.float32)

    def _forward(self, X):
        """Forward pass through all layers. Returns activations for backprop."""
        activations = [X]
        pre_activations = []

        for i in range(self.n_layers):
            z = activations[-1] @ self.weights[i] + self.biases[i]
            pre_activations.append(z)
            if i < self.n_layers - 1:
                # Hidden layers: ReLU
                a = self._relu(z)
            else:
                # Output layer: linear
                a = z
            activations.append(a)

        return activations, pre_activations

    def _predict_raw(self, X):
        """Forward pass, return only output."""
        a = X
        for i in range(self.n_layers):
            z = a @ self.weights[i] + self.biases[i]
            if i < self.n_layers - 1:
                a = self._relu(z)
            else:
                a = z
        return a.ravel()

    def predict(self, X_raw):
        """Scale input and predict. Returns float64."""
        X_sc = self.scaler.transform(X_raw).astype(self._dtype)
        return self._predict_raw(X_sc).astype(np.float64)

    def fit(self, X_train_raw, y_train, X_val_raw=None, y_val=None):
        """Train the network with mini-batch Adam + early stopping."""
        print()
        print("=" * 70)
        print("PHASE 4 -- CUSTOM GRAPH-BASED RELATIONAL DEMAND MODEL (Pure NumPy NN)")
        print("=" * 70)
        arch_str = " -> ".join([str(s) for s in self.layer_sizes])
        print(f"  Architecture: {arch_str}")
        print(f"  LR: {self.lr}, Epochs: {self.epochs}, Batch: {self.batch_size}, "
              f"L2: {self.l2_reg}, Patience: {self.patience}")

        # Standardize using built-in scaler, cast to float32 for fast matmul
        X_train = self.scaler.fit_transform(X_train_raw).astype(self._dtype)
        X_val = self.scaler.transform(X_val_raw).astype(self._dtype) if X_val_raw is not None else None

        n = X_train.shape[0]
        y_train = y_train.ravel().astype(self._dtype)
        if y_val is not None:
            y_val = y_val.ravel().astype(self._dtype)

        best_val_r2 = -np.inf
        best_weights = [w.copy() for w in self.weights]
        best_biases = [b.copy() for b in self.biases]
        patience_counter = 0
        adam_t = 0  # Adam timestep
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for epoch in range(self.epochs):
            # Shuffle training data
            perm = np.random.permutation(n)
            X_shuf = X_train[perm]
            y_shuf = y_train[perm]

            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, n, self.batch_size):
                end = min(start + self.batch_size, n)
                X_batch = X_shuf[start:end]
                y_batch = y_shuf[start:end]
                bs = end - start
                adam_t += 1

                # --- Forward pass ---
                activations, pre_activations = self._forward(X_batch)
                y_pred = activations[-1].ravel()

                # MSE loss
                residuals = y_pred - y_batch
                batch_loss = np.mean(residuals ** 2)

                # Add L2 regularization to loss
                for w in self.weights:
                    batch_loss += self.l2_reg * np.sum(w ** 2)

                epoch_loss += batch_loss
                n_batches += 1

                # --- Backward pass ---
                # Output layer gradient (linear output, MSE loss)
                # dL/dy_pred = 2/bs * residuals
                delta = (2.0 / bs) * residuals.reshape(-1, 1)  # (bs, 1)

                grad_w_list = []
                grad_b_list = []

                for i in range(self.n_layers - 1, -1, -1):
                    # Gradient for weights and biases at layer i
                    grad_w = activations[i].T @ delta + 2 * self.l2_reg * self.weights[i]
                    grad_b = np.sum(delta, axis=0)

                    grad_w_list.insert(0, grad_w)
                    grad_b_list.insert(0, grad_b)

                    if i > 0:
                        # Propagate delta to previous layer
                        delta = (delta @ self.weights[i].T) * self._relu_deriv(pre_activations[i - 1])

                # --- Adam update ---
                for i in range(self.n_layers):
                    gw = grad_w_list[i]
                    gb = grad_b_list[i]

                    # Gradient clipping
                    gw_norm = np.linalg.norm(gw)
                    if gw_norm > self.clip:
                        gw = gw * (self.clip / gw_norm)
                    gb = np.clip(gb, -self.clip, self.clip)

                    # Adam moments
                    self.m_w[i] = beta1 * self.m_w[i] + (1 - beta1) * gw
                    self.v_w[i] = beta2 * self.v_w[i] + (1 - beta2) * (gw ** 2)
                    self.m_b[i] = beta1 * self.m_b[i] + (1 - beta1) * gb
                    self.v_b[i] = beta2 * self.v_b[i] + (1 - beta2) * (gb ** 2)

                    # Bias correction
                    m_w_hat = self.m_w[i] / (1 - beta1 ** adam_t)
                    v_w_hat = self.v_w[i] / (1 - beta2 ** adam_t)
                    m_b_hat = self.m_b[i] / (1 - beta1 ** adam_t)
                    v_b_hat = self.v_b[i] / (1 - beta2 ** adam_t)

                    # Update
                    self.weights[i] -= self.lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
                    self.biases[i] -= self.lr * m_b_hat / (np.sqrt(v_b_hat) + eps)

            avg_loss = epoch_loss / n_batches
            self.train_losses.append(avg_loss)

            # Validation check
            if X_val is not None:
                val_pred = self._predict_raw(X_val)
                val_r2 = numpy_r2_score(y_val, val_pred)

                if val_r2 > best_val_r2:
                    best_val_r2 = val_r2
                    best_weights = [w.copy() for w in self.weights]
                    best_biases = [b.copy() for b in self.biases]
                    patience_counter = 0
                else:
                    patience_counter += 1

                if (epoch + 1) % 25 == 0:
                    train_pred = self._predict_raw(X_train)
                    train_r2 = numpy_r2_score(y_train, train_pred)
                    print(f"    Epoch {epoch+1:4d} | Loss: {avg_loss:.6f} | "
                          f"Train R2: {train_r2:.6f} | Val R2: {val_r2:.6f}")

                if patience_counter >= self.patience:
                    print(f"    Early stopping at epoch {epoch+1} (patience={self.patience})")
                    break

        # Restore best weights
        if X_val is not None:
            self.weights = best_weights
            self.biases = best_biases

        # Final scores
        train_pred = self._predict_raw(X_train)
        train_r2 = numpy_r2_score(y_train, train_pred)
        print(f"  Final Training R2: {train_r2:.6f}")

        if X_val is not None:
            val_pred = self._predict_raw(X_val)
            val_r2 = numpy_r2_score(y_val, val_pred)
            print(f"  Final Val R2:      {val_r2:.6f} (best: {best_val_r2:.6f})")

        return self


# ===========================================================================
# PHASE 5 -- PCA + GRADIENT DESCENT MODEL (Pure NumPy)
# ===========================================================================
class PCAGradientDescentModel:
    """
    Pure NumPy PCA + multi-layer NN.
    Uses NumpyPCA and NumpyStandardScaler -- zero sklearn dependency.
    """

    def __init__(self, variance_threshold=PCA_VARIANCE_THRESHOLD,
                 lr=0.001, epochs=500, batch_size=1024,
                 l2_reg=1e-4, clip=5.0, patience=30):
        self.variance_threshold = variance_threshold
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2_reg = l2_reg
        self.clip = clip
        self.patience = patience

        self.scaler = NumpyStandardScaler()
        self.pca = None
        self.n_components = None
        self.nn = None  # Will be a RelationalGraphDemandModel after PCA

    def fit_transform_pca(self, X_train, X_val=None, X_test=None):
        """Fit PCA on training data, transform all sets. Pure NumPy."""
        print()
        print("=" * 70)
        print("PHASE 5 -- PCA + GRADIENT DESCENT MODEL (Pure NumPy)")
        print("=" * 70)

        X_train_sc = self.scaler.fit_transform(X_train)

        # Full PCA to determine component count
        pca_full = NumpyPCA()
        pca_full.fit(X_train_sc)
        cumvar = np.cumsum(pca_full.explained_variance_ratio_)
        self.n_components = int(np.searchsorted(cumvar, self.variance_threshold) + 1)
        self.n_components = min(self.n_components, X_train.shape[1])

        print(f"  Input features: {X_train.shape[1]}")
        print(f"  PCA components kept: {self.n_components} (cumulative variance: "
              f"{cumvar[self.n_components - 1]:.4f})")

        # Refit with chosen n_components
        self.pca = NumpyPCA(n_components=self.n_components)
        X_train_pca = self.pca.fit_transform(X_train_sc)

        results = [X_train_pca]
        if X_val is not None:
            X_val_sc = self.scaler.transform(X_val)
            results.append(self.pca.transform(X_val_sc))
        if X_test is not None:
            X_test_sc = self.scaler.transform(X_test)
            results.append(self.pca.transform(X_test_sc))

        return tuple(results) if len(results) > 1 else results[0]

    def fit(self, X_train_pca, y_train, X_val_pca=None, y_val=None):
        """Train NN on PCA features."""
        n_feat = X_train_pca.shape[1]
        # Smaller network for PCA-reduced features
        layer_sizes = [n_feat, 64, 32, 1]

        self.nn = RelationalGraphDemandModel(
            layer_sizes=layer_sizes,
            lr=self.lr,
            epochs=self.epochs,
            batch_size=self.batch_size,
            l2_reg=self.l2_reg,
            clip=self.clip,
            patience=self.patience,
        )
        # PCA data is already scaled, so we fit the NN scaler on PCA output
        self.nn.fit(X_train_pca, y_train, X_val_pca, y_val)
        return self

    def predict_pca(self, X_pca):
        """Predict from already-transformed PCA features."""
        return self.nn.predict(X_pca)

    def predict(self, X_raw):
        """Full pipeline: scale -> PCA -> predict."""
        X_sc = self.scaler.transform(X_raw)
        X_pca = self.pca.transform(X_sc)
        return self.nn.predict(X_pca)


# ===========================================================================
# PHASE 6 -- STANDARD ML BASELINES
# ===========================================================================
def check_gpu_available():
    """Check if CUDA GPU is available for boosting libraries."""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        pass
    try:
        _ = CatBoostRegressor(task_type="GPU", iterations=1, verbose=0)
        return True
    except Exception:
        return False


def train_ridge(X_train, y_train, X_val, y_val):
    """Train Ridge regression."""
    model = Ridge(alpha=1.0, random_state=RANDOM_SEED)
    model.fit(X_train, y_train)
    val_pred = model.predict(X_val)
    val_r2 = r2_score(y_val, val_pred)
    print(f"  Ridge Regression -- Val R2: {val_r2:.6f}")
    return model, val_r2


def train_catboost(X_train, y_train, X_val, y_val, cat_features=None, use_gpu=False):
    """Train CatBoost regressor."""
    params = dict(
        iterations=2000, learning_rate=0.05, depth=8, l2_leaf_reg=3,
        random_seed=RANDOM_SEED, verbose=200, early_stopping_rounds=100,
        loss_function="RMSE",
    )
    if use_gpu:
        params["task_type"] = "GPU"
        params["devices"] = "0"
    model = CatBoostRegressor(**params)
    train_pool = Pool(X_train, y_train, cat_features=cat_features)
    val_pool = Pool(X_val, y_val, cat_features=cat_features)
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    val_pred = model.predict(X_val)
    val_r2 = r2_score(y_val, val_pred)
    print(f"  CatBoost -- Val R2: {val_r2:.6f}")
    return model, val_r2


def train_lightgbm(X_train, y_train, X_val, y_val, use_gpu=False):
    """Train LightGBM regressor."""
    params = {
        "objective": "regression", "metric": "rmse", "learning_rate": 0.05,
        "num_leaves": 127, "max_depth": -1, "min_child_samples": 20,
        "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.1,
        "reg_lambda": 1.0, "random_state": RANDOM_SEED, "verbose": -1,
        "n_estimators": 2000,
    }
    if use_gpu:
        params["device"] = "gpu"
    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_train, y_train, eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=100), lgb.log_evaluation(period=200)],
    )
    val_pred = model.predict(X_val)
    val_r2 = r2_score(y_val, val_pred)
    print(f"  LightGBM -- Val R2: {val_r2:.6f}")
    return model, val_r2


def train_xgboost(X_train, y_train, X_val, y_val, use_gpu=False):
    """Train XGBoost regressor."""
    params = {
        "objective": "reg:squarederror", "eval_metric": "rmse",
        "learning_rate": 0.05, "max_depth": 8, "subsample": 0.8,
        "colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 1.0,
        "random_state": RANDOM_SEED, "n_estimators": 2000, "verbosity": 0,
        "early_stopping_rounds": 100,
    }
    if use_gpu:
        params["tree_method"] = "hist"
        params["device"] = "cuda"
    model = xgb.XGBRegressor(**params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=200)
    val_pred = model.predict(X_val)
    val_r2 = r2_score(y_val, val_pred)
    print(f"  XGBoost -- Val R2: {val_r2:.6f}")
    return model, val_r2


# ===========================================================================
# PHASE 7 -- EVALUATION & SUBMISSION TO DB
# ===========================================================================
def print_comparison_table(results):
    """Print a formatted R2 comparison table."""
    print()
    print("=" * 70)
    print("MODEL COMPARISON -- Validation R2 Scores")
    print("=" * 70)
    print(f"  {'Model':<50} {'Val R2':>10}")
    print(f"  {'-' * 50} {'-' * 10}")
    sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
    for name, r2 in sorted_results:
        marker = " << best" if r2 == sorted_results[0][1] else ""
        print(f"  {name:<50} {r2:>10.6f}{marker}")
    print(f"  {'-' * 61}")
    return sorted_results[0]


def save_submission_to_db(test_index, predictions, table_name="submission"):
    """Save predictions in submission format directly to SQLite Database table."""
    conn = sqlite3.connect(DB_FILE)
    sub = pd.DataFrame({"Index": test_index, "demand": predictions})
    sub.to_sql(table_name, conn, if_exists="replace", index=False)
    conn.close()
    print(f"\n  Submission saved to DB table: '{table_name}' ({len(sub)} rows)")


# ===========================================================================
# MAIN PIPELINE
# ===========================================================================
def main():
    t0 = time.time()

    # -- Phase 0: Initialize database (Dump CSVs into DB if available) --
    setup_database()

    # -- Phase 1 + 2: Clean data and build spatial graph --
    train, test, state_maps = run_data_cleaning()

    # Identify feature columns (everything except Index and demand)
    exclude_cols = ["Index", "demand"]
    feature_cols = [c for c in train.columns if c not in exclude_cols]
    print(f"\n  Feature columns ({len(feature_cols)}): {feature_cols}")

    # Prepare arrays
    test_index = test["Index"].values
    X_full = train[feature_cols].values.astype(np.float64)
    y_full = train["demand"].values.astype(np.float64)
    X_test_base = test[feature_cols].values.astype(np.float64)

    # -- Phase 3: Build relational features (C(x,2)) --
    train_feat_df = train[feature_cols].copy()
    test_feat_df = test[feature_cols].copy()

    train_rel_df, relation_cols = build_relation_features(train_feat_df, feature_cols, verbose=True)
    test_rel_df, _ = build_relation_features(test_feat_df, feature_cols, verbose=False)
    all_feature_cols = feature_cols + relation_cols

    X_full_rel = train_rel_df[all_feature_cols].values.astype(np.float64)
    X_test_rel = test_rel_df[all_feature_cols].values.astype(np.float64)

    # -- Train / Val split --
    X_train, X_val, y_train, y_val = train_test_split(
        X_full_rel, y_full, test_size=VAL_FRACTION, random_state=RANDOM_SEED
    )
    print(f"\n  Train/Val split: {X_train.shape[0]} train, {X_val.shape[0]} val")

    # Also split base features (without relations) for tree models
    X_train_base, X_val_base, _, _ = train_test_split(
        X_full, y_full, test_size=VAL_FRACTION, random_state=RANDOM_SEED
    )

    results = {}

    # ==================================================================
    # Phase 4: Custom Graph-Based Relational Demand Model (Pure NumPy NN)
    # ==================================================================
    n_input = X_train.shape[1]  # 78 features (12 base + 66 relations)
    graph_model = RelationalGraphDemandModel(
        layer_sizes=[n_input, 128, 64, 1],
        lr=0.001,
        epochs=300,
        batch_size=4096,
        l2_reg=1e-4,
        clip=5.0,
        patience=25,
    )
    graph_model.fit(X_train, y_train, X_val, y_val)
    graph_val_pred = graph_model.predict(X_val)
    graph_val_r2 = numpy_r2_score(y_val, graph_val_pred)
    results["Custom Relational Graph NN (Pure NumPy)"] = graph_val_r2

    # ==================================================================
    # Phase 5: PCA + Gradient Descent Model (Pure NumPy)
    # ==================================================================
    pca_model = PCAGradientDescentModel(
        variance_threshold=PCA_VARIANCE_THRESHOLD,
        lr=0.001,
        epochs=300,
        batch_size=4096,
        l2_reg=1e-4,
        clip=5.0,
        patience=25,
    )
    X_train_pca, X_val_pca, X_test_pca = pca_model.fit_transform_pca(X_train, X_val, X_test_rel)
    pca_model.fit(X_train_pca, y_train, X_val_pca, y_val)
    pca_val_pred = pca_model.predict_pca(X_val_pca)
    pca_val_r2 = numpy_r2_score(y_val, pca_val_pred)
    results["PCA + NN (Pure NumPy)"] = pca_val_r2

    # ==================================================================
    # Phase 6: Standard ML Baselines
    # ==================================================================
    print()
    print("=" * 70)
    print("PHASE 6 -- STANDARD ML BASELINES")
    print("=" * 70)

    use_gpu = check_gpu_available()
    print(f"  GPU available: {use_gpu}")

    # Standardize for Ridge (use NumPy scaler)
    ridge_scaler = NumpyStandardScaler()
    X_train_sc = ridge_scaler.fit_transform(X_train)
    X_val_sc = ridge_scaler.transform(X_val)
    X_test_sc = ridge_scaler.transform(X_test_rel)

    ridge_model, ridge_r2 = train_ridge(X_train_sc, y_train, X_val_sc, y_val)
    results["Ridge Regression"] = ridge_r2

    print()
    cat_model, cat_r2 = train_catboost(
        X_train_base, y_train, X_val_base, y_val,
        cat_features=None, use_gpu=use_gpu,
    )
    results["CatBoost"] = cat_r2

    print()
    lgbm_model, lgbm_r2 = train_lightgbm(
        X_train_base, y_train, X_val_base, y_val, use_gpu=use_gpu,
    )
    results["LightGBM"] = lgbm_r2

    print()
    xgb_model, xgb_r2 = train_xgboost(
        X_train_base, y_train, X_val_base, y_val, use_gpu=use_gpu,
    )
    results["XGBoost"] = xgb_r2

    # ==================================================================
    # Phase 7: Comparison & Submission to Database
    # ==================================================================
    best_name, best_r2 = print_comparison_table(results)

    # Generate test predictions from all models
    predictions = {}
    predictions["Custom Relational Graph NN (Pure NumPy)"] = graph_model.predict(X_test_rel)
    predictions["PCA + NN (Pure NumPy)"] = pca_model.predict_pca(X_test_pca)
    predictions["Ridge Regression"] = ridge_model.predict(X_test_sc)
    predictions["CatBoost"] = cat_model.predict(X_test_base)
    predictions["LightGBM"] = lgbm_model.predict(X_test_base)
    predictions["XGBoost"] = xgb_model.predict(X_test_base)

    # Clip predictions to valid range [0, 1]
    for name in predictions:
        predictions[name] = np.clip(predictions[name], 0, 1)

    # Save best model's submission to DB
    print(f"\n  Best model: {best_name} (R2={best_r2:.6f})")
    save_submission_to_db(test_index, predictions[best_name], table_name="submission")

    # Also save custom relational model's submission to DB separately
    save_submission_to_db(
        test_index,
        predictions["Custom Relational Graph NN (Pure NumPy)"],
        table_name="submission_custom_relational"
    )

    elapsed = time.time() - t0
    print()
    print("=" * 70)
    print(f"DONE -- Total time: {elapsed:.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()