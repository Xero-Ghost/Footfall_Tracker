import pandas as pd
import numpy as np
import pygeohash as pgh
import sqlite3
from sklearn.neighbors import KNeighborsRegressor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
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

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for epoch in range(self.epochs):
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            for i in range(0, n_samples, self.batch_size):
                X_batch = X_shuffled[i:i + self.batch_size]
                y_batch = y_shuffled[i:i + self.batch_size]

                y_pred = np.dot(X_batch, self.weights) + self.bias
                error = y_pred - y_batch

                dw = (2 / len(X_batch)) * np.dot(X_batch.T, error)
                db = (2 / len(X_batch)) * np.sum(error)

                self.weights -= self.lr * dw
                self.bias -= self.lr * db

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias


def get_cross_features(X):
    n_features = X.shape[1]
    cross_X = []
    for i, j in itertools.combinations(range(n_features), 2):
        cross_X.append(X[:, i] * X[:, j])
    if len(cross_X) > 0:
        return np.column_stack([X] + cross_X)
    return X


def main():
    # Step 1: CSV to SQLite import
    init_database("train.csv", "test.csv", DB_PATH)

    # Step 2: Load from SQLite tables
    train_df, test_df = load_data_from_database(DB_PATH)

    # Step 3: Preprocess
    cleaned_train, cleaned_test = preprocess_data(train_df, test_df)

    # Prepare features and target
    features = [c for c in cleaned_train.columns if c not in ['Index', 'demand']]
    X = cleaned_train[features].values
    y = cleaned_train['demand'].values
    X_test_final = cleaned_test[features].values

    # Standardize data for neural/GD approaches
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_test_scaled = scaler.transform(X_test_final)

    # Same split indices for all representations
    indices = np.arange(len(X_scaled))
    train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=42)

    X_train = X_scaled[train_idx]
    X_val = X_scaled[val_idx]
    X_train_raw = X[train_idx]
    X_val_raw = X[val_idx]
    y_train = y[train_idx]
    y_val = y[val_idx]

    results = {}

    print("\n--- Training Models ---")

    # Model 1: Ridge Regression
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    r2_ridge = r2_score(y_val, ridge.predict(X_val))
    results['Ridge'] = r2_ridge
    print(f"Ridge Regression R2: {r2_ridge:.4f}")

    # Model 2: LightGBM
    lgb_model = lgb.LGBMRegressor(n_estimators=200, random_state=42, verbose=-1)
    lgb_model.fit(X_train_raw, y_train)
    r2_lgb = r2_score(y_val, lgb_model.predict(X_val_raw))
    results['LightGBM'] = r2_lgb
    print(f"LightGBM R2: {r2_lgb:.4f}")

    # Model 3: XGBoost
    xgb_model = xgb.XGBRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    xgb_model.fit(X_train_raw, y_train)
    r2_xgb = r2_score(y_val, xgb_model.predict(X_val_raw))
    results['XGBoost'] = r2_xgb
    print(f"XGBoost R2: {r2_xgb:.4f}")

    # Model 4: CatBoost
    cat_model = CatBoostRegressor(iterations=200, random_seed=42, verbose=0)
    cat_model.fit(X_train_raw, y_train)
    r2_cat = r2_score(y_val, cat_model.predict(X_val_raw))
    results['CatBoost'] = r2_cat
    print(f"CatBoost R2: {r2_cat:.4f}")

    # Model 5: PCA with Gradient Descent
    print("Training PCA Gradient Descent Model...")
    pca = PCA(n_components=0.95)
    X_train_pca = pca.fit_transform(X_train)
    X_val_pca = pca.transform(X_val)

    pca_gd_model = CustomGradientDescentRegressor(learning_rate=0.01, epochs=200, batch_size=256)
    pca_gd_model.fit(X_train_pca, y_train)
    r2_pca = r2_score(y_val, pca_gd_model.predict(X_val_pca))
    results['PCA_GD'] = r2_pca
    print(f"PCA GD R2: {r2_pca:.4f}")

    # Model 6: Custom Graph-based Relational Model
    print("Training Custom Relational Graph Model...")
    X_train_cross = get_cross_features(X_train)
    X_val_cross = get_cross_features(X_val)

    custom_graph_model = CustomGradientDescentRegressor(learning_rate=0.005, epochs=300, batch_size=256)
    custom_graph_model.fit(X_train_cross, y_train)
    r2_graph = r2_score(y_val, custom_graph_model.predict(X_val_cross))
    results['Custom_Relational_Graph'] = r2_graph
    print(f"Custom Relational Graph R2: {r2_graph:.4f}")

    print("\n--- Summary of Results ---")
    for name, r2 in sorted(results.items(), key=lambda x: x[1], reverse=True):
        print(f"{name}: {r2:.4f}")

    # Prediction on test set
    print("\nGenerating predictions with Custom Relational Graph model...")
    X_test_cross = get_cross_features(X_test_scaled)
    test_preds = custom_graph_model.predict(X_test_cross)

    submission = pd.DataFrame({
        'Index': cleaned_test['Index'] if 'Index' in cleaned_test.columns else range(len(test_preds)),
        'demand': test_preds
    })

    # Save submission into SQLite table instead of CSV
    with sqlite3.connect(DB_PATH) as conn:
        submission.to_sql(SUBMISSION_TABLE, conn, if_exists="replace", index=False)

    print(f"Predictions saved to SQLite table '{SUBMISSION_TABLE}' successfully.")
    print(f"Database file: {DB_PATH}")


if __name__ == "__main__":
    main()