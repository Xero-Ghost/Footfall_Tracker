#!/usr/bin/env python3
import os
import time
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import r2_score

import catboost as cb
import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore")
np.random.seed(42)

RANDOM_STATE = 42
TARGET       = "demand"

def _has_gpu():
    try:
        import subprocess
        r = subprocess.run(["nvidia-smi"], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False

GPU = _has_gpu()

_BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"
_B32    = {c: i for i, c in enumerate(_BASE32)}

def geohash_decode(gh: str):
    bits = []
    for ch in gh:
        v = _B32[ch]
        for i in range(4, -1, -1):
            bits.append((v >> i) & 1)
    lon_bits, lat_bits = bits[0::2], bits[1::2]
    def _dec(bl, lo, hi):
        for b in bl:
            mid = (lo + hi) / 2.0
            if b: lo = mid
            else: hi = mid
        return (lo + hi) / 2.0
    return _dec(lat_bits, -90.0, 90.0), _dec(lon_bits, -180.0, 180.0)

class BaseFeatureEngineer:
    def __init__(self):
        self.temp_median_ = None
        self.encoders_ = {}
        self.gh_coords_ = {}
        self.lag_dict_24h_ = {}
        self.lag_dict_mean_ = {}
        self.global_lag_mean_ = 0.0
        self.base_features_ = []
        
    def fit_transform(self, df):
        df = df.copy()
        
        # Learn 24h lags exclusively from Day 48
        day48 = df[df['day'] == 48].copy()
        day48['hour'] = day48['timestamp'].str.split(':').str[0].astype(int)
        self.lag_dict_24h_ = day48.groupby(['geohash', 'hour'])[TARGET].mean().to_dict()
        self.lag_dict_mean_ = day48.groupby('geohash')[TARGET].mean().to_dict()
        self.global_lag_mean_ = day48[TARGET].mean()
        
        return self.transform(df, is_train=True)

    def transform(self, df, is_train=False):
        df = df.copy()
        
        parts = df["timestamp"].str.split(":", expand=True).astype(int)
        df["hour"]   = parts[0]
        df["minute"] = parts[1]
        df["minute_of_day"] = df["hour"] * 60 + df["minute"]
        df["sin_time"] = np.sin(2 * np.pi * df["minute_of_day"] / 1440)
        df["cos_time"] = np.cos(2 * np.pi * df["minute_of_day"] / 1440)
        df["is_peak_hour"] = df["hour"].isin([7,8,9, 17,18,19]).astype(int)
        
        if is_train:
            self.temp_median_ = df["Temperature"].median()
        df["Temperature"] = df["Temperature"].fillna(self.temp_median_)
        
        cat_cols = ["RoadType", "LargeVehicles", "Landmarks", "Weather"]
        for col in cat_cols:
            df[col] = df[col].fillna("Unknown")
            if is_train:
                self.encoders_[col] = {v: i for i, v in enumerate(df[col].unique())}
            df[f"{col}_enc"] = df[col].map(self.encoders_[col]).fillna(-1)
            
        for gh in df["geohash"].unique():
            if gh not in self.gh_coords_:
                self.gh_coords_[gh] = geohash_decode(gh)
        coords = df["geohash"].map(self.gh_coords_)
        df["lat"] = coords.apply(lambda c: c[0])
        df["lon"] = coords.apply(lambda c: c[1])
        
        df['lag_key'] = list(zip(df['geohash'], df['hour']))
        df['lag_24h'] = np.where(df['day'] == 49, df['lag_key'].map(self.lag_dict_24h_), np.nan)
        df['lag_mean'] = np.where(df['day'] == 49, df['geohash'].map(self.lag_dict_mean_), np.nan)
        
        df['lag_24h'] = df['lag_24h'].fillna(self.global_lag_mean_)
        df['lag_mean'] = df['lag_mean'].fillna(self.global_lag_mean_)
        
        # EXACTLY 16 Base Features: 14 Columns + 2 Lags
        self.base_features_ = [
            "day", "hour", "minute", "NumberofLanes", "Temperature",
            "RoadType_enc", "LargeVehicles_enc", "Landmarks_enc", "Weather_enc",
            "sin_time", "cos_time", "is_peak_hour", "lat", "lon", 
            "lag_24h", "lag_mean"
        ]
        
        return df[self.base_features_].values.astype(np.float64)

# ============================================================
# Pipeline 1: Trees (Only Base Features)
# ============================================================
def train_catboost(X_tr, y_tr, X_vl, y_vl, iters=10000):
    kw = dict(iterations=iters, learning_rate=0.02, depth=8,
              bootstrap_type="Bernoulli", subsample=0.8, l2_leaf_reg=5,
              random_seed=RANDOM_STATE, loss_function="RMSE", eval_metric="RMSE", verbose=0)
    if GPU:
        kw.update(task_type="GPU", devices="0")
    m = cb.CatBoostRegressor(**kw)
    if X_vl is not None:
        m.fit(cb.Pool(X_tr, y_tr), eval_set=cb.Pool(X_vl, y_vl), early_stopping_rounds=300)
        p = m.predict(X_vl)
        return m, p
    else:
        m.fit(cb.Pool(X_tr, y_tr))
        return m

def train_lgbm(X_tr, y_tr, X_vl, y_vl, iters=10000):
    kw = dict(n_estimators=iters, learning_rate=0.02, max_depth=10, num_leaves=255,
              subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
              random_state=RANDOM_STATE, verbose=-1, metric='rmse')
    if GPU:
        kw["device"] = "gpu"
    m = lgb.LGBMRegressor(**kw)
    if X_vl is not None:
        m.fit(X_tr, y_tr, eval_set=[(X_vl, y_vl)],
              callbacks=[lgb.early_stopping(300, verbose=False), lgb.log_evaluation(0)])
        p = m.predict(X_vl)
        return m, p
    else:
        m.fit(X_tr, y_tr)
        return m

def train_xgb(X_tr, y_tr, X_vl, y_vl, iters=10000):
    kw = dict(n_estimators=iters, learning_rate=0.02, max_depth=8,
              subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
              random_state=RANDOM_STATE, verbosity=0, eval_metric='rmse')
    if GPU:
        kw["device"] = "cuda"
        kw["tree_method"] = "hist"
        
    if X_vl is not None:
        kw["early_stopping_rounds"] = 300
        m = xgb.XGBRegressor(**kw)
        m.fit(X_tr, y_tr, eval_set=[(X_vl, y_vl)], verbose=False)
        p = m.predict(X_vl)
        return m, p
    else:
        m = xgb.XGBRegressor(**kw)
        m.fit(X_tr, y_tr)
        return m

# ============================================================
# Pipeline 2: PCA Model
# ============================================================
class PCAPipeline:
    def __init__(self, n_components=10):
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
        self.model = RidgeCV(alphas=[0.1, 1.0, 10.0])
        
    def fit_predict(self, X_tr, y_tr, X_vl):
        X_tr_scaled = self.scaler.fit_transform(X_tr)
        X_tr_pca = self.pca.fit_transform(X_tr_scaled)
        
        self.model.fit(X_tr_pca, y_tr)
        
        X_vl_scaled = self.scaler.transform(X_vl)
        X_vl_pca = self.pca.transform(X_vl_scaled)
        return self.model.predict(X_vl_pca)
        
    def fit(self, X, y):
        X_scaled = self.scaler.fit_transform(X)
        X_pca = self.pca.fit_transform(X_scaled)
        self.model.fit(X_pca, y)
        return self
        
    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        X_pca = self.pca.transform(X_scaled)
        return self.model.predict(X_pca)

# ============================================================
# Pipeline 3: Manual Combos Function (Correlation -> Weights)
# ============================================================
class ManualCombosPipeline:
    def __init__(self, spatial_idx_lat=12, spatial_idx_lon=13):
        # By design, lat is index 12 and lon is index 13
        self.spatial_idx_lat = spatial_idx_lat
        self.spatial_idx_lon = spatial_idx_lon
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=1.0) # Mathematically optimizes weights for the prediction function
        
    def _create_factors(self, X):
        # Stage 1: Base combinations (non-spatial)
        n_features = X.shape[1]
        base_indices = [i for i in range(n_features) if i not in [self.spatial_idx_lat, self.spatial_idx_lon]]
        
        factors = []
        for i, j in combinations(base_indices, 2):
            stage1 = X[:, i] * X[:, j]
            # Stage 2: Multiply by Spatial Features to create geographic relation
            factors.append(stage1 * X[:, self.spatial_idx_lat])
            factors.append(stage1 * X[:, self.spatial_idx_lon])
            
        return np.column_stack(factors)

    def fit_predict(self, X_tr, y_tr, X_vl):
        F_tr = self._create_factors(X_tr)
        F_tr_scaled = self.scaler.fit_transform(F_tr)
        
        # Optimize weights using training data
        self.model.fit(F_tr_scaled, y_tr)
        
        F_vl = self._create_factors(X_vl)
        F_vl_scaled = self.scaler.transform(F_vl)
        return self.model.predict(F_vl_scaled)
        
    def fit(self, X, y):
        F = self._create_factors(X)
        F_scaled = self.scaler.fit_transform(F)
        self.model.fit(F_scaled, y)
        return self
        
    def predict(self, X):
        F = self._create_factors(X)
        F_scaled = self.scaler.transform(F)
        return self.model.predict(F_scaled)

# ============================================================
# Meta-Ensemble Optimizer
# ============================================================
def optimize_meta_weights(preds_matrix, y_true):
    def loss_func(weights):
        ensemble_pred = np.dot(preds_matrix, weights)
        return -r2_score(y_true, ensemble_pred)
        
    initial_w = np.ones(preds_matrix.shape[1]) / preds_matrix.shape[1]
    bounds = [(0, 1)] * preds_matrix.shape[1]
    constraints = ({'type': 'eq', 'fun': lambda w: 1 - sum(w)})
    
    res = minimize(loss_func, initial_w, method='SLSQP', bounds=bounds, constraints=constraints)
    return res.x

# ============================================================
# Main Script
# ============================================================
def main():
    t0 = time.time()
    sep = "=" * 68
    print(f"\n{sep}")
    print("  TRAFFIC DEMAND PREDICTION — 3-Pipeline Architecture (v4)")
    print(f"{sep}\n")

    base = os.path.dirname(os.path.abspath(__file__))
    
    print("[1/8] Loading data ...")
    train_df = pd.read_csv(os.path.join(base, "train.csv"))
    test_df  = pd.read_csv(os.path.join(base, "test.csv"))
    
    train_df['hour'] = train_df['timestamp'].str.split(':').str[0].astype(int)
    train_df['minute'] = train_df['timestamp'].str.split(':').str[1].astype(int)
    train_df = train_df.sort_values(by=['day', 'hour', 'minute']).reset_index(drop=True)
    
    y_full = train_df[TARGET].values

    print("[2/8] Base Feature Extraction (Strict Isolation) ...")
    fe = BaseFeatureEngineer()
    X_tr_all = fe.fit_transform(train_df)
    X_te_all = fe.transform(test_df)
    
    # Storage for OOF predictions (Trees, PCA, Combos)
    n = len(train_df)
    oof_cb, oof_lgb, oof_xgb = np.zeros(n), np.zeros(n), np.zeros(n)
    oof_pca = np.zeros(n)
    oof_cmb = np.zeros(n)
    
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    
    print(f"\n[3/8] Running K-Fold CV across 3 Independent Pipelines ...")
    for fold, (tr_idx, vl_idx) in enumerate(kf.split(train_df), 1):
        print(f"\n  --- FOLD {fold}/5 ---")
        X_tr, y_tr = X_tr_all[tr_idx], y_full[tr_idx]
        X_vl, y_vl = X_tr_all[vl_idx], y_full[vl_idx]
        
        # 1. Tree Models
        _, p_cb = train_catboost(X_tr, y_tr, X_vl, y_vl)
        _, p_lgb = train_lgbm(X_tr, y_tr, X_vl, y_vl)
        _, p_xgb = train_xgb(X_tr, y_tr, X_vl, y_vl)
        oof_cb[vl_idx], oof_lgb[vl_idx], oof_xgb[vl_idx] = p_cb, p_lgb, p_xgb
        
        print(f"    CatBoost : R² = {r2_score(y_vl, p_cb):.5f}")
        print(f"    LightGBM : R² = {r2_score(y_vl, p_lgb):.5f}")
        print(f"    XGBoost  : R² = {r2_score(y_vl, p_xgb):.5f}")
        
        # 2. PCA Model
        pca_pipe = PCAPipeline(n_components=10)
        p_pca = pca_pipe.fit_predict(X_tr, y_tr, X_vl)
        oof_pca[vl_idx] = p_pca
        print(f"    PCA Model: R² = {r2_score(y_vl, p_pca):.5f}")
        
        # 3. Manual Combos Model
        cmb_pipe = ManualCombosPipeline(spatial_idx_lat=12, spatial_idx_lon=13)
        p_cmb = cmb_pipe.fit_predict(X_tr, y_tr, X_vl)
        oof_cmb[vl_idx] = p_cmb
        print(f"    Combos   : R² = {r2_score(y_vl, p_cmb):.5f}")

    print(f"\n{sep}")
    print("  OUT-OF-FOLD CV PERFORMANCE (3 Separate Approaches)")
    print(sep)
    print(f"  Trees (Blended) CV R² : {r2_score(y_full, (oof_cb + oof_lgb + oof_xgb)/3):.5f}")
    print(f"  PCA Model       CV R² : {r2_score(y_full, oof_pca):.5f}")
    print(f"  Combos Model    CV R² : {r2_score(y_full, oof_cmb):.5f}")

    print("\n[4/8] Optimizing Meta-Ensemble Weights ...")
    # Optimize trees first internally
    w_trees = optimize_meta_weights(np.column_stack([oof_cb, oof_lgb, oof_xgb]), y_full)
    oof_trees_opt = oof_cb*w_trees[0] + oof_lgb*w_trees[1] + oof_xgb*w_trees[2]
    
    # Meta optimize the 3 pipelines
    w_meta = optimize_meta_weights(np.column_stack([oof_trees_opt, oof_pca, oof_cmb]), y_full)
    print(f"      Tree Blend Weights: CB:{w_trees[0]:.2f} LGB:{w_trees[1]:.2f} XGB:{w_trees[2]:.2f}")
    print(f"      Pipeline Weights  : Trees:{w_meta[0]:.3f} PCA:{w_meta[1]:.3f} Combos:{w_meta[2]:.3f}")
    
    ens_oof = (oof_trees_opt * w_meta[0]) + (oof_pca * w_meta[1]) + (oof_cmb * w_meta[2])
    print(f"      Meta-Ensemble R²  : {r2_score(y_full, ens_oof):.5f} ★ BEST")

    print("\n[5/8] Retraining Tree Pipeline on FULL dataset ...")
    m_cb = train_catboost(X_tr_all, y_full, None, None, iters=8000)
    m_lgb = train_lgbm(X_tr_all, y_full, None, None, iters=3000)
    m_xgb = train_xgb(X_tr_all, y_full, None, None, iters=4000)

    print("[6/8] Retraining PCA Pipeline on FULL dataset ...")
    pca_pipe = PCAPipeline(n_components=10)
    pca_pipe.fit(X_tr_all, y_full)

    print("[7/8] Retraining Combos Pipeline on FULL dataset ...")
    cmb_pipe = ManualCombosPipeline(spatial_idx_lat=12, spatial_idx_lon=13)
    cmb_pipe.fit(X_tr_all, y_full)

    print("\n[8/8] Predicting Test Data and Applying Meta-Ensemble ...")
    t_p_cb = m_cb.predict(X_te_all)
    t_p_lgb = m_lgb.predict(X_te_all)
    t_p_xgb = m_xgb.predict(X_te_all)
    
    t_p_trees = t_p_cb*w_trees[0] + t_p_lgb*w_trees[1] + t_p_xgb*w_trees[2]
    t_p_pca = pca_pipe.predict(X_te_all)
    t_p_cmb = cmb_pipe.predict(X_te_all)
    
    test_pred = (t_p_trees * w_meta[0]) + (t_p_pca * w_meta[1]) + (t_p_cmb * w_meta[2])
    test_pred = np.clip(test_pred, 0.0, 1.0)
    
    sub = pd.DataFrame({"Index": test_df["Index"], "demand": test_pred})
    sub_path = os.path.join(base, "submission.csv")
    sub.to_csv(sub_path, index=False)

    print(f"      Saved {sub_path}")
    print(f"\n  Total Runtime: {time.time() - t0:.1f}s")
    print(f"{sep}\n  DONE\n{sep}")

if __name__ == "__main__":
    main()
