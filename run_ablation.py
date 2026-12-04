import numpy as np
import pandas as pd
import time
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, log_loss
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler, LabelEncoder
from scipy.special import expit
import warnings
import psutil
import tracemalloc

warnings.filterwarnings("ignore")

class RainBoost:
    """
    RainBoost with ablation switches
    """

    def __init__(
        self,
        T=100,
        lr=0.01,
        max_depth=8,
        subspace_ratio=0.5,
        sample_ratio=0.8,
        reg_lambda=1.0,
        max_delta_step=3.0,
        use_feature_subspace=True,
        use_sample_subsampling=True,
        use_newton=True,
        random_state=None,
        feature_sampling="aggr",  # 新增："aggr" 或同 k 的 "uniform"
    ):
        self.T = T
        self.lr = lr
        self.max_depth = max_depth
        self.subspace_ratio = subspace_ratio
        self.sample_ratio = sample_ratio
        self.reg_lambda = reg_lambda
        self.max_delta_step = max_delta_step

        self.use_feature_subspace = use_feature_subspace
        self.use_sample_subsampling = use_sample_subsampling
        self.use_newton = use_newton
        self.feature_sampling = feature_sampling

        self.random_state = random_state
        self.models = []
        self.feature_subsets = []

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        n, d = X.shape

        # --- Log-odds initialization ---
        pos_ratio = np.clip(np.mean(y), 1e-7, 1 - 1e-7)
        self.init_score_ = np.log(pos_ratio / (1 - pos_ratio))
        F = np.full(n, self.init_score_)

        for t in range(self.T):

            # -------------------------------------------------
            # Sample selection
            # -------------------------------------------------
            if self.use_sample_subsampling:
                n_sub = max(1, int(n * self.sample_ratio))
                sample_idx = rng.choice(n, n_sub, replace=False)
            else:
                sample_idx = np.arange(n)

            # -------------------------------------------------
            # Gradient & Hessian
            # -------------------------------------------------
            p = expit(F[sample_idx])
            g = p - y[sample_idx]
            h = p * (1.0 - p)

            # -------------------------------------------------
            # Residual
            # -------------------------------------------------
            if self.use_newton:
                r = -g / (h + self.reg_lambda)
                r = np.clip(r, -self.max_delta_step, self.max_delta_step)
                sample_weight = h
            else:
                # Simple boosting (gradient descent)
                r = -g
                sample_weight = None

            # -------------------------------------------------
            # Feature selection
            # -------------------------------------------------
            if self.use_feature_subspace:
                if self.feature_sampling == "uniform":
                    feat_prob = np.ones(d) / d
                else:
                    feat_scores = np.abs(X[sample_idx].T @ g)
                    if feat_scores.sum() > 0:
                        feat_prob = feat_scores / feat_scores.sum()
                    else:
                        feat_prob = np.ones(d) / d

                n_feat = max(1, int(d * self.subspace_ratio))
                feat_idx = rng.choice(d, n_feat, replace=False, p=feat_prob)
            else:
                feat_idx = np.arange(d)

            # -------------------------------------------------
            # Fit tree
            # -------------------------------------------------
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                random_state=rng.integers(1e9),
            )

            tree.fit(
                X[sample_idx][:, feat_idx],
                r,
                sample_weight=sample_weight,
            )

            # -------------------------------------------------
            # Update
            # -------------------------------------------------
            F += self.lr * tree.predict(X[:, feat_idx])

            self.models.append(tree)
            self.feature_subsets.append(feat_idx)

        return self

    def predict_proba(self, X):
        F = np.full(X.shape[0], self.init_score_)
        for tree, feat_idx in zip(self.models, self.feature_subsets):
            F += self.lr * tree.predict(X[:, feat_idx])
        p = expit(F)
        return np.vstack([1 - p, p]).T

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

# --------------------------------------------------------------------------------------------------
# Load Dataset
# --------------------------------------------------------------------------------------------------
data = fetch_openml(name="Bioresponse", version=1, as_frame=True)
X = data.data
y = LabelEncoder().fit_transform(data.target)

# --------------------------------------------------------------------------------------------------
# Define Models
# --------------------------------------------------------------------------------------------------
RANDOM_STATE = 42

models = {
    # Full version
    "RainBoost-Full": RainBoost(
        random_state=RANDOM_STATE
    ),

    # No feature subspace + no sample subsampling
    "RainBoost-AllFeat-AllSample": RainBoost(
        use_feature_subspace=False,
        use_sample_subsampling=False,
        random_state=RANDOM_STATE
    ),

    # Simple boosting (no Newton step), keep feature subspace & sample subsampling
    "RainBoost-SimpleBoost": RainBoost(
        use_newton=False,
        random_state=RANDOM_STATE
    ),
}

# --------------------------------------------------------------------------------------------------
# Storage for results
# --------------------------------------------------------------------------------------------------
results = []
fold_metrics = {name: {"acc": [], "f1": [], "auc": []} for name in models.keys()}

kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)

# --------------------------------------------------------------------------------------------------
# Cross Validation
# --------------------------------------------------------------------------------------------------
for model_name, model in models.items():
    print(f"\n--- Running CV for {model_name} ---")

    acc_scores, f1_scores, auc_scores = [], [], []
    time_list, mem_list = [], []

    for fold, (train_index, test_index) in enumerate(kf.split(X, y)):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y[train_index], y[test_index]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        tracemalloc.start()
        start_time = time.time()

        model.fit(X_train, y_train)

        end_time = time.time()
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(f"  Fold {fold + 1}/10 | TrainTime(s): {end_time - start_time:.4f}")

        y_pred_proba = model.predict_proba(X_test)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba[:, 1])

        acc_scores.append(acc)
        f1_scores.append(f1)
        auc_scores.append(auc)

        time_list.append(end_time - start_time)
        mem_list.append(peak / 1024 ** 2)

        fold_metrics[model_name]["acc"].append(acc)
        fold_metrics[model_name]["f1"].append(f1)
        fold_metrics[model_name]["auc"].append(auc)

    results.append({
        "Model": model_name,
        "Accuracy": f"{np.mean(acc_scores):.4f}",
        "F1-Score": f"{np.mean(f1_scores):.4f}",
        "AUC": f"{np.mean(auc_scores):.4f}",
        "TrainTime(s)": f"{np.mean(time_list):.4f}",
        "Memory(MB)": f"{np.mean(mem_list):.4f}"
    })

# --------------------------------------------------------------------------------------------------
# Output Comparison Table
# --------------------------------------------------------------------------------------------------
results_df = pd.DataFrame(results)
print("\n\n=== Final Comparison Results (10-Fold CV) ===")
print(results_df.to_string(index=False))
