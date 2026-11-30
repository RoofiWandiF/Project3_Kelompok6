import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import (
    train_test_split, GridSearchCV, StratifiedKFold,
    RepeatedStratifiedKFold, cross_val_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.inspection import permutation_importance

FEATURE_KEYS = [
    "sepal_length", "sepal_width", "petal_length", "petal_width"
]
FEATURES = [
    "Sepal Length (cm)", "Sepal Width (cm)",
    "Petal Length (cm)", "Petal Width (cm)"
]
CLASS_NAMES = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
DISPLAY_NAMES = ["Iris setosa", "Iris versicolor", "Iris virginica"]
CLASS_COLORS = ["#76a98b", "#d8a85e", "#8b83b8"]
RANDOM_STATE = 42
TEST_SIZE = 0.2


class IrisModels:
    """Memuat data Iris lokal dan melatih model sesuai notebook Project 3."""

    def __init__(self):
        data_path = Path(__file__).resolve().parent / "dataset" / "iris.data"
        columns = FEATURE_KEYS + ["species"]
        df = pd.read_csv(data_path, header=None, names=columns, skip_blank_lines=True)
        df["species"] = df["species"].astype(str).str.strip()
        for feature in FEATURE_KEYS:
            df[feature] = pd.to_numeric(df[feature], errors="coerce")
        df = df.dropna().reset_index(drop=True)

        self.df = df
        self.X = df[FEATURE_KEYS]
        self.y = df["species"]
        self.class_names = CLASS_NAMES

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=TEST_SIZE,
            random_state=RANDOM_STATE, stratify=self.y
        )
        self.cv5 = StratifiedKFold(
            n_splits=5, shuffle=True, random_state=RANDOM_STATE
        )
        self.repeated_cv = RepeatedStratifiedKFold(
            n_splits=5, n_repeats=3, random_state=RANDOM_STATE
        )

        # KNN tuning: StandardScaler is fitted inside each CV fold.
        knn_pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier())
        ])
        self.knn_search = GridSearchCV(
            knn_pipeline,
            {
                "classifier__n_neighbors": [1, 3, 5, 7, 9, 11, 13, 15],
                "classifier__weights": ["uniform", "distance"]
            },
            cv=self.cv5, scoring="accuracy", n_jobs=-1
        )
        self.knn_search.fit(self.X_train, self.y_train)
        self.knn = self.knn_search.best_estimator_
        self.best_k = int(self.knn_search.best_params_["classifier__n_neighbors"])

        # Random Forest tuning uses the same training split and 5-fold CV.
        self.rf_search = GridSearchCV(
            RandomForestClassifier(random_state=RANDOM_STATE),
            {
                "n_estimators": [100, 200, 300],
                "max_depth": [None, 3, 5, 10],
                "min_samples_leaf": [1, 2, 4]
            },
            cv=self.cv5, scoring="accuracy", n_jobs=-1
        )
        self.rf_search.fit(self.X_train, self.y_train)
        self.rf = self.rf_search.best_estimator_

        self.knn_cv_repeated = cross_val_score(
            self.knn, self.X_train, self.y_train,
            cv=self.repeated_cv, scoring="accuracy", n_jobs=-1
        )
        self.rf_cv_repeated = cross_val_score(
            self.rf, self.X_train, self.y_train,
            cv=self.repeated_cv, scoring="accuracy", n_jobs=-1
        )

    def _metrics(self, model):
        pred = model.predict(self.X_test)
        precision, recall, f1, _ = __import__(
            "sklearn.metrics", fromlist=["precision_recall_fscore_support"]
        ).precision_recall_fscore_support(
            self.y_test, pred, labels=CLASS_NAMES, zero_division=0
        )
        return {
            "accuracy": round(float(accuracy_score(self.y_test, pred)), 4),
            "precision": [round(float(v), 4) for v in precision],
            "recall": [round(float(v), 4) for v in recall],
            "f1": [round(float(v), 4) for v in f1],
            "confusion_matrix": confusion_matrix(
                self.y_test, pred, labels=CLASS_NAMES
            ).tolist(),
            "report": classification_report(
                self.y_test, pred, labels=CLASS_NAMES,
                target_names=DISPLAY_NAMES, output_dict=True,
                zero_division=0
            )
        }

    def overview(self):
        return {
            "total": int(len(self.df)),
            "features": FEATURES,
            "classes": [
                {
                    "name": DISPLAY_NAMES[i],
                    "count": int((self.y == CLASS_NAMES[i]).sum()),
                    "color": CLASS_COLORS[i]
                }
                for i in range(3)
            ],
            "train_count": int(len(self.X_train)),
            "test_count": int(len(self.X_test)),
            "split": "80% training / 20% testing",
            "best_k": self.best_k,
            "note": "Split stratified 80:20, random_state=42; tuning menggunakan Stratified 5-Fold CV pada data latih."
        }

    def dataset_rows(self, limit=150):
        rows = []
        for i, row in self.df.head(limit).iterrows():
            rows.append({
                "id": int(i + 1),
                **{key: float(row[key]) for key in FEATURE_KEYS},
                "species": DISPLAY_NAMES[CLASS_NAMES.index(row["species"])]
            })
        return rows

    def predict(self, features, k=None, trees=None):
        sample = pd.DataFrame([features], columns=FEATURE_KEYS)
        selected_k = self.best_k if k is None else int(k)
        selected_k = max(1, min(selected_k, len(self.X_train)))
        knn = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(
                n_neighbors=selected_k,
                weights=self.knn.named_steps["classifier"].weights
            ))
        ])
        knn.fit(self.X_train, self.y_train)
        knn_pred = knn.predict(sample)[0]

        scaled_train = knn.named_steps["scaler"].transform(self.X_train)
        scaled_sample = knn.named_steps["scaler"].transform(sample)
        distances = np.linalg.norm(scaled_train - scaled_sample, axis=1)
        nearest_idx = np.argsort(distances)[:selected_k]
        neighbors = [{
            "species": DISPLAY_NAMES[CLASS_NAMES.index(self.y_train.iloc[idx])],
            "distance": round(float(distances[idx]), 4),
            "features": [round(float(v), 2) for v in self.X_train.iloc[idx].to_numpy()]
        } for idx in nearest_idx]
        vote_counts = {
            DISPLAY_NAMES[i]: sum(
                1 for n in neighbors if n["species"] == DISPLAY_NAMES[i]
            ) for i in range(3)
        }

        tree_count = int(trees) if trees is not None else int(
            self.rf_search.best_params_["n_estimators"]
        )
        rf = RandomForestClassifier(
            **{**self.rf_search.best_params_, "n_estimators": tree_count},
            random_state=RANDOM_STATE
        )
        rf.fit(self.X_train, self.y_train)
        rf_pred = rf.predict(sample)[0]
        # Menghitung prediksi dari setiap Decision Tree
        tree_votes = [
            int(tree.predict(sample.to_numpy())[0])
            for tree in rf.estimators_
        ]

        # Menghitung jumlah voting berdasarkan indeks kelas
        votes = [
            sum(v == i for v in tree_votes)
            for i in range(len(CLASS_NAMES))
        ]

        return {
            "input": dict(zip(FEATURE_KEYS, [float(v) for v in features])),
            "knn": {
                "prediction": DISPLAY_NAMES[CLASS_NAMES.index(knn_pred)],
                "class_index": CLASS_NAMES.index(knn_pred),
                "votes": vote_counts,
                "neighbors": neighbors,
                "k": selected_k
            },
            "random_forest": {
                "prediction": DISPLAY_NAMES[CLASS_NAMES.index(rf_pred)],
                "class_index": CLASS_NAMES.index(rf_pred),
                "votes": {DISPLAY_NAMES[i]: int(votes[i]) for i in range(3)},
                "tree_count": tree_count,
                "vote_percent": [round(v / tree_count * 100, 1) for v in votes]
            }
        }

    def evaluation(self):
        knn_metrics = self._metrics(self.knn)
        rf_metrics = self._metrics(self.rf)
        importance = self.rf.feature_importances_
        permutation = permutation_importance(
            self.rf, self.X_test, self.y_test,
            n_repeats=30, random_state=RANDOM_STATE, scoring="accuracy"
        )
        return {
            "classes": DISPLAY_NAMES,
            "knn": {
                **knn_metrics,
                "cv_accuracy": round(float(self.knn_cv_repeated.mean()), 4),
                "cv_std": round(float(self.knn_cv_repeated.std()), 4)
            },
            "random_forest": {
                **rf_metrics,
                "cv_accuracy": round(float(self.rf_cv_repeated.mean()), 4),
                "cv_std": round(float(self.rf_cv_repeated.std()), 4)
            },
            "feature_importance": [
                {
                    "feature": FEATURES[i],
                    "value": round(float(importance[i]), 4),
                    "permutation": round(float(permutation.importances_mean[i]), 4)
                }
                for i in np.argsort(importance)[::-1]
            ],
            "method": {
                "test_size": TEST_SIZE,
                "random_state": RANDOM_STATE,
                "validation": "RepeatedStratifiedKFold (5 folds x 3 repeats)",
                "knn": f"StandardScaler + GridSearchCV; best params={self.knn_search.best_params_}",
                "random_forest": f"GridSearchCV; best params={self.rf_search.best_params_}"
            }
        }


# ---------------------------------------------------------------------------
# Cache model (untuk deploy di Vercel)
#
# Melatih model (GridSearchCV) memakan waktu puluhan detik. Di server
# serverless itu terjadi setiap server "bangun", jadi hasil training disimpan
# sekali di model_cache.joblib lalu tinggal dimuat. Jika file cache tidak ada,
# tidak cocok dengan model.py/dataset saat ini, atau gagal dimuat, program
# otomatis melatih ulang seperti biasa.
#
# Setelah mengubah model.py atau dataset/iris.data, buat ulang cache dengan:
#     python build_cache.py
# ---------------------------------------------------------------------------
import hashlib

import joblib

_BASE_DIR = Path(__file__).resolve().parent
CACHE_FILE = _BASE_DIR / "model_cache.joblib"


def _source_fingerprint():
    """Sidik jari model.py + dataset (akhir baris dinormalkan: Windows/Linux)."""
    digest = hashlib.sha256()
    for path in (Path(__file__).resolve(), _BASE_DIR / "dataset" / "iris.data"):
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def save_models_cache(models=None):
    models = models or IrisModels()
    joblib.dump(
        {"fingerprint": _source_fingerprint(), "models": models},
        CACHE_FILE, compress=3
    )
    return models


def load_models():
    if CACHE_FILE.exists():
        try:
            cached = joblib.load(CACHE_FILE)
            if cached.get("fingerprint") == _source_fingerprint():
                return cached["models"]
            print("[model] Cache tidak cocok dengan model.py/dataset; melatih ulang.")
        except Exception as exc:  # cache rusak / beda versi library
            print(f"[model] Cache gagal dimuat ({exc!r}); melatih ulang.")
    return IrisModels()
