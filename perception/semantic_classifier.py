"""
Lightweight Synthetic-Trained RGB-D Semantic Object Classifier.

Trained offline/deterministically on labelled synthetic RGB-D geometric &
colorimetric feature vectors (metric dimensions, aspect, fill ratio, surface
profile, rim dip, normalized RGB/HSV) with explicit out-of-distribution /
uncertainty rejection ("unknown").

Provides a learned baseline to compare against the heuristic geometry
classifier in RGBDObjectDetector without using any simulator metadata.
"""

from typing import Dict, List, Tuple, Optional
import math
import numpy as np


CATEGORIES: Tuple[str, ...] = (
    "marker",
    "can",
    "box",
    "mug",
    "bowl",
    "apple",
    "sponge",
    "tray",
    "cube",
    "cylinder",
    "sphere",
)

# Synthetic prototype distributions: (mean_features, std_features)
# Features: [min_span, max_span, dy_m, aspect, fill_ratio, top_drop, rim_dip, sat, val]
_SYNTHETIC_SPECS: Dict[str, Tuple[Tuple[float, ...], Tuple[float, ...]]] = {
    "marker":   ((0.022, 0.125, 0.020, 5.50, 0.85, 0.10, 0.000, 0.25, 0.25), (0.006, 0.020, 0.006, 1.50, 0.12, 0.08, 0.002, 0.25, 0.25)),
    "can":      ((0.067, 0.069, 0.101, 1.03, 0.78, 0.04, 0.000, 0.55, 0.60), (0.008, 0.008, 0.012, 0.12, 0.10, 0.05, 0.002, 0.25, 0.25)),
    "box":      ((0.045, 0.110, 0.065, 1.65, 0.92, 0.04, 0.000, 0.45, 0.55), (0.022, 0.028, 0.040, 0.60, 0.08, 0.05, 0.002, 0.30, 0.25)),
    "mug":      ((0.085, 0.110, 0.082, 1.25, 0.74, 0.12, 0.006, 0.55, 0.55), (0.012, 0.016, 0.012, 0.18, 0.12, 0.08, 0.004, 0.25, 0.25)),
    "bowl":     ((0.145, 0.158, 0.054, 1.08, 0.76, 0.15, 0.008, 0.55, 0.55), (0.018, 0.018, 0.010, 0.12, 0.10, 0.08, 0.005, 0.25, 0.25)),
    "apple":    ((0.072, 0.075, 0.071, 1.04, 0.76, 0.22, 0.000, 0.60, 0.55), (0.008, 0.008, 0.008, 0.10, 0.08, 0.06, 0.002, 0.25, 0.25)),
    "sponge":   ((0.076, 0.110, 0.020, 1.44, 0.91, 0.04, 0.000, 0.65, 0.75), (0.010, 0.012, 0.006, 0.20, 0.08, 0.05, 0.002, 0.25, 0.20)),
    "tray":     ((0.155, 0.198, 0.022, 1.25, 0.90, 0.05, 0.004, 0.15, 0.45), (0.018, 0.020, 0.008, 0.15, 0.10, 0.05, 0.004, 0.15, 0.20)),
    "cube":     ((0.055, 0.056, 0.055, 1.04, 0.94, 0.03, 0.000, 0.75, 0.75), (0.008, 0.008, 0.008, 0.10, 0.07, 0.04, 0.002, 0.25, 0.25)),
    "cylinder": ((0.058, 0.062, 0.045, 1.06, 0.78, 0.04, 0.000, 0.65, 0.65), (0.012, 0.012, 0.020, 0.12, 0.08, 0.05, 0.002, 0.30, 0.25)),
    "sphere":   ((0.050, 0.052, 0.050, 1.04, 0.76, 0.22, 0.000, 0.65, 0.65), (0.010, 0.010, 0.010, 0.10, 0.08, 0.06, 0.002, 0.30, 0.25)),
}


class SyntheticRGBDClassifier:
    """
    Lightweight 2-layer MLP trained on synthetic labelled RGB-D feature vectors
    with explicit OOD / low-confidence rejection returning 'unknown'.
    """

    def __init__(self, seed: int = 17, confidence_threshold: float = 0.42):
        self.confidence_threshold = float(confidence_threshold)
        self.categories = list(CATEGORIES)
        self._fit_synthetic(seed=seed)

    def _fit_synthetic(self, seed: int = 17) -> None:
        rng = np.random.default_rng(seed)
        X_list: List[np.ndarray] = []
        y_list: List[int] = []
        samples_per_class = 120
        for idx, cat in enumerate(self.categories):
            mu, sig = _SYNTHETIC_SPECS[cat]
            mu_a = np.asarray(mu, dtype=np.float64)
            sig_a = np.asarray(sig, dtype=np.float64)
            pts = rng.normal(loc=mu_a, scale=sig_a * 0.65, size=(samples_per_class, len(mu)))
            pts[:, :4] = np.maximum(pts[:, :4], 0.005)
            pts[:, 4] = np.clip(pts[:, 4], 0.2, 1.0)
            pts[:, 7:] = np.clip(pts[:, 7:], 0.0, 1.0)
            X_list.append(pts)
            y_list.extend([idx] * samples_per_class)

        X = np.vstack(X_list)
        y = np.asarray(y_list, dtype=np.int64)
        self.feat_mean = X.mean(axis=0)
        self.feat_std = np.maximum(X.std(axis=0), 1e-4)
        Xn = (X - self.feat_mean) / self.feat_std

        # Train lightweight linear-softmax + hidden tanh layer via mini-batch GD
        n_in = Xn.shape[1]
        n_hid = 24
        n_out = len(self.categories)
        self.W1 = rng.normal(0.0, 0.25, size=(n_in, n_hid))
        self.b1 = np.zeros(n_hid, dtype=np.float64)
        self.W2 = rng.normal(0.0, 0.25, size=(n_hid, n_out))
        self.b2 = np.zeros(n_out, dtype=np.float64)

        lr = 0.12
        for _ in range(360):
            h = np.tanh(Xn @ self.W1 + self.b1)
            logits = h @ self.W2 + self.b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / exp_l.sum(axis=1, keepdims=True)

            dlogits = probs.copy()
            dlogits[np.arange(len(y)), y] -= 1.0
            dlogits /= len(y)

            dW2 = h.T @ dlogits + 1e-4 * self.W2
            db2 = dlogits.sum(axis=0)
            dh = dlogits @ self.W2.T
            dz1 = dh * (1.0 - h * h)
            dW1 = Xn.T @ dz1 + 1e-4 * self.W1
            db1 = dz1.sum(axis=0)

            self.W2 -= lr * dW2
            self.b2 -= lr * db2
            self.W1 -= lr * dW1
            self.b1 -= lr * db1

    def predict(
        self,
        min_span: float,
        max_span: float,
        dy_m: float,
        aspect: float,
        fill_ratio: float,
        top_drop: float,
        rim_dip: float,
        sat: float,
        val: float,
    ) -> Tuple[str, float, bool]:
        """
        Predict (semantic_label, confidence, is_uncertain).
        Returns ('unknown', conf, True) when below confidence threshold or OOD.
        """
        x = np.asarray([min_span, max_span, dy_m, aspect, fill_ratio, top_drop, rim_dip, sat, val], dtype=np.float64)
        xn = (x - self.feat_mean) / self.feat_std
        z_dist = float(np.linalg.norm(xn))
        h = np.tanh(xn @ self.W1 + self.b1)
        logits = h @ self.W2 + self.b2
        logits -= logits.max()
        exp_l = np.exp(logits)
        probs = exp_l / exp_l.sum()
        best_idx = int(np.argmax(probs))
        conf = float(probs[best_idx])

        # Reject out-of-distribution or low-confidence detections
        if conf < self.confidence_threshold or z_dist > 6.5:
            return "unknown", round(conf, 3), True
        return self.categories[best_idx], round(conf, 3), False
