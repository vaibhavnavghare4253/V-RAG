from typing import List, Tuple
import numpy as np


class UncertaintyCalibrator:
    """Platt scaling calibrator and calibration evaluation metrics (ECE, Brier, Risk-Coverage)."""

    def __init__(self, scale: float = 1.0, bias: float = 0.0):
        self.scale = scale
        self.bias = bias

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z_clipped = np.clip(z, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    def predict_confidence(self, raw_uncertainty: float) -> float:
        """Map raw uncertainty U in [0, 1] to calibrated probability of correctness."""
        logit = self.scale * (1.0 - raw_uncertainty) + self.bias
        conf = float(self._sigmoid(np.array([logit]))[0])
        return round(conf, 4)

    def fit_platt_scaling(
        self,
        raw_uncertainties: List[float],
        labels: List[int],
        lr: float = 0.2,
        epochs: int = 300,
    ) -> Tuple[float, float]:
        """Fit logistic Platt scaling parameters (scale, bias) minimizing NLL on validation data."""
        if len(raw_uncertainties) != len(labels) or not raw_uncertainties:
            raise ValueError("raw_uncertainties and labels must be non-empty and equal length.")

        x = 1.0 - np.asarray(raw_uncertainties, dtype=np.float64)
        y = np.asarray(labels, dtype=np.float64)

        w = 1.0
        b = 0.0
        for _ in range(epochs):
            preds = self._sigmoid(w * x + b)
            err = preds - y
            grad_w = float(np.mean(err * x))
            grad_b = float(np.mean(err))
            w -= lr * grad_w
            b -= lr * grad_b

        self.scale = round(w, 4)
        self.bias = round(b, 4)
        return self.scale, self.bias

    @staticmethod
    def expected_calibration_error(
        confidences: List[float],
        labels: List[int],
        n_bins: int = 10,
    ) -> float:
        """Compute Expected Calibration Error (ECE) across uniform confidence bins."""
        if not confidences:
            return 0.0
        conf = np.asarray(confidences, dtype=np.float64)
        y = np.asarray(labels, dtype=np.float64)
        bins = np.linspace(0.0, 1.0, n_bins + 1)

        ece = 0.0
        n = len(conf)
        for i in range(n_bins):
            if i == n_bins - 1:
                mask = (conf >= bins[i]) & (conf <= bins[i + 1])
            else:
                mask = (conf >= bins[i]) & (conf < bins[i + 1])
            count = int(np.sum(mask))
            if count > 0:
                acc = float(np.mean(y[mask]))
                avg_conf = float(np.mean(conf[mask]))
                ece += (count / n) * abs(acc - avg_conf)
        return round(float(ece), 4)

    @staticmethod
    def brier_score(confidences: List[float], labels: List[int]) -> float:
        """Compute Brier score (mean squared error of predicted confidence vs binary accuracy)."""
        if not confidences:
            return 0.0
        conf = np.asarray(confidences, dtype=np.float64)
        y = np.asarray(labels, dtype=np.float64)
        return round(float(np.mean((conf - y) ** 2)), 4)

    @staticmethod
    def risk_coverage_curve(
        confidences: List[float],
        labels: List[int],
        thresholds: List[float] | None = None,
    ) -> List[dict]:
        """Compute selective risk (error rate on answered items) vs coverage across thresholds."""
        if not confidences:
            return []
        if thresholds is None:
            thresholds = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

        conf = np.asarray(confidences, dtype=np.float64)
        y = np.asarray(labels, dtype=np.float64)
        n = len(conf)
        curve = []
        for tau in thresholds:
            answered = conf >= tau
            count = int(np.sum(answered))
            coverage = round(count / n, 4)
            risk = round(1.0 - float(np.mean(y[answered])), 4) if count > 0 else 0.0
            curve.append({"threshold": tau, "coverage": coverage, "selective_risk": risk})
        return curve

