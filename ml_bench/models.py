import math
from collections import Counter
from typing import List, Sequence


class KNNClassifier:
    def __init__(self, k: int = 5) -> None:
        self.k = k
        self.x_train: List[List[float]] = []
        self.y_train: List[int] = []

    def fit(self, x: Sequence[Sequence[float]], y: Sequence[int]) -> None:
        self.x_train = [list(row) for row in x]
        self.y_train = list(y)

    def predict(self, x: Sequence[Sequence[float]]) -> List[int]:
        preds = []
        for row in x:
            dists = [
                (math.dist(row, tx), ty)
                for tx, ty in zip(self.x_train, self.y_train)
            ]
            dists.sort(key=lambda pair: pair[0])
            votes = Counter(label for _, label in dists[: self.k])
            preds.append(votes.most_common(1)[0][0])
        return preds


class GaussianNaiveBayes:
    def __init__(self) -> None:
        self.classes: List[int] = []
        self.priors = {}
        self.means = {}
        self.vars = {}

    def fit(self, x: Sequence[Sequence[float]], y: Sequence[int]) -> None:
        n = len(y)
        self.classes = sorted(set(y))
        n_feat = len(x[0])
        for c in self.classes:
            rows = [row for row, label in zip(x, y) if label == c]
            self.priors[c] = len(rows) / n
            self.means[c] = [sum(r[j] for r in rows) / len(rows) for j in range(n_feat)]
            self.vars[c] = [
                sum((r[j] - self.means[c][j]) ** 2 for r in rows) / max(1, len(rows)) + 1e-6
                for j in range(n_feat)
            ]

    def predict(self, x: Sequence[Sequence[float]]) -> List[int]:
        preds = []
        for row in x:
            best_c, best_lp = self.classes[0], -float("inf")
            for c in self.classes:
                lp = math.log(self.priors[c])
                for val, mu, var in zip(row, self.means[c], self.vars[c]):
                    lp += -0.5 * math.log(2.0 * math.pi * var) - ((val - mu) ** 2) / (2.0 * var)
                if lp > best_lp:
                    best_lp, best_c = lp, c
            preds.append(best_c)
        return preds


class LogisticRegression:
    def __init__(self, lr: float = 0.1, epochs: int = 300) -> None:
        self.lr = lr
        self.epochs = epochs
        self.weights: List[float] = []
        self.bias = 0.0

    def fit(self, x: Sequence[Sequence[float]], y: Sequence[int]) -> None:
        n_feat = len(x[0])
        n = len(y)
        self.weights = [0.0] * n_feat
        self.bias = 0.0
        for _ in range(self.epochs):
            dw = [0.0] * n_feat
            db = 0.0
            for row, label in zip(x, y):
                z = sum(w * xi for w, xi in zip(self.weights, row)) + self.bias
                p = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))
                err = p - label
                for j in range(n_feat):
                    dw[j] += err * row[j]
                db += err
            for j in range(n_feat):
                self.weights[j] -= self.lr * (dw[j] / n)
            self.bias -= self.lr * (db / n)

    def predict(self, x: Sequence[Sequence[float]]) -> List[int]:
        preds = []
        for row in x:
            z = sum(w * xi for w, xi in zip(self.weights, row)) + self.bias
            p = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))
            preds.append(1 if p >= 0.5 else 0)
        return preds
