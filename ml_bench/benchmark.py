import random
from .metrics import binary_metrics, k_fold_split
from .models import GaussianNaiveBayes, KNNClassifier, LogisticRegression


def make_dataset(n: int = 200, seed: int = 42):
    rng = random.Random(seed)
    x, y = [], []
    for i in range(n):
        label = i % 2
        center = 1.5 if label == 1 else -1.5
        x.append([rng.gauss(center, 1.0), rng.gauss(center * 0.8, 1.1)])
        y.append(label)
    paired = list(zip(x, y))
    rng.shuffle(paired)
    xs, ys = zip(*paired)
    return list(xs), list(ys)


def run_benchmark() -> None:
    x, y = make_dataset()
    folds = k_fold_split(len(y), k=5)
    factories = [
        ("KNN (k=5)", lambda: KNNClassifier(k=5)),
        ("GaussianNB", lambda: GaussianNaiveBayes()),
        ("LogisticRegression", lambda: LogisticRegression(lr=0.1, epochs=300)),
    ]
    print(f"{'MODEL':<22} {'ACC':<8} {'PREC':<8} {'REC':<8} {'F1':<8}")
    for name, factory in factories:
        y_true_all, y_pred_all = [], []
        for tr, va in folds:
            model = factory()
            model.fit([x[i] for i in tr], [y[i] for i in tr])
            y_true_all.extend(y[i] for i in va)
            y_pred_all.extend(model.predict([x[i] for i in va]))
        m = binary_metrics(y_true_all, y_pred_all)
        print(f"{name:<22} {m['accuracy']:<8.4f} {m['precision']:<8.4f} {m['recall']:<8.4f} {m['f1']:<8.4f}")


if __name__ == "__main__":
    run_benchmark()
