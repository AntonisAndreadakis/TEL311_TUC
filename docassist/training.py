"""Choose the settings on a development part, measure once on a test part."""

import numpy as np

from .model import DocumentAssistant

LAMBDAS = (1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6)
NEVER = 2.0   # a threshold no probability reaches


def stratified_folds(y, n_folds, rng):
    """Fold number of every document; every class is spread evenly."""
    folds = np.empty(len(y), dtype=int)
    for c in np.unique(y):
        index = rng.permutation(np.flatnonzero(y == c))
        folds[index] = np.arange(len(index)) % n_folds
    return folds


def confusion_matrix(y, predicted, n_classes):
    """Rows: true class. Columns: predicted class."""
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(matrix, (y, predicted), 1)
    return matrix


def macro_f1(matrix):
    """Mean F1 of the classes, so that small classes count as much as big."""
    total = matrix.sum(axis=0) + matrix.sum(axis=1)
    return float(np.mean(2 * np.diag(matrix) / np.maximum(total, 1)))


def out_of_fold(corpus, lam, folds):
    """Probabilities for every document from a model that never saw it."""
    p = np.empty((len(corpus.y), len(corpus.classes)))
    for fold in np.unique(folds):
        held_out = folds == fold
        model = DocumentAssistant.fit(corpus.subset(~held_out), lam)
        p[held_out] = model.probabilities(corpus.counts[held_out])
    return p


def choose_threshold(p, y, target):
    """Lowest confidence at which the accepted answers reach the target
    accuracy, i.e. the one that answers the most documents."""
    confidence = p.max(axis=1)
    order = np.argsort(-confidence, kind="stable")
    correct = (p.argmax(axis=1) == y)[order]
    accuracy = np.cumsum(correct) / np.arange(1, len(y) + 1)
    # Equal confidences are accepted together: cut only where it changes.
    ordered = confidence[order]
    last_of_tie = np.append(ordered[:-1] != ordered[1:], True)
    good = np.flatnonzero((accuracy >= target) & last_of_tie)
    return float(ordered[good[-1]]) if len(good) else NEVER


def train(corpus, target=0.95, seed=0, n_folds=5, lambdas=LAMBDAS):
    """Return (assistant, report).

    One fifth of the documents is set aside as the test part. The
    regularisation and the threshold come from cross validation on the rest.
    The report describes the model trained without the test part; the returned
    assistant uses the same settings but is trained on every document.
    """
    rng = np.random.default_rng(seed)
    is_test = stratified_folds(corpus.y, 5, rng) == 0
    dev, test = corpus.subset(~is_test), corpus.subset(is_test)
    k = len(corpus.classes)

    folds = stratified_folds(dev.y, n_folds, rng)
    candidates = {lam: out_of_fold(dev, lam, folds) for lam in lambdas}
    cv_f1 = {lam: macro_f1(confusion_matrix(dev.y, p.argmax(axis=1), k))
             for lam, p in candidates.items()}
    lam = max(cv_f1, key=cv_f1.get)
    threshold = choose_threshold(candidates[lam], dev.y, target)

    p = DocumentAssistant.fit(dev, lam).probabilities(test.counts)
    predicted = p.argmax(axis=1)
    answered = p.max(axis=1) >= threshold
    correct = predicted == test.y
    matrix = confusion_matrix(test.y, predicted, k)
    report = {
        "documents": len(corpus.y), "test_documents": len(test.y),
        "lambda": lam, "cv_macro_f1": cv_f1, "threshold": threshold,
        "baseline": float(np.mean(test.y == np.bincount(dev.y).argmax())),
        "accuracy": float(correct.mean()), "macro_f1": macro_f1(matrix),
        "coverage": float(answered.mean()),
        "answered_accuracy": (float(correct[answered].mean())
                              if answered.any() else None),
        "confusion": matrix,
    }
    return DocumentAssistant.fit(corpus, lam, threshold), report
