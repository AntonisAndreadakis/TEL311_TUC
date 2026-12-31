"""The assistant: TF-IDF features, a regularised softmax classifier that may
answer "not sure", and a nearest-neighbour search for similar documents."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from .text import count_words

FORMAT_VERSION = 1


@dataclass
class Prediction:
    label: str | None       # None: not confident enough to answer
    confidence: float       # probability of the most likely class
    probabilities: dict     # class name -> probability
    known_words: int        # words of the text that the model knows


def _unit_rows(x):
    norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    return sparse.diags(1.0 / np.maximum(norms, 1e-12)) @ x


def fit_softmax(x, y, n_classes, lam):
    """Minimise mean cross-entropy + lam * ||W||^2 (the bias is free)."""
    n, d = x.shape
    target = np.eye(n_classes)[y]

    def objective(theta):
        theta = theta.reshape(d + 1, n_classes)
        w, bias = theta[:-1], theta[-1]
        scores = x @ w + bias
        loss = -np.sum(target * log_softmax(scores, axis=1)) / n
        error = (softmax(scores, axis=1) - target) / n
        grad = np.vstack([x.T @ error + 2 * lam * w, error.sum(axis=0)])
        return loss + lam * np.sum(w * w), grad.ravel()

    result = minimize(objective, np.zeros((d + 1) * n_classes), jac=True,
                      method="L-BFGS-B", options={"maxiter": 1000})
    if not result.success:
        raise RuntimeError(f"training did not converge: {result.message}")
    theta = result.x.reshape(d + 1, n_classes)
    return theta[:-1], theta[-1]


class DocumentAssistant:
    """Fitted model. Create one with ``fit`` or ``load``."""

    def __init__(self, words, classes, idf, weights, bias, vectors, doc_ids,
                 doc_labels, threshold=0.0):
        self.words = np.asarray(words, dtype=str)
        self.classes = tuple(str(c) for c in classes)
        self.idf = np.asarray(idf, dtype=float)
        self.weights = np.asarray(weights, dtype=float)
        self.bias = np.asarray(bias, dtype=float)
        self.vectors = sparse.csr_matrix(vectors)
        self.doc_ids = np.asarray(doc_ids, dtype=str)
        self.doc_labels = np.asarray(doc_labels, dtype=int)
        self.threshold = float(threshold)
        self._index = {word: i for i, word in enumerate(self.words)}

        d, k, n = len(self.words), len(self.classes), len(self.doc_ids)
        if (self.idf.shape != (d,) or self.weights.shape != (d, k)
                or self.bias.shape != (k,) or self.vectors.shape != (n, d)
                or self.doc_labels.shape != (n,)):
            raise ValueError("the parts of the model do not fit together")

    @classmethod
    def fit(cls, corpus, lam, threshold=0.0):
        n = corpus.counts.shape[0]
        df = np.asarray((corpus.counts > 0).sum(axis=0)).ravel()
        # A word that no training document contains gets weight 0.
        idf = np.where(df > 0, np.log(n / np.maximum(df, 1)), 0.0)
        x = cls._tfidf(corpus.counts, idf)
        weights, bias = fit_softmax(x, corpus.y, len(corpus.classes), lam)
        return cls(corpus.words, corpus.classes, idf, weights, bias, x,
                   corpus.doc_ids, corpus.y, threshold)

    @staticmethod
    def _tfidf(counts, idf):
        tf = sparse.csr_matrix(counts, dtype=float, copy=True)
        tf.eliminate_zeros()
        tf.data = 1.0 + np.log(tf.data)
        return sparse.csr_matrix(_unit_rows(tf @ sparse.diags(idf)))

    def probabilities(self, counts):
        """Class probabilities for every row of a documents x words matrix."""
        x = self._tfidf(counts, self.idf)
        return softmax(x @ self.weights + self.bias, axis=1)

    def _counts(self, text):
        found = {self._index[w]: c for w, c in count_words(text).items()
                 if w in self._index}
        columns = list(found)
        counts = sparse.csr_matrix(
            (list(found.values()), ([0] * len(columns), columns)),
            shape=(1, len(self.words)), dtype=float)
        return counts, int(sum(found.values()))

    def classify(self, text):
        """Predict the class of a text, or no class when unsure."""
        counts, known = self._counts(text)
        p = self.probabilities(counts)[0]
        best = int(np.argmax(p))
        sure = known > 0 and p[best] >= self.threshold
        return Prediction(self.classes[best] if sure else None, float(p[best]),
                          dict(zip(self.classes, map(float, p))), known)

    def similar(self, text, n=5):
        """The n training documents nearest to the text by cosine similarity,
        as (document id, class, similarity). Unrelated ones are left out."""
        counts, _ = self._counts(text)
        scores = np.asarray(
            (self.vectors @ self._tfidf(counts, self.idf).T).todense()).ravel()
        order = np.argsort(-scores, kind="stable")[:n]
        return [(str(self.doc_ids[i]), self.classes[self.doc_labels[i]],
                 float(scores[i])) for i in order if scores[i] > 0]

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        v = self.vectors
        with open(path, "wb") as file:
            np.savez_compressed(
                file, version=FORMAT_VERSION, words=self.words,
                classes=np.array(self.classes), idf=self.idf,
                weights=self.weights, bias=self.bias, doc_ids=self.doc_ids,
                doc_labels=self.doc_labels, threshold=self.threshold,
                v_data=v.data, v_indices=v.indices, v_indptr=v.indptr)

    @classmethod
    def load(cls, path):
        # allow_pickle=False: a model file can hold data but never code
        with np.load(path, allow_pickle=False) as f:
            if "version" not in f or int(f["version"]) != FORMAT_VERSION:
                raise ValueError(f"{path} is not a supported model file")
            shape = (len(f["doc_ids"]), len(f["words"]))
            vectors = sparse.csr_matrix(
                (f["v_data"], f["v_indices"], f["v_indptr"]), shape=shape)
            vectors.check_format(full_check=True)
            return cls(f["words"], f["classes"], f["idf"], f["weights"],
                       f["bias"], vectors, f["doc_ids"], f["doc_labels"],
                       float(f["threshold"]))
