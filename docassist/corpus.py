"""Load the labelled web pages of exercise 3.1."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

DATA_DIR = (Path(__file__).resolve().parents[1]
            / "3ο Project" / "exercise3_1" / "Data")
CLASSES = ("course", "faculty", "project", "student")


@dataclass
class Corpus:
    counts: sparse.csr_matrix   # documents x words
    y: np.ndarray               # class index of every document
    doc_ids: np.ndarray
    words: np.ndarray
    classes: tuple

    def subset(self, index):
        return Corpus(self.counts[index], self.y[index], self.doc_ids[index],
                      self.words, self.classes)


def load_webkb(data_dir=DATA_DIR):
    """Read the four term-document matrices into one corpus."""
    counts, y, doc_ids, words = [], [], [], None
    for label, name in enumerate(CLASSES):
        table = pd.read_csv(Path(data_dir) / f"{name}_TDM.csv", sep=";",
                            index_col=0, keep_default_na=False)
        columns = table.columns.to_numpy(dtype=str)
        if words is None:
            words = columns
        elif not np.array_equal(words, columns):
            raise ValueError(f"{name}_TDM.csv has a different vocabulary")
        counts.append(sparse.csr_matrix(table.to_numpy(dtype=float)))
        y.append(np.full(len(table), label))
        doc_ids.append(table.index.to_numpy(dtype=str))
    return Corpus(sparse.vstack(counts, format="csr"), np.concatenate(y),
                  np.concatenate(doc_ids), words, CLASSES)


def drop_duplicates(corpus):
    """Keep the first of every group of documents with identical counts, so
    that the same page cannot be in both the training and the test part."""
    seen, keep = set(), []
    for i in range(corpus.counts.shape[0]):
        row = corpus.counts[i]
        key = (row.indices.tobytes(), row.data.tobytes())
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return corpus.subset(np.array(keep))
