# docassist: document assistant, first version

A small AI system built on the exercises. It reads an English text, predicts
which kind of university web page it is (course, faculty, project, student),
says "not sure" when its confidence is low, and finds similar pages.

## Run

From the repository root (needs `numpy`, `scipy`, `pandas`, `snowballstemmer`):

```
python -m docassist train
python -m docassist classify page.txt
python -m docassist similar page.txt -n 5
```

The text file must be in the current folder or below it; use `-` instead of a
file name to read any other text from standard input. `train` takes a few
seconds and writes `docassist/models/webkb.npz`, which is not committed.
`--model NAME` chooses another file, always inside `docassist/models/`.

From Python:

```python
from docassist import DocumentAssistant

assistant = DocumentAssistant.load("docassist/models/webkb.npz")
result = assistant.classify("Lecture notes, homework and the final exam")
print(result.label, result.confidence)   # label is None when not sure
```

## Where each part comes from

| File | Does | Exercise |
|---|---|---|
| `corpus.py` | loads the term counts, removes 19 duplicate pages | 3.1 |
| `text.py` | lower-cases and Porter-stems new text, like the corpus | 3.1 |
| `model.py` | TF-IDF, softmax regression with L2 penalty, cosine search | 2.1, 2.2, 3.1 |
| `training.py` | cross validation, "not sure" threshold, one final test | 4.1 |

## Results

One fifth of the pages is set aside. The penalty and the threshold are chosen
by 5-fold cross validation on the rest, then measured once on the test part.

| | seed 0 | 10 seeds, mean (sd) |
|---|---|---|
| Accuracy when it always answers | 88.4 % | 88.1 % (1.5) |
| Macro-F1 | 86.5 % | 87.2 % (1.7) |
| Share of pages it answers | 78.7 % | 78.9 % (3.2) |
| Accuracy of those answers | 95.0 % | 95.1 % (1.7) |

Always predicting `student` scores 39 %; the k-NN of exercise 3.1 scores
71-77 %. The saved model uses the same settings but is trained on all pages,
so its own accuracy is not measured separately.

## Limits

- It only knows four classes and 4749 English word stems. Text of any other
  kind may still get a confident, wrong class, above all when it is short.
- The corpus holds word counts, not the original text, so plain-text input
  could only be tried on a few sentences, not measured.
- The 95 % target is an average, not a guarantee: over 10 seeds the accuracy
  of the answers ranged from 91.9 % to 97.1 %.
- `project` is the weakest class (22 of 34 test pages found, seed 0).
