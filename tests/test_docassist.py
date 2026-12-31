"""Tests of the docassist package."""

import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import check_grad

pytest.importorskip("snowballstemmer")

from docassist import DocumentAssistant
from docassist import __main__ as cli
from docassist import model as model_module
from docassist.corpus import Corpus, drop_duplicates, load_webkb
from docassist.text import count_words
from docassist.training import (NEVER, choose_threshold, confusion_matrix,
                                macro_f1, stratified_folds, train)


def tiny_corpus():
    counts = sparse.csr_matrix(np.array(
        [[3, 1, 0, 0], [2, 0, 0, 1], [0, 0, 4, 1], [0, 1, 2, 0]], dtype=float))
    return Corpus(counts, np.array([0, 0, 1, 1]),
                  np.array(["a1", "a2", "b1", "b2"]),
                  np.array(["exam", "page", "robot", "home"]), ("course", "lab"))


@pytest.fixture(scope="module")
def webkb():
    return drop_duplicates(load_webkb())


def test_words_are_stemmed_like_the_corpus():
    assert count_words("Accelerating, ACADEMIC academics!") == {
        "acceler": 1, "academ": 2}


def test_corpus_is_loaded_and_deduplicated(webkb):
    raw = load_webkb()
    assert raw.counts.shape == (1396, 4749)
    assert np.bincount(raw.y).tolist() == [310, 374, 168, 544]
    dense = webkb.counts.toarray()
    assert len(np.unique(dense, axis=0)) == len(dense) < 1396


def test_training_gradient_is_correct(monkeypatch):
    captured = {}
    real = model_module.minimize

    def spy(objective, start, **kwargs):
        captured["objective"], captured["size"] = objective, start.size
        return real(objective, start, **kwargs)

    monkeypatch.setattr(model_module, "minimize", spy)
    DocumentAssistant.fit(tiny_corpus(), lam=0.01)
    f = captured["objective"]
    theta = np.random.default_rng(0).normal(size=captured["size"])
    assert check_grad(lambda t: f(t)[0], lambda t: f(t)[1], theta) < 1e-5


def test_classify_and_similar():
    assistant = DocumentAssistant.fit(tiny_corpus(), lam=1e-3)
    assert assistant.classify("Exams and more exams").label == "course"
    assert assistant.classify("robots").label == "lab"
    assert assistant.similar("robot", n=1)[0][:2] == ("b1", "lab")
    assert all(m[1] == "lab" for m in assistant.similar("robot"))


def test_abstains_when_unsure_or_without_known_words():
    assistant = DocumentAssistant.fit(tiny_corpus(), lam=1e-3, threshold=NEVER)
    assert assistant.classify("exam").label is None
    assistant.threshold = 0.0
    result = assistant.classify("καλημέρα 123")
    assert result.label is None
    assert result.known_words == 0
    assert assistant.similar("") == []


def test_save_and_load_give_the_same_answers(tmp_path):
    assistant = DocumentAssistant.fit(tiny_corpus(), lam=1e-3, threshold=0.6)
    path = tmp_path / "new folder" / "model.npz"
    assistant.save(path)
    loaded = DocumentAssistant.load(path)
    assert loaded.classify("exam page") == assistant.classify("exam page")
    assert loaded.similar("robot page") == assistant.similar("robot page")


def test_load_rejects_other_files(tmp_path):
    other = tmp_path / "other.npz"
    np.savez(other, version=99)
    with pytest.raises(ValueError, match="not a supported model"):
        DocumentAssistant.load(other)
    pickled = tmp_path / "pickled.npz"
    np.savez(pickled, version=np.array([{"x": 1}], dtype=object))
    with pytest.raises(ValueError):
        DocumentAssistant.load(pickled)


def test_threshold_covers_most_documents_at_the_target():
    p = np.array([[.9, .1], [.8, .2], [.7, .3], [.6, .4]])
    y = np.array([0, 0, 1, 0])
    assert choose_threshold(p, y, 1.0) == pytest.approx(.8)
    assert choose_threshold(p, y, .75) == pytest.approx(.6)
    assert choose_threshold(p, 1 - np.zeros(4, int), 1.0) == NEVER
    tied = np.array([[.8, .2], [.8, .2]])
    assert choose_threshold(tied, np.array([0, 1]), 1.0) == NEVER


def test_macro_f1_by_hand():
    matrix = confusion_matrix(np.array([0, 0, 1]), np.array([0, 1, 1]), 2)
    assert matrix.tolist() == [[1, 1], [0, 1]]
    assert macro_f1(matrix) == pytest.approx(2 / 3)


def test_folds_are_stratified():
    y = np.repeat([0, 1], [50, 20])
    folds = stratified_folds(y, 5, np.random.default_rng(0))
    for fold in range(5):
        assert np.bincount(y[folds == fold]).tolist() == [10, 4]


def test_random_labels_score_near_chance(webkb):
    """The lesson of exercise 4.1: with no signal, an honest evaluation must
    not report one."""
    rng = np.random.default_rng(0)
    shuffled = webkb.subset(np.arange(len(webkb.y)))
    shuffled.y = rng.permutation(webkb.y)
    _, report = train(shuffled, n_folds=3, lambdas=(1e-3,))
    assert report["accuracy"] < report["baseline"] + 0.08


def test_beats_the_knn_of_exercise_3_1(webkb):
    _, report = train(webkb, n_folds=3, lambdas=(1e-4,))
    assert report["accuracy"] > 0.80     # k-NN: 71-77 %
    assert report["answered_accuracy"] > report["accuracy"]


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A models folder with a small model, and a current folder with a text."""
    models, here = tmp_path / "models", tmp_path / "here"
    here.mkdir()
    monkeypatch.setattr(cli, "MODELS_DIR", models)
    monkeypatch.chdir(here)
    DocumentAssistant.fit(tiny_corpus(), lam=1e-3).save(models / "webkb.npz")
    (here / "text.txt").write_text("The robots of our lab", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("robots", encoding="utf-8")
    return tmp_path


def test_command_line(workspace, capsys):
    cli.main(["classify", "text.txt"])
    assert "Class: lab" in capsys.readouterr().out
    cli.main(["similar", "text.txt", "-n", "1"])
    assert "b1" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["classify", "text.txt", "--model", "missing.npz"])


def test_reads_text_only_from_the_current_folder(workspace, capsys):
    for path in ("../outside.txt", str(workspace / "outside.txt")):
        with pytest.raises(SystemExit):
            cli.main(["classify", path])
        assert "must be inside" in capsys.readouterr().err


def test_models_stay_in_the_models_folder(workspace, capsys, monkeypatch):
    monkeypatch.setattr(cli, "train", lambda *a, **k: pytest.fail("trained"))
    for path in ("../stolen.npz", str(workspace / "stolen.npz")):
        for command in (["train"], ["classify", "text.txt"]):
            with pytest.raises(SystemExit):
                cli.main([*command, "--model", path])
            assert "must be inside" in capsys.readouterr().err
    assert not (workspace / "stolen.npz").exists()
