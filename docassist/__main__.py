"""Command line: python -m docassist {train,classify,similar} --help"""

import argparse
import sys
from pathlib import Path

from .corpus import drop_duplicates, load_webkb
from .model import DocumentAssistant
from .training import train

DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "webkb.npz"
MAX_BYTES = 5_000_000


def fraction(text):
    value = float(text)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError("must be above 0 and at most 1")
    return value


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def read_text(source):
    """Read a UTF-8 text file, or standard input when source is '-'."""
    if source == "-":
        data = sys.stdin.buffer.read(MAX_BYTES + 1)
    else:
        with open(source, "rb") as file:
            data = file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError(f"the text is larger than {MAX_BYTES:,} bytes")
    return data.decode("utf-8", errors="replace")


def print_report(report, classes):
    print(f"Documents: {report['documents']} "
          f"({report['test_documents']} kept aside for the test)")
    print("Cross-validated macro-F1 per lambda: " + ", ".join(
        f"{lam:g}: {f1:.1%}" for lam, f1 in report["cv_macro_f1"].items()))
    print(f"Chosen: lambda = {report['lambda']:g}, "
          f"threshold = {report['threshold']:.3f}\n")
    print("Test part")
    print(f"  always the largest class : {report['baseline']:.1%}")
    print(f"  accuracy, always answers : {report['accuracy']:.1%}")
    print(f"  macro-F1                 : {report['macro_f1']:.1%}")
    print(f"  answers given            : {report['coverage']:.1%}")
    if report["answered_accuracy"] is not None:
        print(f"  accuracy of those        : {report['answered_accuracy']:.1%}")
    print("\nConfusion matrix (row: true, column: predicted)")
    print(" " * 9 + "".join(f"{c:>9}" for c in classes))
    for name, row in zip(classes, report["confusion"]):
        print(f"{name:<9}" + "".join(f"{n:>9}" for n in row))


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="docassist", description="Classify documents and find similar ones")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("train", help="train on the pages of exercise 3.1")
    p.add_argument("--target-accuracy", type=fraction, default=0.95,
                   help="accuracy wanted for the answers given (default 0.95)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)

    for name, text in (("classify", "predict the class of a text"),
                       ("similar", "find the most similar training pages")):
        p = commands.add_parser(name, help=text)
        p.add_argument("file", help="plain English text file, or - for stdin")
        p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
        if name == "similar":
            p.add_argument("-n", type=positive_int, default=5)
    args = parser.parse_args(argv)

    if args.command == "train":
        assistant, report = train(drop_duplicates(load_webkb()),
                                  target=args.target_accuracy, seed=args.seed)
        print_report(report, assistant.classes)
        assistant.save(args.model)
        print(f"\nModel trained on all documents saved to {args.model}")
        return

    if not args.model.is_file():
        parser.error(f"no model at {args.model}; run 'train' first")
    try:
        text = read_text(args.file)
        assistant = DocumentAssistant.load(args.model)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if args.command == "classify":
        result = assistant.classify(text)
        print(f"Class: {result.label or 'not sure'}")
        for name, p in sorted(result.probabilities.items(),
                              key=lambda item: -item[1]):
            print(f"  {name:<9} {p:.1%}")
        print(f"Known words in the text: {result.known_words}")
    else:
        matches = assistant.similar(text, args.n)
        if not matches:
            print("No similar documents.")
        for doc_id, label, score in matches:
            print(f"{score:.3f}  {label:<9} {doc_id}")


if __name__ == "__main__":
    main()
