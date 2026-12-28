"""Run the separation pipeline from the repository root."""
import argparse

from separation import evaluate, model, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="train",
                        choices=["train", "validate", "test", "all"],
                        help="Default: train. Use all to reproduce the frozen analysis.")
    stage = parser.parse_args().stage
    for name, run in [("train", model.main), ("validate", validate.main),
                      ("test", evaluate.main)]:
        if stage in (name, "all"):
            run()


if __name__ == "__main__":
    main()
