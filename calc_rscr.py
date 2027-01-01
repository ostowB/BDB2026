"""Compatibility entry point for scripts using the original calc_rscr path."""
from rscr import calc_rscr


def __getattr__(name):
    return getattr(calc_rscr, name)


if __name__ == "__main__":
    calc_rscr.main()
