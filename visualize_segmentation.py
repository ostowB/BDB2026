"""Launch the training route browser from the repository root."""
from segmentation.visualize_segmentation import browse, training_attempts


if __name__ == "__main__":
    browse(training_attempts())
