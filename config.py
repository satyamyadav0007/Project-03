from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
IMAGE_HEIGHT = 32
IMAGE_WIDTH = 32
CHANNELS = 3
NUM_CLASSES = 10
BATCH_SIZE = 64
MAX_EPOCHS = 20  # At least 10 epochs; early stopping may stop sooner.
VALIDATION_SPLIT = 0.10
RANDOM_SEED = 42
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
