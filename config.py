import os

# Hyperparameters
IMAGE_SIZE = 1024
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
EPOCHS = 50
NUM_CLASSES = 5  # 0=no damage, 1=minor, 2=major, 3=destroyed, 4=background

# Paths
DATA_ROOT_PATH = os.path.abspath("./data/archive")
TRAIN_PATH = os.path.join(DATA_ROOT_PATH, "train", "train")
TEST_PATH = os.path.join(DATA_ROOT_PATH, "test", "test")
CHECKPOINT_PATH = os.path.abspath("./checkpoints")
LOGS_PATH = os.path.abspath("./logs")
PREDICTIONS_PATH = os.path.abspath("./predictions")

# xView2 Specific Labels
DAMAGE_COLOR_MAP = {
    0: (0, 255, 0),    # No Damage (Green)
    1: (255, 255, 0),  # Minor Damage (Yellow)
    2: (255, 165, 0),  # Major Damage (Orange)
    3: (255, 0, 0),    # Destroyed (Red)
    4: (0, 0, 0)       # Background (Black)
}

# Training Stage 1 and 2 Model Names
STAGE1_MODEL_NAME = "localiser_resnet34.pth"
STAGE2_MODEL_NAME = "damage_classifier_siamese_resnet34.pth"

# Device configuration
try:
    import torch
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except ImportError:
    DEVICE = "cpu"

# WandB Config
WANDB_PROJECT = "xview2-satellite-change-detection"
