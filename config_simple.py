# config_simple.py
import os


class Config:
    # Data parameters
    SAMPLE_RATE = 22050
    DURATION = 5  # seconds - we'll handle variable lengths
    N_MELS = 128
    HOP_LENGTH = 512
    N_FFT = 2048
    FMAX = 8000

    # Training parameters
    BATCH_SIZE = 16  # Smaller batch for raw data
    EPOCHS = 50
    LEARNING_RATE = 0.001
    VALIDATION_SPLIT = 0.2
    TEST_SPLIT = 0.1

    # Model parameters
    NUM_CLASSES = 2
    # Input shape will be dynamic based on audio length

    # Paths
    TRIGGER_DATA_PATH = "data/trigger"  # Raw trigger audio
    NON_TRIGGER_DATA_PATH = "data/non_trigger"  # Raw non-trigger audio
    MODEL_SAVE_PATH = "models"


config = Config()