"""
config_template.py

Copy this file to config.py and fill in your own paths.
Do NOT upload config.py to GitHub.
"""

# MODEL SETTINGS
# Default model to load ("tiny", "small", "medium", "large-v2")
MODEL_SIZE = "small"

# Local directory where Faster-Whisper models are stored
LOCAL_MODEL_DIR = "PATH_TO_LOCAL_MODEL_DIR"   # for exampel C:/m/faster-whisper

# Device and compute settings
DEVICE = "cpu"
COMPUTE_TYPE = "int8"
BEAM_SIZE = 5

# Improved decoding parameters (used when improved=True)
LENGTH_PENALTY = 1.0
COMPRESSION_RATIO_THRESHOLD = 2.4
NO_SPEECH_THRESHOLD = 0.6
INITIAL_PROMPT = "Transcribe the audio clearly."

# DATA PATHS
# LibriSpeech dataset root
LIBRISPEECH_ROOT = "PATH_TO_LIBRISPEECH_DEV_CLEAN"

# Processed dataset CSV
DATASET_CSV = "PATH_TO_DATASET_CSV"

# Ground truth output folder
GROUND_TRUTH_OUTPUT = "PATH_TO_GROUND_TRUTH_OUTPUT"

# Transcript output folder
TRANSCRIPT_ROOT = "PATH_TO_TRANSCRIPTS"

# Sample audio for test_stt.py
SAMPLE_AUDIO = "PATH_TO_SAMPLE_AUDIO"


# LibriSpeech test-clean (if needed)
TEST_CLEAN_PATH = "PATH_TO_TEST_CLEAN"
TEST_CLEAN_TRANSCRIPTS = "PATH_TO_TEST_CLEAN_TRANSCRIPTS"

# BASELINE / IMPROVED OUTPUT PATHS

TINY_BASELINE_DIR = f"{TRANSCRIPT_ROOT}/tiny_baseline"
TINY_IMPROVED_DIR = f"{TRANSCRIPT_ROOT}/tiny_improved"

SMALL_BASELINE_DIR = f"{TRANSCRIPT_ROOT}/small_baseline"
SMALL_IMPROVED_DIR = f"{TRANSCRIPT_ROOT}/small_improved"