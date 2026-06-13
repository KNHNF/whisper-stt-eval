"""
config.py

Purpose:
    Central configuration for the STT module. Defines default model size,
    compute type, device selection, and paths for model storage.

Usage:
    from src.stt.config import MODEL_SIZE, LOCAL_MODEL_DIR
"""

# MODEL SETTINGS

# Default model to load ("tiny", "small", "medium", "large-v2")
MODEL_SIZE = "tiny"

# Local directory where Faster-Whisper models are stored.
# Set to your local path to avoid re-downloading (e.g. "C:/models/faster-whisper").
# Leave as "" to download from HuggingFace automatically.
LOCAL_MODEL_DIR = ""

# Device + compute settings
DEVICE = "cpu"
COMPUTE_TYPE = "int8"
BEAM_SIZE = 5

# Improved decoding parameters (used when improved=True)
LENGTH_PENALTY = 1.0
COMPRESSION_RATIO_THRESHOLD = 2.4
NO_SPEECH_THRESHOLD = 0.6
INITIAL_PROMPT = "Transcribe the audio clearly."

# DATA PATHS

# LibriSpeech test-clean (if needed)
TEST_CLEAN_PATH = "data/audio/librispeech/test-clean"
TEST_CLEAN_TRANSCRIPTS = "data/audio/librispeech/test-clean-transcripts"

# LibriSpeech dev-clean (main dataset)
LIBRISPEECH_ROOT = "data/audio/librispeech/dev-clean"
LIBRISPEECH_DATASET = "dev-clean"

# Metadata CSV (if used)
DATASET_CSV = "data/dataset/librispeech_dev_clean_metadata.csv"

# Sample audio for test_stt.py
SAMPLE_AUDIO = "data/audio/sample_audio"

# Ground truth output folder
GROUND_TRUTH_OUTPUT = "src/evaluation/ground_truth"

# Transcript output folder
TRANSCRIPT_ROOT = "src/evaluation/transcripts"

# -----------------------------
# BASELINE / IMPROVED OUTPUT PATHS
# -----------------------------

TINY_BASELINE_DIR = f"{TRANSCRIPT_ROOT}/tiny_baseline"
TINY_IMPROVED_DIR = f"{TRANSCRIPT_ROOT}/tiny_improved"

SMALL_BASELINE_DIR = f"{TRANSCRIPT_ROOT}/small_baseline"
SMALL_IMPROVED_DIR = f"{TRANSCRIPT_ROOT}/small_improved"
