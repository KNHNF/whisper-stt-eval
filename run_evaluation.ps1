# run_evaluation.ps1
# Purpose:
#   Run the STT evaluation pipeline (WER, CER, Latency)
#   Automatically activates venv and runs the module correctly.

Write-Host "=== Activating virtual environment ==="
& "$PSScriptRoot\venv\Scripts\Activate.ps1"

Write-Host "=== Running STT Evaluation (tiny model or small model) ==="
python -m src.evaluation.stt.evaluate_librispeech

Write-Host "`n=== Evaluation Complete ==="
