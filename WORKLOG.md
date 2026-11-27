# Worklog

Branch cloud/stt-20261127, 27 Nov 2026.

1. Cloned repo, read README and all evaluation code.
2. Reloaded the four result CSVs: mean WER, CER and latency match the README. Recomputed WER from ref and hyp matches stored WER.
3. Added src/evaluation/bootstrap.py (percentile, ratio and paired bootstrap) and src/evaluation/report_ci.py. Ran it, wrote docs/BOOTSTRAP_CI.md.
4. Added tests/test_metrics.py. First run failed on a trailing-space quirk in normalize(); recorded it as a finding and tested the current behaviour. 24 tests pass.
5. Wrote docs/METHOD_REVIEW.md and docs/REPRODUCIBILITY.md, linked from README.
6. Wrote CLOUD-REPORT-stt.md.

Not run: transcription (no audio or model weights), notebooks, Streamlit apps.
Failed: nothing outstanding. No existing code or result file was modified.

7. Per Karan's instruction, fixed normalize() trailing-space bug (separate commit), added rescore_cer.py, wrote rescored CER side by side to data/evaluation_results_rescored/. Reported CSVs and README unchanged. 24 tests pass. Headline WER left unchanged, listed as open.
