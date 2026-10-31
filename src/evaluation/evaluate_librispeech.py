# Main evaluation script — WER, CER, latency, worst samples, summary

import os
import csv
from src.stt.faster_whisper_stt import FasterWhisperSTT
from src.evaluation.wer_utils import compute_wer
from src.evaluation.cer_utils import compute_cer
from src.evaluation.latency_utils import measure_latency
from src.stt.config import (
    TRANSCRIPT_ROOT,
    GROUND_TRUTH_OUTPUT,
    LIBRISPEECH_DATASET,
    LIBRISPEECH_ROOT
)


def collect_files(model_size: str):
    gt_root = os.path.join(GROUND_TRUTH_OUTPUT, LIBRISPEECH_DATASET)
    hyp_root = os.path.join(TRANSCRIPT_ROOT, model_size, LIBRISPEECH_DATASET)

    if not os.path.isdir(gt_root):
        raise FileNotFoundError(
            f"Ground truth folder not found: {gt_root}. "
            "Run src/scripts/extract_ground_truth.py first."
        )

    file_pairs = []

    for speaker in sorted(os.listdir(gt_root)):
        spk_path = os.path.join(gt_root, speaker)
        if not os.path.isdir(spk_path):
            continue

        for chapter in sorted(os.listdir(spk_path)):
            chap_path = os.path.join(spk_path, chapter)
            if not os.path.isdir(chap_path):
                continue

            for fname in sorted(os.listdir(chap_path)):
                if fname.endswith(".txt"):
                    utt_id = fname[: -len(".txt")]
                    ref_path = os.path.join(chap_path, fname)

                    hyp_path = os.path.join(hyp_root, speaker, chapter, fname)
                    audio_path = os.path.join(
                        LIBRISPEECH_ROOT,
                        speaker,
                        chapter,
                        utt_id + ".flac"
                    )


                    if os.path.exists(hyp_path) and os.path.exists(audio_path):
                        file_pairs.append((ref_path, hyp_path, audio_path))

    return file_pairs

def evaluate_model(model_size: str, max_files=None):
    print(f"\n Evaluating model: {model_size}")

    # Always load the real model (tiny or small)
    real_model = "tiny" if "tiny" in model_size else "small"
    # improved decoding = True if folder name contains "improved"
    use_improved = "improved" in model_size

    # Collect files first so a missing dataset fails before the slow model load.
    pairs = collect_files(model_size)

    if max_files is not None:
        pairs = pairs[:max_files]

    if not pairs:
        raise RuntimeError(
            f"No utterances to evaluate for {model_size}. Each needs a ground "
            "truth .txt, a transcript .txt (from batch_transcribe.py) and the "
            "matching .flac under the paths set in src/stt/config.py."
        )

    stt = FasterWhisperSTT(model_size=real_model, improved=use_improved)

    results = []
    total_wer = 0
    total_cer = 0
    total_latency = 0

    for idx, (ref_path, hyp_path, audio_path) in enumerate(pairs, start=1):
        with open(ref_path, "r", encoding="utf-8") as f:
            ref = f.read().strip()

        hyp, latency = measure_latency(stt, audio_path)

        w = compute_wer(ref, hyp)
        c = compute_cer(ref, hyp)

        total_wer += w
        total_cer += c
        total_latency += latency

        results.append({
            "utt": os.path.basename(ref_path),
            "wer": w,
            "cer": c,
            "latency": latency,
            "ref": ref,
            "hyp": hyp
        })

        print(f"[{idx}/{len(pairs)}] WER={w:.3f} CER={c:.3f} LAT={latency:.2f}s")

    avg_wer = total_wer / len(pairs)
    avg_cer = total_cer / len(pairs)
    avg_latency = total_latency / len(pairs)

    print("\n Summary")
    print(f"Avg WER:     {avg_wer:.3f}")
    print(f"Avg CER:     {avg_cer:.3f}")
    print(f"Avg Latency: {avg_latency:.2f}s")

    results.sort(key=lambda x: x["wer"], reverse=True)
    worst = results[:10]

    print("\n Worst 10 Samples (by WER)")
    for item in worst:
        print(f"{item['utt']} | WER={item['wer']:.3f}")

    os.makedirs("data/evaluation_results", exist_ok=True)
    out_csv = f"data/evaluation_results/{model_size}_results.csv"

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved detailed results to {out_csv}")

def evaluate_all():
    models = ["small_improved"]
    # change to model when needed
    # models = ["tiny_baseline", "tiny_improved", "small_baseline", "small_improved"]
    for m in models:
        evaluate_model(m, max_files=50)

if __name__ == "__main__":
    evaluate_all()

# to run this code
# python -m src.evaluation.evaluate_librispeech
