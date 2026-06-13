# Streamlit dashboard for STT demo and evaluation

import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(ROOT)

import streamlit as st
import pandas as pd
import mimetypes

from src.stt.faster_whisper_stt import FasterWhisperSTT
from src.stt.config import (
    GROUND_TRUTH_OUTPUT,
    SAMPLE_AUDIO,
)
from src.evaluation.wer_utils import compute_wer
from src.evaluation.cer_utils import compute_cer


st.set_page_config(page_title="STT Evaluation Dashboard", layout="wide")
st.title("Speech-to-Text Evaluation Dashboard")

st.markdown(
    """
This dashboard includes:
- A demo STT interface
- Per-model evaluation results
- Baseline vs improved decoding comparisons
- Tiny vs small model comparisons

All evaluations use the first 50 utterances from LibriSpeech dev-clean.
Latency is measured on CPU; GPU hardware would significantly reduce latency.
"""
)

TABS = st.tabs(
    [
        "STT Demo",
        "Evaluation Results",
        "Model Comparison",
        "Baseline vs Improved",
        "Overall Summary"
    ]
)


@st.cache_resource
def load_stt_model(model_key: str, improved: bool = True):
    model_map = {
        "tiny": "tiny",
        "small": "small",
    }
    try:
        return FasterWhisperSTT(model_size=model_map[model_key], improved=improved)
    except Exception:
        return None


def load_csv(model: str, variant: str) -> pd.DataFrame | None:
    csv_path = f"data/evaluation_results/{model}_{variant}_results.csv"
    if not os.path.exists(csv_path):
        return None
    return pd.read_csv(csv_path)


def list_sample_audio() -> list[str]:
    if not os.path.exists(SAMPLE_AUDIO):
        return []
    return [f for f in os.listdir(SAMPLE_AUDIO) if f.lower().endswith((".flac", ".wav", ".mp3"))]


def get_mime_type(path_or_name: str) -> str:
    mime, _ = mimetypes.guess_type(path_or_name)
    return mime or "audio/flac"


# TAB 1 — STT DEMO
with TABS[0]:
    st.header("STT Demo")

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Audio source")
        source = st.radio("Choose source", ["Sample audio", "Upload file"], horizontal=True)

        audio_path = None
        audio_bytes = None
        audio_name = None

        if source == "Sample audio":
            samples = list_sample_audio()
            if not samples:
                st.warning(f"No sample audio found in {SAMPLE_AUDIO}")
            else:
                sample_choice = st.selectbox("Select sample file", samples)
                audio_path = os.path.join(SAMPLE_AUDIO, sample_choice)
                audio_name = sample_choice
                with open(audio_path, "rb") as f:
                    audio_bytes = f.read()
        else:
            uploaded = st.file_uploader("Upload audio file", type=["flac", "wav", "mp3"])
            if uploaded is not None:
                audio_bytes = uploaded.read()
                audio_name = uploaded.name
                temp_dir = "data/tmp"
                os.makedirs(temp_dir, exist_ok=True)
                audio_path = os.path.join(temp_dir, uploaded.name)
                with open(audio_path, "wb") as f:
                    f.write(audio_bytes)

        if audio_bytes is not None:
            st.write(f"File: {audio_name}")
            st.audio(audio_bytes, format=get_mime_type(audio_name))

    with col_right:
        st.subheader("Transcription")

        model_choice = st.selectbox("Model", ["tiny", "small"], key="demo_model")
        improved_flag = st.checkbox("Use improved decoding", value=True)

        st.markdown(
            """
Improved decoding uses beam search, best-of sampling, temperature fallback, and reduced conditioning on previous text.
These changes help larger models more than tiny models.
"""
        )

        if audio_path and st.button("Run transcription"):
            stt = load_stt_model(model_choice, improved=improved_flag)
            if stt is None:
                st.error("Model failed to load. The model may still be downloading or is unavailable in this environment.")
                st.stop()
            result = stt.transcribe(audio_path)
            hyp = result["text"]

            st.markdown("**Transcription output**")
            st.write(hyp)

            if source == "Sample audio":
                base_txt = os.path.splitext(audio_name)[0] + ".txt"
                ref_path = os.path.join(GROUND_TRUTH_OUTPUT, "sample_audio", base_txt)
                if os.path.exists(ref_path):
                    with open(ref_path, "r", encoding="utf-8") as f:
                        ref = f.read().strip()

                    st.markdown("**Reference text**")
                    st.write(ref)

                    wer = compute_wer(ref, hyp)
                    cer = compute_cer(ref, hyp)

                    c1, c2 = st.columns(2)
                    c1.metric("WER", f"{wer:.3f}")
                    c2.metric("CER", f"{cer:.3f}")
                else:
                    st.info("No reference text found for this sample.")


# TAB 2 — EVALUATION RESULTS
with TABS[1]:
    st.header("Evaluation Results")

    model_choice = st.selectbox("Model", ["tiny", "small"], key="eval_model")
    variant_choice = st.selectbox("Variant", ["baseline", "improved"], key="eval_variant")

    df = load_csv(model_choice, variant_choice)

    if df is None:
        st.warning(f"No results found for {model_choice}_{variant_choice}. Run evaluation first.")
    else:
        st.subheader("Summary statistics")
        st.write(df.describe())

        c1, c2, c3 = st.columns(3)
        c1.metric("Average WER", f"{df['wer'].mean():.3f}")
        c2.metric("Average CER", f"{df['cer'].mean():.3f}")
        c3.metric("Average latency", f"{df['latency'].mean():.2f}s")

        st.markdown(
            """
Results are based on the first 50 utterances from LibriSpeech dev-clean.
Full-dataset evaluation would give more stable metrics but takes longer on CPU.
"""
        )

        with st.expander("Distributions", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                st.write("WER distribution")
                st.bar_chart(df["wer"], height=200)
            with col2:
                st.write("CER distribution")
                st.bar_chart(df["cer"], height=200)

            st.write("Latency distribution")
            st.bar_chart(df["latency"], height=200)

        st.markdown("---")

        st.subheader("Worst 10 samples")
        worst = df.sort_values("wer", ascending=False).head(10)
        st.dataframe(worst[["utt", "wer", "cer", "latency"]])

        st.markdown("---")

        st.subheader("Detailed sample view")
        utt = st.selectbox("Choose utterance", df["utt"].tolist(), key="eval_utt")
        row = df[df["utt"] == utt].iloc[0]

        colL, colR = st.columns(2)
        with colL:
            st.write("Reference")
            st.info(row["ref"])
        with colR:
            st.write("Hypothesis")
            st.success(row["hyp"])

        st.markdown(
            f"WER: `{row['wer']:.3f}`   CER: `{row['cer']:.3f}`   Latency: `{row['latency']:.2f}s`"
        )


# TAB 3 — MODEL COMPARISON
with TABS[2]:
    st.header("Model Comparison")

    mode = st.selectbox(
        "Comparison type",
        ["Same model (baseline vs improved)", "Cross model (tiny vs small)"],
        key="compare_mode",
    )

    if mode == "Same model (baseline vs improved)":
        model_choice = st.selectbox("Model", ["tiny", "small"], key="same_model")

        base_df = load_csv(model_choice, "baseline")
        imp_df = load_csv(model_choice, "improved")

        if base_df is None or imp_df is None:
            st.warning("Missing baseline or improved results.")
        else:
            st.subheader(f"{model_choice}: baseline vs improved")

            base_wer = base_df["wer"].mean()
            imp_wer = imp_df["wer"].mean()
            base_cer = base_df["cer"].mean()
            imp_cer = imp_df["cer"].mean()
            base_lat = base_df["latency"].mean()
            imp_lat = imp_df["latency"].mean()

            wer_delta = base_wer - imp_wer
            cer_delta = base_cer - imp_cer
            lat_delta = base_lat - imp_lat

            c1, c2, c3 = st.columns(3)
            c1.metric("WER (improved)", f"{imp_wer:.3f}", f"{wer_delta:.3f}")
            c2.metric("CER (improved)", f"{imp_cer:.3f}", f"{cer_delta:.3f}")
            c3.metric("Latency (improved)", f"{imp_lat:.2f}s", f"{lat_delta:.2f}s")

            st.markdown(
                """
Tiny models often show limited or negative gains from improved decoding.
Small models show small but consistent improvements.
Latency increases because improved decoding uses beam search and best-of sampling.
"""
            )

            max_len = min(len(base_df), len(imp_df))
            chart_df = pd.DataFrame(
                {
                    "baseline WER": base_df["wer"].iloc[:max_len].reset_index(drop=True),
                    "improved WER": imp_df["wer"].iloc[:max_len].reset_index(drop=True),
                }
            )
            st.line_chart(chart_df, height=250)

    else:
        variant = st.selectbox("Variant", ["baseline", "improved"], key="cross_variant")

        tiny_df = load_csv("tiny", variant)
        small_df = load_csv("small", variant)

        if tiny_df is None or small_df is None:
            st.warning("Missing tiny or small results.")
        else:
            st.subheader(f"Tiny vs Small ({variant})")

            tiny_wer = tiny_df["wer"].mean()
            small_wer = small_df["wer"].mean()
            tiny_cer = tiny_df["cer"].mean()
            small_cer = small_df["cer"].mean()
            tiny_lat = tiny_df["latency"].mean()
            small_lat = small_df["latency"].mean()

            wer_gap = tiny_wer - small_wer
            cer_gap = tiny_cer - small_cer
            lat_gap = tiny_lat - small_lat

            c1, c2, c3 = st.columns(3)
            c1.metric("WER gap (tiny - small)", f"{wer_gap:.3f}")
            c2.metric("CER gap (tiny - small)", f"{cer_gap:.3f}")
            c3.metric("Latency gap (tiny - small)", f"{lat_gap:.2f}s")

            st.markdown(
                """
Tiny is faster but less accurate.
Small is slower on CPU but significantly more accurate.
On GPU, latency differences shrink while accuracy differences remain.
"""
            )

            max_len = min(len(tiny_df), len(small_df))
            chart_df = pd.DataFrame(
                {
                    "tiny WER": tiny_df["wer"].iloc[:max_len].reset_index(drop=True),
                    "small WER": small_df["wer"].iloc[:max_len].reset_index(drop=True),
                }
            )
            st.line_chart(chart_df, height=250)


# TAB 4 — BASELINE VS IMPROVED (DETAILED)
with TABS[3]:
    st.header("Baseline vs Improved (detailed)")

    model_choice = st.selectbox("Model", ["tiny", "small"], key="compare_model")

    base_df = load_csv(model_choice, "baseline")
    imp_df = load_csv(model_choice, "improved")

    if base_df is None or imp_df is None:
        st.warning(f"Both baseline and improved results are required for {model_choice}.")
    else:
        base_wer = base_df["wer"].mean()
        imp_wer = imp_df["wer"].mean()
        base_cer = base_df["cer"].mean()
        imp_cer = imp_df["cer"].mean()
        base_lat = base_df["latency"].mean()
        imp_lat = imp_df["latency"].mean()

        wer_delta = base_wer - imp_wer
        cer_delta = base_cer - imp_cer
        lat_delta = base_lat - imp_lat

        c1, c2, c3 = st.columns(3)

        c1.metric("WER (improved)", f"{imp_wer:.3f}", f"{wer_delta:.3f}")
        c2.metric("CER (improved)", f"{imp_cer:.3f}", f"{cer_delta:.3f}")
        c3.metric("Latency (improved)", f"{imp_lat:.2f}s", f"{lat_delta:.2f}s")

        st.markdown(
            """
Tiny models may show negative or minimal gains from improved decoding.
Small models show small but consistent improvements.
Latency increases due to more complex search.
"""
        )

        st.markdown("---")

        st.subheader("WER comparison over utterances")
        max_len = min(len(base_df), len(imp_df))
        chart_df = pd.DataFrame(
            {
                "baseline WER": base_df["wer"].iloc[:max_len].reset_index(drop=True),
                "improved WER": imp_df["wer"].iloc[:max_len].reset_index(drop=True),
            }
        )
        st.line_chart(chart_df, height=250)

        st.markdown("---")

        st.subheader("Transcript comparison")

        utts = sorted(set(base_df["utt"]).intersection(set(imp_df["utt"])))
        if not utts:
            st.info("No overlapping utterances between baseline and improved.")
        else:
            selected = st.selectbox("Choose utterance", utts, key="utt_compare")

            base_row = base_df[base_df["utt"] == selected].iloc[0]
            imp_row = imp_df[imp_df["utt"] == selected].iloc[0]

            colA, colB = st.columns(2)
            with colA:
                st.write("Baseline output")
                st.write(base_row["hyp"])
            with colB:
                st.write("Improved output")
                st.write(imp_row["hyp"])

            st.subheader("Ground truth")
            st.write(base_row["ref"])

# TAB 5 — OVERALL SUMMARY

with TABS[4]:
    st.header("Overall Summary")
    
    models = [
        ("tiny", "baseline"),
        ("tiny", "improved"),
        ("small", "baseline"),
        ("small", "improved"),
    ]

    summary_rows = []

    for model, variant in models:
        df = load_csv(model, variant)
        if df is None:
            summary_rows.append(
                {
                    "Model": f"{model} ({variant})",
                    "WER": None,
                    "CER": None,
                    "Latency": None,
                }
            )
        else:
            summary_rows.append(
                {
                    "Model": f"{model} ({variant})",
                    "WER": round(df["wer"].mean(), 3),
                    "CER": round(df["cer"].mean(), 3),
                    "Latency": f"{df['latency'].mean():.2f}s",
                }
            )

    summary_df = pd.DataFrame(summary_rows)

    st.subheader("Average metrics across all four evaluations")
    st.dataframe(summary_df, use_container_width=True)

    st.markdown(
        """
This table shows the average WER, CER, and latency for all model and decoding combinations.
Tiny models show limited benefit from improved decoding.
Small models show small but consistent improvements.
Latency increases with improved decoding due to beam search and best-of sampling.
"""
    )


# to run the code        
# streamlit run src/streamlit_app/app.py

# kill all python processes to fix streamlit not running
# taskkill /F /IM python.exe
