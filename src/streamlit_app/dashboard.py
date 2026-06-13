# Streamlit dashboard — evaluation results only (no model loading)
# Deploy this file to Streamlit Cloud.
# For the live transcription demo, run app.py locally.

import os
import pandas as pd
import streamlit as st

st.set_page_config(page_title="STT Evaluation Dashboard", layout="wide")
st.title("Speech-to-Text Evaluation Dashboard")

st.markdown(
    """
Evaluation results for Faster Whisper (tiny and small) on 50 utterances from LibriSpeech dev-clean.
Metrics: WER, CER, and latency. All runs on CPU.

For the live transcription demo, clone the repo and run `app.py` locally.
"""
)

TABS = st.tabs(
    [
        "Evaluation Results",
        "Model Comparison",
        "Baseline vs Improved",
        "Overall Summary",
    ]
)


def load_csv(model: str, variant: str) -> pd.DataFrame | None:
    csv_path = f"data/evaluation_results/{model}_{variant}_results.csv"
    if not os.path.exists(csv_path):
        return None
    return pd.read_csv(csv_path)


# TAB 1 — EVALUATION RESULTS
with TABS[0]:
    st.header("Evaluation Results")

    col1, col2 = st.columns(2)
    model_choice = col1.selectbox("Model", ["tiny", "small"], key="eval_model")
    variant_choice = col2.selectbox("Variant", ["baseline", "improved"], key="eval_variant")

    df = load_csv(model_choice, variant_choice)

    if df is None:
        st.warning(f"No results found for {model_choice} {variant_choice}.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Avg WER", f"{df['wer'].mean():.3f}")
        c2.metric("Avg CER", f"{df['cer'].mean():.3f}")
        c3.metric("Avg Latency", f"{df['latency'].mean():.2f}s")

        st.markdown("---")

        with st.expander("Distributions", expanded=True):
            col_a, col_b = st.columns(2)
            with col_a:
                st.caption("WER distribution")
                st.bar_chart(df["wer"], height=200)
            with col_b:
                st.caption("CER distribution")
                st.bar_chart(df["cer"], height=200)
            st.caption("Latency distribution")
            st.bar_chart(df["latency"], height=200)

        st.markdown("---")

        st.subheader("Worst 10 by WER")
        worst = df.sort_values("wer", ascending=False).head(10)
        st.dataframe(worst[["utt", "wer", "cer", "latency"]], use_container_width=True)

        st.markdown("---")

        st.subheader("Sample view")
        utt = st.selectbox("Utterance", df["utt"].tolist(), key="eval_utt")
        row = df[df["utt"] == utt].iloc[0]

        col_l, col_r = st.columns(2)
        col_l.write("Reference")
        col_l.info(row["ref"])
        col_r.write("Hypothesis")
        col_r.success(row["hyp"])
        st.caption(f"WER: `{row['wer']:.3f}`  CER: `{row['cer']:.3f}`  Latency: `{row['latency']:.2f}s`")


# TAB 2 — MODEL COMPARISON
with TABS[1]:
    st.header("Model Comparison")

    mode = st.selectbox(
        "Comparison type",
        ["Cross model (tiny vs small)", "Same model (baseline vs improved)"],
        key="compare_mode",
    )

    if mode == "Same model (baseline vs improved)":
        model_choice = st.selectbox("Model", ["tiny", "small"], key="same_model")
        base_df = load_csv(model_choice, "baseline")
        imp_df = load_csv(model_choice, "improved")

        if base_df is None or imp_df is None:
            st.warning("Missing results.")
        else:
            c1, c2, c3 = st.columns(3)
            wer_delta = base_df["wer"].mean() - imp_df["wer"].mean()
            cer_delta = base_df["cer"].mean() - imp_df["cer"].mean()
            lat_delta = base_df["latency"].mean() - imp_df["latency"].mean()
            c1.metric("WER (improved)", f"{imp_df['wer'].mean():.3f}", f"{wer_delta:+.3f}")
            c2.metric("CER (improved)", f"{imp_df['cer'].mean():.3f}", f"{cer_delta:+.3f}")
            c3.metric("Latency (improved)", f"{imp_df['latency'].mean():.2f}s", f"{lat_delta:+.2f}s")

            n = min(len(base_df), len(imp_df))
            st.line_chart(
                pd.DataFrame({
                    "baseline WER": base_df["wer"].iloc[:n].values,
                    "improved WER": imp_df["wer"].iloc[:n].values,
                }),
                height=250,
            )

    else:
        variant = st.selectbox("Variant", ["baseline", "improved"], key="cross_variant")
        tiny_df = load_csv("tiny", variant)
        small_df = load_csv("small", variant)

        if tiny_df is None or small_df is None:
            st.warning("Missing results.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("WER gap (tiny - small)", f"{tiny_df['wer'].mean() - small_df['wer'].mean():.3f}")
            c2.metric("CER gap (tiny - small)", f"{tiny_df['cer'].mean() - small_df['cer'].mean():.3f}")
            c3.metric("Latency gap (tiny - small)", f"{tiny_df['latency'].mean() - small_df['latency'].mean():.2f}s")

            n = min(len(tiny_df), len(small_df))
            st.line_chart(
                pd.DataFrame({
                    "tiny WER": tiny_df["wer"].iloc[:n].values,
                    "small WER": small_df["wer"].iloc[:n].values,
                }),
                height=250,
            )


# TAB 3 — BASELINE VS IMPROVED
with TABS[2]:
    st.header("Baseline vs Improved")

    model_choice = st.selectbox("Model", ["tiny", "small"], key="bvi_model")
    base_df = load_csv(model_choice, "baseline")
    imp_df = load_csv(model_choice, "improved")

    if base_df is None or imp_df is None:
        st.warning(f"Missing baseline or improved results for {model_choice}.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("WER (improved)", f"{imp_df['wer'].mean():.3f}",
                  f"{base_df['wer'].mean() - imp_df['wer'].mean():+.3f}")
        c2.metric("CER (improved)", f"{imp_df['cer'].mean():.3f}",
                  f"{base_df['cer'].mean() - imp_df['cer'].mean():+.3f}")
        c3.metric("Latency (improved)", f"{imp_df['latency'].mean():.2f}s",
                  f"{base_df['latency'].mean() - imp_df['latency'].mean():+.2f}s")

        st.markdown("---")
        st.subheader("WER per utterance")
        n = min(len(base_df), len(imp_df))
        st.line_chart(
            pd.DataFrame({
                "baseline": base_df["wer"].iloc[:n].values,
                "improved": imp_df["wer"].iloc[:n].values,
            }),
            height=250,
        )

        st.markdown("---")
        st.subheader("Transcript comparison")
        utts = sorted(set(base_df["utt"]) & set(imp_df["utt"]))
        selected = st.selectbox("Utterance", utts, key="bvi_utt")
        base_row = base_df[base_df["utt"] == selected].iloc[0]
        imp_row = imp_df[imp_df["utt"] == selected].iloc[0]

        col_a, col_b = st.columns(2)
        col_a.write("Baseline")
        col_a.write(base_row["hyp"])
        col_b.write("Improved")
        col_b.write(imp_row["hyp"])
        st.write("Reference")
        st.info(base_row["ref"])


# TAB 4 — OVERALL SUMMARY
with TABS[3]:
    st.header("Overall Summary")

    rows = []
    for model in ["tiny", "small"]:
        for variant in ["baseline", "improved"]:
            df = load_csv(model, variant)
            rows.append({
                "Model": model,
                "Variant": variant,
                "Avg WER": round(df["wer"].mean(), 3) if df is not None else None,
                "Avg CER": round(df["cer"].mean(), 3) if df is not None else None,
                "Avg Latency": f"{df['latency'].mean():.2f}s" if df is not None else None,
            })

    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    st.markdown(
        """
- Small model cuts WER roughly in half vs tiny (8.5% vs 17.3%) at the cost of ~9x more latency on CPU
- Improved decoding adds negligible accuracy gains but roughly doubles latency on tiny and adds ~0.7s on small
- Tiny is viable for real-time CPU use; small is better suited to batch or offline work
"""
    )
