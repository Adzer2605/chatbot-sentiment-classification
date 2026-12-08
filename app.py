"""Streamlit demo for the chatbot review sentiment classifier."""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.preprocessing import clean_text, extract_numeric_features  # noqa: E402

LABELS = ("negatif", "netral", "positif")
MODEL_FILES = {
    "Bi-LSTM (Final)": {
        "family": "Deep Learning",
        "description": (
            "2-layer Bi-LSTM, 1.182.595 parameter. Dilatih maksimal 100 epoch "
            "dengan early stopping; model terbaik menurut Val Macro F1."
        ),
    },
    "Linear SVM (Tuned)": {
        "family": "Baseline",
        "description": "TF-IDF + LinearSVC. Akurasi test tertinggi dan paling ringan.",
    },
    "XGBoost (Tuned)": {
        "family": "Advanced ML",
        "description": "TF-IDF + fitur numerik. Recall kelas netral lebih tinggi dari SVM.",
    },
}

EXAMPLES_PATH = ROOT / "assets" / "example_reviews.json"
RAW_DATA_PATH = ROOT / "data" / "indonesian_ai_chatbots_reviews.csv"

VAL_METRIC_FILES = {
    "Bi-LSTM (Final)": "val_metrics_dl_final.json",
    "Linear SVM (Tuned)": "val_metrics_baseline_tuned.json",
    "XGBoost (Tuned)": "val_metrics_advanced_tuned.json",
}


@st.cache_data
def pick_best_model() -> str:
    best_name = "Bi-LSTM (Final)"
    best_f1 = -1.0
    for name, filename in VAL_METRIC_FILES.items():
        path = ROOT / "models" / filename
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as file:
            value = float(json.load(file).get("val_macro_f1", -1.0))
        if value > best_f1:
            best_name = name
            best_f1 = value
    return best_name


@st.cache_data
def load_metrics() -> dict[str, dict]:
    path = ROOT / "models" / "test_metrics_comparison.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as file:
        rows = json.load(file)
    return {row["model"]: row for row in rows}


@st.cache_data
def load_dl_metrics() -> dict:
    path = ROOT / "models" / "val_metrics_dl_final.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_overfitting_summary() -> list[dict]:
    path = ROOT / "models" / "overfitting_summary.json"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def _is_single_sentence(text: object) -> bool:
    value = str(text).strip()
    if not 30 <= len(value) <= 170:
        return False
    if "\n" in value or "http" in value.lower() or "www." in value.lower():
        return False
    if "\ufffd" in value or len(value.split()) < 4:
        return False
    parts = [part for part in re.split(r"[.!?]+", value) if part.strip()]
    return len(parts) <= 1


@st.cache_data(show_spinner=False)
def load_examples() -> dict[str, list[str]]:
    if RAW_DATA_PATH.exists():
        frame = pd.read_csv(
            RAW_DATA_PATH,
            usecols=["content", "sentiment"],
        ).dropna()
        frame = frame[frame["content"].map(_is_single_sentence)]
        frame = frame.drop_duplicates("content")
        examples = {
            label: frame.loc[frame["sentiment"] == label, "content"].tolist()
            for label in LABELS
        }
        if all(examples.values()):
            return examples

    if EXAMPLES_PATH.exists():
        with open(EXAMPLES_PATH, encoding="utf-8") as file:
            examples = json.load(file)
        return {
            label: [text for text in examples.get(label, []) if _is_single_sentence(text)]
            for label in LABELS
        }

    return {label: [] for label in LABELS}


@st.cache_resource(show_spinner=False)
def load_predictor(model_name: str):
    if model_name == "Bi-LSTM (Final)":
        from src.dl_model import BiLSTMModel

        return BiLSTMModel(
            ROOT / "models" / "dl_bilstm_final.pt",
            ROOT / "models" / "vocab_bilstm.json",
        )

    if model_name == "Linear SVM (Tuned)":
        from src.sentiment_pipeline import SVMModel

        return SVMModel(ROOT / "models" / "baseline_linear_svm_tuned.joblib")

    if model_name == "XGBoost (Tuned)":
        from src.sentiment_pipeline import XGBModel

        return XGBModel(
            ROOT / "models" / "advanced_xgboost_tuned.joblib",
            ROOT / "models" / "tfidf_vectorizer.joblib",
        )

    raise ValueError(f"Model tidak dikenal: {model_name}")


def predict(text: str, model_name: str) -> tuple[str, np.ndarray]:
    predictor = load_predictor(model_name)
    cleaned = clean_text(text)

    if model_name == "XGBoost (Tuned)":
        numeric = [extract_numeric_features(text)]
        probabilities = predictor.predict_proba([cleaned], numeric)[0]
    else:
        probabilities = predictor.predict_proba([cleaned])[0]

    return cleaned, probabilities


def set_random_example(label: str) -> None:
    examples = load_examples().get(label, [])
    if not examples:
        return

    state_key = f"_last_example_{label}"
    previous = st.session_state.get(state_key)
    candidates = [text for text in examples if text != previous]
    choice = random.choice(candidates or examples)
    st.session_state[state_key] = choice
    st.session_state.review_text = choice


def render_probabilities(probabilities: np.ndarray) -> None:
    frame = pd.DataFrame(
        {
            "Sentimen": [label.title() for label in LABELS],
            "Probabilitas": probabilities,
        }
    )
    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=3, height=34)
        .encode(
            x=alt.X(
                "Probabilitas:Q",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", title=None, grid=True),
            ),
            y=alt.Y("Sentimen:N", sort=None, title=None),
            color=alt.Color(
                "Sentimen:N",
                scale=alt.Scale(
                    domain=["Negatif", "Netral", "Positif"],
                    range=["#DC2626", "#D97706", "#16A34A"],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Sentimen:N", title="Sentimen"),
                alt.Tooltip("Probabilitas:Q", format=".1%", title="Probabilitas"),
            ],
        )
        .properties(height=190)
    )
    st.altair_chart(chart, width="stretch")


def render_model_comparison(metrics: dict[str, dict]) -> None:
    rows = list(metrics.values())
    frame = pd.DataFrame(
        [
            {
                "Model": row["model"],
                "Accuracy": row["accuracy"],
                "Macro Precision": row["macro_precision"],
                "Macro Recall": row["macro_recall"],
                "Macro F1": row["macro_f1"],
                "Weighted F1": row["weighted_f1"],
                "Inferensi (s)": row["inference_time_sec"],
            }
            for row in rows
        ]
    )

    st.subheader("Perbandingan model pada test set")
    st.caption(
        "Dievaluasi sekali pada 3.399 ulasan test yang tidak dipakai untuk "
        "training maupun tuning. Tabel ini hanya untuk evaluasi; prediksi di atas "
        "memakai model terbaik yang dipilih dari Val Macro F1."
    )
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_config={
            "Accuracy": st.column_config.NumberColumn(format="%.4f"),
            "Macro Precision": st.column_config.NumberColumn(format="%.4f"),
            "Macro Recall": st.column_config.NumberColumn(format="%.4f"),
            "Macro F1": st.column_config.NumberColumn(format="%.4f"),
            "Weighted F1": st.column_config.NumberColumn(format="%.4f"),
            "Inferensi (s)": st.column_config.NumberColumn(format="%.3f"),
        },
    )

    best = max(rows, key=lambda row: row["macro_f1"])
    st.markdown(
        f"**Model dengan Macro F1 test tertinggi:** {best['model']} "
        f"({best['macro_f1']:.4f}). Linear SVM unggul pada accuracy, tetapi Macro F1 "
        "dipakai sebagai metrik utama karena kelas netral hanya 16,33% dari test set."
    )

    long_frame = frame.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Macro F1", "Weighted F1"],
        var_name="Metrik",
        value_name="Skor",
    )
    chart = (
        alt.Chart(long_frame)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X(
                "Model:N",
                sort=None,
                title=None,
                axis=alt.Axis(labelAngle=0),
            ),
            xOffset=alt.XOffset(
                "Metrik:N",
                sort=["Accuracy", "Macro F1", "Weighted F1"],
                title=None,
            ),
            y=alt.Y(
                "Skor:Q",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", title="Skor"),
            ),
            color=alt.Color(
                "Metrik:N",
                scale=alt.Scale(
                    domain=["Accuracy", "Macro F1", "Weighted F1"],
                    range=["#2563EB", "#F59E0B", "#16A34A"],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Model:N", title="Model"),
                alt.Tooltip("Metrik:N", title="Metrik"),
                alt.Tooltip("Skor:Q", format=".4f", title="Skor"),
            ],
        )
        .properties(height=330)
    )
    st.altair_chart(chart, width="stretch")


def render_overfitting_check() -> None:
    dl_metrics = load_dl_metrics()
    history = dl_metrics.get("history", {})
    best_checkpoint = dl_metrics.get("best_epoch")
    summary = load_overfitting_summary()
    if not history and not summary:
        return

    st.subheader("Cek overfitting")
    st.caption(
        "Model yang baik akurat pada data latih sekaligus data yang belum pernah "
        "dilihat. Jika skor train jauh lebih tinggi dari validation dan test, model "
        "cenderung menghafal data latih (overfitting)."
    )

    if history:
        epochs = history.get("epoch", [])
        val_loss = history.get("val_loss", [])
        if epochs and val_loss:
            loss_min_epoch = int(epochs[int(np.argmin(val_loss))])
            best_loss = float(np.min(val_loss))

            loss_frame = pd.DataFrame(
                {
                    "Epoch": epochs,
                    "Train": history["train_loss"],
                    "Validation": val_loss,
                }
            ).melt(id_vars="Epoch", var_name="Split", value_name="Loss")

            loss_chart = (
                alt.Chart(loss_frame)
                .mark_line(point=True, strokeWidth=2)
                .encode(
                    x=alt.X(
                        "Epoch:Q",
                        axis=alt.Axis(format="d", tickMinStep=1, title="Epoch"),
                    ),
                    y=alt.Y("Loss:Q", scale=alt.Scale(zero=False), title="Loss"),
                    color=alt.Color(
                        "Split:N",
                        scale=alt.Scale(
                            domain=["Train", "Validation"],
                            range=["#94A3B8", "#F59E0B"],
                        ),
                        legend=alt.Legend(orient="top", title=None),
                    ),
                    tooltip=[
                        alt.Tooltip("Epoch:Q", title="Epoch"),
                        alt.Tooltip("Split:N", title="Data"),
                        alt.Tooltip("Loss:Q", format=".4f", title="Loss"),
                    ],
                )
            )
            best_rule = (
                alt.Chart(pd.DataFrame({"Epoch": [loss_min_epoch]}))
                .mark_rule(color="#DC2626", strokeDash=[5, 4])
                .encode(x="Epoch:Q")
            )
            checkpoint_rule = None
            if best_checkpoint:
                checkpoint_rule = (
                    alt.Chart(pd.DataFrame({"Epoch": [int(best_checkpoint)]}))
                    .mark_rule(color="#16A34A", strokeDash=[5, 4])
                    .encode(x="Epoch:Q")
                )

            acc_frame = pd.DataFrame(
                {
                    "Epoch": epochs,
                    "Train": history["train_acc"],
                    "Validation": history["val_acc"],
                }
            ).melt(id_vars="Epoch", var_name="Split", value_name="Akurasi")

            acc_chart = (
                alt.Chart(acc_frame)
                .mark_line(point=True, strokeWidth=2)
                .encode(
                    x=alt.X(
                        "Epoch:Q",
                        axis=alt.Axis(format="d", tickMinStep=1, title="Epoch"),
                    ),
                    y=alt.Y(
                        "Akurasi:Q",
                        scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%", title="Akurasi"),
                    ),
                    color=alt.Color(
                        "Split:N",
                        scale=alt.Scale(
                            domain=["Train", "Validation"],
                            range=["#94A3B8", "#F59E0B"],
                        ),
                        legend=alt.Legend(orient="top", title=None),
                    ),
                    tooltip=[
                        alt.Tooltip("Epoch:Q", title="Epoch"),
                        alt.Tooltip("Split:N", title="Data"),
                        alt.Tooltip("Akurasi:Q", format=".4f", title="Akurasi"),
                    ],
                )
            )

            loss_col, acc_col = st.columns(2)
            with loss_col:
                st.markdown("**Bi-LSTM — loss per epoch**")
                loss_layers = loss_chart + best_rule
                if checkpoint_rule is not None:
                    loss_layers = loss_layers + checkpoint_rule
                st.altair_chart(
                    loss_layers.properties(height=300),
                    width="stretch",
                )
            with acc_col:
                st.markdown("**Bi-LSTM — akurasi per epoch**")
                acc_layers = acc_chart
                if checkpoint_rule is not None:
                    acc_layers = acc_layers + checkpoint_rule
                st.altair_chart(acc_layers.properties(height=300), width="stretch")

            st.caption(
                f"Garis merah = val loss minimum pada epoch {loss_min_epoch} "
                f"({best_loss:.4f}). Garis hijau = checkpoint terbaik epoch "
                f"{best_checkpoint} (Val Macro F1 "
                f"{dl_metrics.get('val_macro_f1', float('nan')):.4f}). Training "
                f"berhenti di epoch {epochs[-1]} dari batas maksimal "
                f"{dl_metrics.get('max_epochs', '—')} epoch. Setelah epoch "
                f"{loss_min_epoch}, val loss naik ke {val_loss[-1]:.4f} sementara "
                f"train loss turun ke {history['train_loss'][-1]:.4f}. Jarak "
                f"train–validation yang melebar adalah bukti overfitting."
            )

    if summary:
        metric = st.radio(
            "Metrik diagram gap",
            options=("Accuracy", "Macro F1"),
            horizontal=True,
            label_visibility="collapsed",
        )
        if metric == "Accuracy":
            split_keys = {
                "Train": "train_accuracy",
                "Validation": "validation_accuracy",
                "Test": "test_accuracy",
            }
            gap_key = "gap_accuracy"
        else:
            split_keys = {
                "Train": "train_macro_f1",
                "Validation": "validation_macro_f1",
                "Test": "test_macro_f1",
            }
            gap_key = "gap_macro_f1"

        gap_frame = pd.DataFrame(
            [
                {"Model": row["model"], "Split": split, "Skor": row[key]}
                for row in summary
                for split, key in split_keys.items()
            ]
        )
        gap_chart = (
            alt.Chart(gap_frame)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X(
                    "Model:N",
                    sort=None,
                    title=None,
                    axis=alt.Axis(labelAngle=0),
                ),
                xOffset=alt.XOffset(
                    "Split:N",
                    sort=["Train", "Validation", "Test"],
                    title=None,
                ),
                y=alt.Y(
                    "Skor:Q",
                    scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format="%", title=metric),
                ),
                color=alt.Color(
                    "Split:N",
                    scale=alt.Scale(
                        domain=["Train", "Validation", "Test"],
                        range=["#94A3B8", "#F59E0B", "#16A34A"],
                    ),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=[
                    alt.Tooltip("Model:N", title="Model"),
                    alt.Tooltip("Split:N", title="Data"),
                    alt.Tooltip("Skor:Q", format=".4f", title=metric),
                ],
            )
            .properties(height=330)
        )
        st.markdown(f"**Gap train–validation–test — {metric}**")
        st.altair_chart(gap_chart, width="stretch")

        gap_table = pd.DataFrame(
            [
                {
                    "Model": row["model"],
                    "Train": row[split_keys["Train"]],
                    "Validation": row[split_keys["Validation"]],
                    "Test": row[split_keys["Test"]],
                    "Gap Train–Test (pp)": row[gap_key] * 100,
                }
                for row in summary
            ]
        )
        st.dataframe(
            gap_table,
            hide_index=True,
            width="stretch",
            column_config={
                "Train": st.column_config.NumberColumn(format="%.4f"),
                "Validation": st.column_config.NumberColumn(format="%.4f"),
                "Test": st.column_config.NumberColumn(format="%.4f"),
                "Gap Train–Test (pp)": st.column_config.NumberColumn(format="%.2f"),
            },
        )
        st.caption(
            "Gap = skor train − skor test. XGBoost punya gap terkecil, tetapi skor "
            "absolutnya juga paling rendah. SVM dan Bi-LSTM lebih akurat di train, "
            "namun jarak ke test lebih lebar. Bi-LSTM tetap dipilih karena Macro F1 "
            "test tertinggi."
        )


def main() -> None:
    st.set_page_config(
        page_title="Sentimen Ulasan AI Chatbot",
        page_icon="💬",
        layout="centered",
    )
    st.markdown(
        """
        <style>
        .block-container { padding-top: 2.4rem; padding-bottom: 2rem; max-width: 1000px; }
        .stButton > button { border-radius: 0.55rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    metrics = load_metrics()
    best_model_name = pick_best_model()

    with st.sidebar:
        st.header("Model terbaik")
        st.markdown(f"**{best_model_name}**")
        st.caption(MODEL_FILES[best_model_name]["description"])

        model_metrics = metrics.get(best_model_name)
        if model_metrics:
            st.metric("Macro F1 (test)", f"{model_metrics['macro_f1']:.4f}")
            st.metric("Accuracy (test)", f"{model_metrics['accuracy']:.4f}")
            st.caption(
                f"Weighted F1 {model_metrics['weighted_f1']:.4f} · "
                f"Inferensi {model_metrics['inference_time_sec']:.2f} s / 3.399 ulasan"
            )

        st.caption(
            "Model dipilih dari Val Macro F1 tertinggi. Prediksi memakai model ini "
            "saja, tanpa pemilihan model manual."
        )

        st.divider()
        st.subheader("Dataset")
        st.write(
            "22.656 ulasan Google Play Store berbahasa Indonesia untuk 8 aplikasi "
            "AI chatbot. Label: negatif, netral, positif."
        )

    st.title("Klasifikasi Sentimen Ulasan AI Chatbot")
    st.write(
        "Masukkan ulasan aplikasi AI chatbot berbahasa Indonesia. Model akan "
        "memprediksi sentimen **negatif**, **netral**, atau **positif**."
    )
    st.caption(f"Prediksi memakai model terbaik: **{best_model_name}**.")

    st.text_area(
        "Ulasan",
        key="review_text",
        height=150,
        max_chars=500,
        placeholder="Contoh: Aplikasinya bagus, tapi akhir-akhir ini sering error...",
    )

    columns = st.columns(3)
    for column, label in zip(columns, ("positif", "negatif", "netral")):
        column.button(
            f"Contoh {label}",
            width="stretch",
            on_click=set_random_example,
            args=(label,),
        )

    submitted = st.button("Analisis sentimen", type="primary", width="stretch")

    if submitted:
        text = st.session_state.get("review_text", "").strip()
        if not text:
            st.warning("Tulis ulasan terlebih dahulu.")
        else:
            try:
                with st.spinner("Menjalankan model..."):
                    cleaned, probabilities = predict(text, best_model_name)
            except Exception as exc:
                st.error(f"Model gagal dimuat atau dijalankan: {exc}")
            else:
                if not cleaned:
                    st.warning(
                        "Teks tidak mengandung kata yang dapat dianalisis setelah "
                        "pembersihan."
                    )
                else:
                    label = LABELS[int(np.argmax(probabilities))]
                    confidence = float(np.max(probabilities))

                    if label == "positif":
                        st.success(
                            f"Sentimen: **POSITIF** · keyakinan {confidence:.1%}"
                        )
                    elif label == "negatif":
                        st.error(
                            f"Sentimen: **NEGATIF** · keyakinan {confidence:.1%}"
                        )
                    else:
                        st.info(
                            f"Sentimen: **NETRAL** · keyakinan {confidence:.1%}"
                        )

                    render_probabilities(probabilities)

                    if best_model_name == "Linear SVM (Tuned)":
                        st.caption(
                            "Linear SVM tidak menghasilkan probabilitas terkalibrasi. "
                            "Nilai di atas adalah softmax dari decision score, jadi "
                            "gunakan sebagai indikasi relatif."
                        )

                    with st.expander("Lihat teks setelah preprocessing"):
                        st.code(cleaned or "(kosong)", language=None)

    st.divider()
    if metrics:
        render_model_comparison(metrics)

    st.divider()
    render_overfitting_check()

    st.divider()
    st.caption(
        "Label dilatih dari rating bintang Google Play Store, bukan anotasi manual, "
        "sehingga prediksi dapat keliru pada sarkasme, negasi, atau ulasan campuran. "
        "Demo ini bukan alat pengambilan keputusan kritis."
    )


if __name__ == "__main__":
    main()
