"""Standalone FinSight confusion matrix viewer; no model loading or training."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

LABELS = ["Tidak dibahas", "Negatif", "Netral", "Positif"]


@st.cache_data(show_spinner=False)
def _read_confusion(path: str, modified_ns: int) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def _read_validation(path: str, modified_ns: int) -> pd.DataFrame:
    return pd.read_csv(path)


def render_confusion_matrix(data_dir: Path, registry: list, split: str, phases: list) -> None:
    """Render confusion matrices for selected model and existing performance filters."""
    st.divider()
    st.subheader("Confusion matrix")
    st.caption("Distribusi label aktual dan prediksi pada test set gold; setiap matriks menunjukkan satu aspek.")

    cm_path = Path(data_dir) / "confusion_matrices.csv"
    validation_path = Path(data_dir) / "confusion_validation.csv"
    if not cm_path.is_file():
        st.caption("Data confusion matrix belum tersedia. Tambahkan confusion_matrices.csv ke folder data/.")
        return

    cm = _read_confusion(str(cm_path), cm_path.stat().st_mtime_ns)
    required = {"artifact_id", "phase", "split", "aspect_key", "aspect", "true_class", "predicted_class", "count"}
    if not required.issubset(cm.columns):
        st.error("Kolom confusion_matrices.csv tidak sesuai dengan format evaluasi FinSight.")
        return
    cm = cm[cm["split"].eq(split) & cm["phase"].isin(phases)]
    if cm.empty:
        st.caption("Tidak ada confusion matrix untuk fase dan pengujian yang dipilih.")
        return

    ids = set(cm["artifact_id"].astype(str))
    options = [r for r in registry if str(r.get("artifact_id")) in ids and r.get("phase") in phases]
    if not options:
        st.warning("Artifact ID confusion matrix tidak cocok dengan registry model.")
        return

    c1, c2 = st.columns(2, gap="large")
    with c1:
        selected = st.selectbox(
            "Konfigurasi model — confusion matrix", options,
            format_func=lambda r: f"{r['name']} | {r['phase']} | {r['mode']}",
            key="cm_model",
        )
    subset = cm[cm["artifact_id"].astype(str).eq(str(selected["artifact_id"]))]
    aspect_options = list(dict.fromkeys(zip(subset["aspect_key"], subset["aspect"])))
    with c2:
        aspect = st.selectbox(
            "Aspek — confusion matrix", aspect_options,
            format_func=lambda pair: pair[1], key="cm_aspect",
        )
    chosen = subset[subset["aspect_key"].eq(aspect[0])]
    matrix = np.zeros((4, 4), dtype=np.int64)
    for row in chosen.itertuples(index=False):
        i, j = int(row.true_class), int(row.predicted_class)
        if not (0 <= i < 4 and 0 <= j < 4):
            st.error("Kode kelas di CSV berada di luar rentang 0–3.")
            return
        matrix[i, j] += int(row.count)

    if len(chosen) != 16:
        st.warning("Matriks ini tidak memiliki tepat 16 sel; periksa file evaluasi.")
        return

    if validation_path.is_file():
        validation = _read_validation(str(validation_path), validation_path.stat().st_mtime_ns)
        if {"artifact_id", "split", "match"}.issubset(validation.columns):
            status = validation[
                validation["artifact_id"].astype(str).eq(str(selected["artifact_id"]))
                & validation["split"].eq(split)
            ]
            if len(status) == 1:
                value = status.iloc[0]["match"]
                is_match = value is True or str(value).strip().lower() == "true"
                if not is_match:
                    st.warning(
                        "Validasi F1 pasangan untuk konfigurasi dan split ini berbeda dari manifest export. "
                        "Matriks ditampilkan sebagai hasil inferensi ulang, bukan hasil yang sepenuhnya terverifikasi."
                    )
                else:
                    st.caption("Validasi: F1 pasangan hasil inferensi ulang cocok dengan manifest export.")
            else:
                st.caption("Status validasi untuk konfigurasi ini belum tersedia.")

    total = int(matrix.sum())
    correct = int(np.trace(matrix))
    left, right = st.columns(2)
    with left:
        st.metric("Ulasan dievaluasi", f"{total:,}".replace(",", "."))
    with right:
        st.metric("Akurasi aspek", f"{correct / total:.2%}" if total else "—")

    fig = go.Figure(go.Heatmap(
        z=matrix,
        x=LABELS,
        y=LABELS,
        text=matrix,
        texttemplate="%{text}",
        colorscale=[[0.0, "#F0F0F0"], [0.5, "#A1A1A1"], [1.0, "#505050"]],
        showscale=True,
        colorbar={"title": "Jumlah", "thickness": 12},
        hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Prediksi", yaxis_title="Aktual",
        height=460, margin={"l": 10, "r": 10, "t": 20, "b": 20},
    )
    fig.update_yaxes(autorange="reversed", type="category", showgrid=False)
    fig.update_xaxes(type="category", showgrid=False)
    st.plotly_chart(fig, width="stretch", theme="streamlit", config={"displayModeBar": False})
    st.caption("Diagonal menunjukkan prediksi benar. Kelas 'Tidak dibahas' dapat mendominasi akurasi; lihat juga F1 pasangan di tabel evaluasi.")
