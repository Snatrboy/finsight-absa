"""FinSight ABSA — Research Analytics Dashboard."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from engine import normalize_model_v2, predict
from confusion_matrix_view import render_confusion_matrix
from batch_confusion_view import validate_gold, render_batch_evaluation
from ui_theme import (
    SENTIMENT_COLORS,
    apply_theme,
    chart_style,
    note,
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

POLARITY = [
    "Tidak dibahas",
    "Negatif",
    "Netral",
    "Positif",
]

st.set_page_config(
    page_title="FinSight | ABSA",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="auto",
)

apply_theme()


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def load_csv(filename: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / filename)


@st.cache_data(show_spinner=False)
def load_json(filename: str):
    path = DATA_DIR / filename
    return json.loads(path.read_text(encoding="utf-8"))


REGISTRY = load_json("registry.json")
CONNECTION = load_json("dashboard_connection.json")
METRICS = load_csv("deployment_metrics.csv")

ASPECTS = REGISTRY[0]["aspects"]
LABELS = REGISTRY[0]["labels"]


# ============================================================
# SHARED UI
# ============================================================

def heading(title: str, description: str):
    st.title(title)
    st.caption(description)
    st.divider()


def section(title: str, description: str = ""):
    st.subheader(title)

    if description:
        st.caption(description)


def show_chart(fig, height=None):
    chart_style(fig)

    if height is not None:
        fig.update_layout(height=height)

    st.plotly_chart(
        fig,
        width="stretch",
        theme="streamlit",
        config={
            "displayModeBar": False,
            "responsive": True,
        },
    )


def show_table(data: pd.DataFrame, height=None):
    options = {"hide_index": True, "width": "stretch"}

    # Streamlit baru menolak height=None, jadi hanya dikirim bila ada.
    if height is not None:
        options["height"] = height

    st.dataframe(data, **options)


def choose_model():
    phase = st.radio(
        "Fase eksperimen",
        ["A", "B"],
        horizontal=True,
        index=1,
    )

    options = [
        model
        for model in REGISTRY
        if model["phase"] == phase
    ]

    default = next(
        (
            index
            for index, model in enumerate(options)
            if model["family"] == "lr"
            and model["mode"] == "tanpa"
        ),
        0,
    )

    return st.selectbox(
        "Konfigurasi model",
        options,
        index=default,
        format_func=lambda model: (
            f"{model['name']} — {model['mode']}"
        ),
    )


def get_hf_token():
    token = os.getenv("HF_TOKEN")

    if token:
        return token

    try:
        return st.secrets.get("HF_TOKEN")
    except Exception:
        return None


def run_prediction(model, texts):
    token = get_hf_token()

    if not token and not os.getenv("FINSIGHT_MODEL_DIR"):
        raise ValueError(
            "Atur HF_TOKEN pada Streamlit Secrets "
            "atau FINSIGHT_MODEL_DIR untuk model lokal."
        )

    return predict(
        model,
        texts,
        CONNECTION,
        token,
    )


def sentiment_distribution():
    data = load_csv("distribusi.csv").copy()

    data["Sentimen"] = data["kelas"].map(
        dict(enumerate(POLARITY))
    )

    data["Aspek"] = (
        data["aspek"]
        .str[2:]
        .map(ASPECTS)
    )

    return data


# ============================================================
# RINGKASAN
# ============================================================

def render_overview():
    heading(
        "Ringkasan penelitian",
        "Analisis sentimen berbasis aspek pada "
        "ulasan aplikasi keuangan.",
    )

    kpis = [
        ("Ulasan mentah", "100.000"),
        ("Ulasan bersih", "68.549"),
        ("Gold label", "1.060"),
        ("Konfigurasi", "36"),
    ]

    with st.container(key="kpis"):
        columns = st.columns(4)

        for column, (label, value) in zip(columns, kpis):
            with column:
                st.metric(label, value)

    st.write("")

    left, right = st.columns(2, gap="large")

    with left:
        section("Ulasan per aplikasi")

        data = load_csv("ulasan_per_aplikasi.csv")

        fig = px.bar(
            data,
            x="ulasan_bersih",
            y="app",
            orientation="h",
            color_discrete_sequence=["#8A8F94"],
        )

        fig.update_layout(
            xaxis_title="Jumlah ulasan",
            yaxis_title=None,
        )

        show_chart(fig, height=360)

    with right:
        section("Distribusi label seluruh data")

        data = (
            sentiment_distribution()
            .groupby("Sentimen", as_index=False)["jumlah"]
            .sum()
        )

        fig = px.pie(
            data,
            names="Sentimen",
            values="jumlah",
            hole=0.65,
            color="Sentimen",
            color_discrete_map=SENTIMENT_COLORS,
        )

        fig.update_traces(
            textposition="outside",
            textinfo="percent",
            marker={"line": {"width": 0}},
        )

        show_chart(fig, height=360)

    note(
        "Distribusi seluruh data mencakup label model, "
        "bukan seluruhnya anotasi manusia."
    )

    section(
        "Performa deployment terbaik",
        "Lima konfigurasi dengan F1 pasangan tertinggi "
        "pada pengujian Out-of-Domain.",
    )

    top_models = (
        METRICS.query("split == 'test_ood'")
        .nlargest(5, "F1_pasangan")
        [
            [
                "model",
                "phase",
                "mode",
                "F1_pasangan",
            ]
        ]
    )

    show_table(top_models)


# ============================================================
# PREDIKSI LANGSUNG
# ============================================================

def render_live_prediction():
    heading(
        "Prediksi langsung",
        "Uji ulasan baru menggunakan model terlatih. "
        "Probabilitas bukan jaminan kebenaran.",
    )

    model = choose_model()

    text = st.text_area(
        "Teks ulasan",
        placeholder=(
            "Contoh: Saldo saya hilang dan transfer gagal."
        ),
        max_chars=5000,
        height=150,
    )

    if st.button(
        "Analisis ulasan",
        type="primary",
        width="stretch",
    ):
        normalized = normalize_model_v2(text)

        if not normalized:
            st.warning("Masukkan ulasan yang valid.")
        else:
            try:
                with st.spinner(
                    "Memuat model dan melakukan inferensi..."
                ):
                    probabilities = run_prediction(
                        model,
                        [text],
                    )[0]

                st.session_state["live_result"] = {
                    "model_id": model["artifact_id"],
                    "text": text,
                    "normalized": normalized,
                    "probabilities": probabilities,
                }

            except Exception as error:
                st.session_state.pop("live_result", None)

                if isinstance(error, ValueError):
                    st.error(str(error))
                else:
                    st.error(
                        "Inferensi gagal: "
                        f"{type(error).__name__}. "
                        "Periksa token, koneksi, "
                        "dependensi, atau RAM."
                    )

    result = st.session_state.get("live_result")

    if not result:
        return

    if (
        result["model_id"] != model["artifact_id"]
        or result["text"] != text
    ):
        note(
            "Input atau model berubah. "
            "Klik Analisis ulasan untuk memperbarui hasil."
        )
        return

    st.divider()
    section("Hasil analisis")

    st.caption(
        "Teks normalisasi: " + result["normalized"]
    )

    probabilities = result["probabilities"]

    rows = []

    for index, aspect in enumerate(ASPECTS.values()):
        prediction = probabilities[index]

        rows.append(
            {
                "Aspek": aspect,
                "Sentimen": POLARITY[
                    int(prediction.argmax())
                ],
                "Probabilitas": float(
                    prediction.max()
                ),
            }
        )

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={
            "Probabilitas": st.column_config.ProgressColumn(
                "Probabilitas",
                format="%.2f",
                min_value=0,
                max_value=1,
            )
        },
    )

    section("Distribusi probabilitas")

    probability_data = pd.DataFrame(
        probabilities,
        index=list(ASPECTS.values()),
        columns=POLARITY,
    )

    probability_data = (
        probability_data
        .reset_index()
        .melt(
            id_vars="index",
            var_name="Sentimen",
            value_name="Probabilitas",
        )
    )

    fig = px.bar(
        probability_data,
        x="Probabilitas",
        y="index",
        color="Sentimen",
        orientation="h",
        color_discrete_map=SENTIMENT_COLORS,
    )

    fig.update_layout(
        xaxis_title="Probabilitas",
        yaxis_title=None,
        barmode="group",
    )

    show_chart(fig, height=420)


# ============================================================
# PREDIKSI BATCH
# ============================================================

def render_batch_prediction():
    heading(
        "Prediksi batch",
        "Analisis hingga 500 ulasan dalam satu proses. "
        "Jika CSV memiliki enam kolom label gold, evaluasi confusion matrix tersedia.",
    )

    model = choose_model()
    uploaded_file = st.file_uploader("Unggah file CSV UTF-8", type=["csv"])

    st.download_button(
        "Unduh contoh CSV",
        data="ulasan\nTransfer gagal\nLogin mudah\n",
        file_name="contoh.csv",
        mime="text/csv",
    )
    with st.expander("Format CSV berlabel untuk evaluasi (opsional)"):
        st.caption(
            "Tambahkan seluruh kolom a_keamanan, a_dana, a_transaksi, "
            "a_blokir, a_akses, a_biaya dengan nilai 0=tidak dibahas, "
            "1=negatif, 2=netral, 3=positif. Tanpa kolom tersebut, "
            "prediksi batch tetap berjalan seperti biasa."
        )
        st.download_button(
            "Unduh contoh CSV berlabel",
            data=("ulasan,a_keamanan,a_dana,a_transaksi,a_blokir,a_akses,a_biaya\n"
                  "Saldo hilang dan transfer gagal,0,1,1,0,0,0\n"
                  "Login mudah dan cepat,0,0,0,0,3,0\n"),
            file_name="contoh_berlabel.csv",
            mime="text/csv",
        )

    if uploaded_file is not None:
        try:
            if uploaded_file.size > 5_000_000:
                raise ValueError("Ukuran file maksimal 5 MB.")
            data = pd.read_csv(uploaded_file)
            if data.empty or len(data.columns) == 0:
                raise ValueError("CSV tidak boleh kosong.")
            # Prevent accidentally selecting one of the ground-truth columns as text.
            candidates = [c for c in data.columns if c not in LABELS]
            text_column = st.selectbox("Pilih kolom ulasan", candidates) if candidates else None
            if text_column is None:
                raise ValueError("CSV tidak memiliki kolom teks ulasan.")
            section("Pratinjau data")
            show_table(data.head())
            gold = validate_gold(data, LABELS)
            if gold is None:
                st.caption("CSV tanpa label gold: hasil berupa prediksi saja.")
            else:
                st.caption("Enam kolom gold terdeteksi: evaluasi confusion matrix akan dihitung setelah prediksi.")

            if st.button("Proses batch", type="primary", width="stretch"):
                texts = data[text_column].fillna("").astype(str).tolist()
                if (not texts or len(texts) > 500 or any(
                    len(text) > 5000 or not normalize_model_v2(text) for text in texts
                )):
                    raise ValueError("Gunakan 1–500 ulasan valid, maksimal 5000 karakter per ulasan.")
                progress = st.progress(0)
                chunks = []
                with st.spinner("Memproses ulasan..."):
                    for index in range(0, len(texts), 8):
                        chunk = texts[index:index + 8]
                        chunks.append(run_prediction(model, chunk))
                        progress.progress(min(index + len(chunk), len(texts)) / len(texts))
                probabilities = np.concatenate(chunks, axis=0)
                predicted = probabilities.argmax(axis=-1)
                output = data.copy()
                for index, label in enumerate(LABELS):
                    output[f"pred_{label}"] = [POLARITY[v] for v in predicted[:, index]]
                    output[f"prob_{label}"] = probabilities[:, index].max(axis=-1)
                st.session_state["batch_result"] = output.to_csv(index=False).encode("utf-8-sig")
                st.session_state["batch_preview"] = output.head(30)
                st.session_state["batch_evaluation"] = {
                    "gold": gold, "predicted": predicted,
                } if gold is not None else None
                # Keep results tied to both selected model and exact uploaded CSV.
                import hashlib
                st.session_state["batch_signature"] = (
                    model["artifact_id"], hashlib.sha256(uploaded_file.getvalue()).hexdigest(), text_column
                )
                st.success(f"{len(texts)} ulasan berhasil diproses.")
        except Exception as error:
            if isinstance(error, ValueError):
                st.error(str(error))
            else:
                st.error("Proses gagal: " + type(error).__name__)

    if uploaded_file is None:
        return
    import hashlib
    current_signature = (
        model["artifact_id"], hashlib.sha256(uploaded_file.getvalue()).hexdigest(),
        text_column if 'text_column' in locals() else None
    )
    if st.session_state.get("batch_signature") != current_signature:
        if "batch_result" in st.session_state:
            note("Model atau CSV berubah. Klik Proses batch untuk memperbarui hasil.")
        return
    if "batch_preview" in st.session_state:
        section("Hasil prediksi terakhir")
        show_table(st.session_state["batch_preview"])
    if "batch_result" in st.session_state:
        st.download_button(
            "Unduh hasil terakhir",
            data=st.session_state["batch_result"],
            file_name="finsight_predictions.csv",
            mime="text/csv", width="stretch",
        )
    evaluation = st.session_state.get("batch_evaluation")
    if evaluation is not None:
        render_batch_evaluation(evaluation["gold"], evaluation["predicted"], LABELS, ASPECTS)


# ============================================================
# PERFORMA MODEL
# ============================================================

def render_model_performance():
    heading(
        "Performa model",
        "Evaluasi deployment seed 42; berbeda dari "
        "agregat eksperimen historis.",
    )

    phases = st.multiselect(
        "Fase",
        ["A", "B"],
        default=["A", "B"],
    )

    split = st.radio(
        "Pengujian",
        ["test_id", "test_ood"],
        horizontal=True,
        format_func=lambda value: {
            "test_id": "In-Domain",
            "test_ood": "Out-of-Domain",
        }[value],
    )

    metric_options = [
        column
        for column in METRICS.select_dtypes(
            include="number"
        ).columns
        if column not in {"seed"}
    ]

    metric = st.selectbox(
        "Metrik evaluasi",
        metric_options,
        index=(
            metric_options.index("F1_pasangan")
            if "F1_pasangan" in metric_options
            else 0
        ),
    )

    filtered = METRICS[
        METRICS["phase"].isin(phases)
        & METRICS["split"].eq(split)
    ].copy()

    if filtered.empty:
        note("Tidak ada data untuk filter yang dipilih.")
    else:
        filtered["Konfigurasi"] = (
            filtered["model"].astype(str)
            + " | "
            + filtered["phase"].astype(str)
            + " | "
            + filtered["mode"].astype(str)
        )

        filtered = filtered.sort_values(
            metric,
            ascending=True,
        )

        fig = px.bar(
            filtered,
            x=metric,
            y="Konfigurasi",
            color="phase",
            orientation="h",
            color_discrete_map={
                "A": "#8A8F94",
                "B": "#C3A46E",
            },
        )

        fig.update_layout(
            xaxis_title=metric,
            yaxis_title=None,
            bargap=0.25,
        )

        fig.update_yaxes(
            tickfont={"size": 10},
        )

        show_chart(
            fig,
            height=max(
                430,
                min(1100, len(filtered) * 28 + 120),
            ),
        )

        section("Detail evaluasi")
        show_table(filtered)

    st.download_button(
        "Unduh metrik deployment",
        data=METRICS.to_csv(index=False),
        file_name="deployment_metrics.csv",
        mime="text/csv",
    )

    render_confusion_matrix(DATA_DIR, REGISTRY, split, phases)

    st.divider()

    section(
        "Hasil eksperimen historis",
        "Tabel ini bukan hasil deployment saat ini.",
    )

    show_table(load_csv("tabel_hasil_akhir.csv"))
    show_table(load_csv("perbandingan_fase_A_vs_B.csv"))


# ============================================================
# EKSPLORASI DATASET
# ============================================================

def render_dataset_explorer():
    heading(
        "Eksplorasi dataset",
        "Statistik agregat tanpa menampilkan "
        "ulasan mentah atau ID pengguna.",
    )

    data = sentiment_distribution()

    applications = sorted(data["app"].unique())
    label_sources = sorted(data["sumber"].unique())

    selected_apps = st.multiselect(
        "Aplikasi",
        applications,
        default=applications,
    )

    selected_sources = st.multiselect(
        "Sumber label",
        label_sources,
        default=label_sources,
    )

    filtered = data[
        data["app"].isin(selected_apps)
        & data["sumber"].isin(selected_sources)
    ]

    if filtered.empty:
        note("Tidak ada data untuk filter yang dipilih.")
    else:
        grouped = (
            filtered
            .groupby(
                ["Aspek", "Sentimen"],
                as_index=False,
            )["jumlah"]
            .sum()
        )

        fig = px.bar(
            grouped,
            x="Aspek",
            y="jumlah",
            color="Sentimen",
            color_discrete_map=SENTIMENT_COLORS,
        )

        fig.update_layout(
            xaxis_title=None,
            yaxis_title="Jumlah label",
            barmode="group",
        )

        fig.update_xaxes(tickangle=-25)

        show_chart(fig, height=440)
        show_table(filtered)

    st.divider()

    section("Sebaran label gold per split")
    show_table(load_csv("sebaran_label_latih.csv"))

    section("Ringkasan pembersihan")
    show_table(load_csv("ringkasan_data.csv"))


# ============================================================
# METODOLOGI
# ============================================================

def render_methodology():
    heading(
        "Metodologi",
        "Dokumentasi eksperimen dan validasi artefak.",
    )

    section("Alur penelitian")

    st.markdown(
        """
        **Scraping → Pembersihan → Anotasi → Training
        → Evaluasi ID/OOD → Ekspor → Inferensi**

        Fase A menggunakan gold label, sedangkan
        Fase B menggunakan gold dan pseudo-label.

        Setiap ulasan dianalisis berdasarkan enam aspek,
        dengan empat kelas untuk masing-masing aspek:

        - Tidak dibahas
        - Negatif
        - Netral
        - Positif

        **F1 pasangan** mengukur kecocokan aspek dan
        polaritas. Akurasi dapat terlihat tinggi akibat
        dominasi kelas *tidak dibahas*.
        """
    )

    section("Registry konfigurasi model")

    model_registry = pd.DataFrame(
        [
            {
                "Model": model["name"],
                "Fase": model["phase"],
                "Mode": model["mode"],
                "Seed": model["seed"],
                "ID": model["artifact_id"],
            }
            for model in REGISTRY
        ]
    )

    show_table(model_registry)

    st.divider()

    section("Laporan validasi Colab")
    show_table(load_csv("validation_report.csv"))

    section("Smoke test historis")
    st.caption(
        "Data ini merupakan hasil historis, "
        "bukan hasil inferensi sesi saat ini."
    )

    show_table(load_csv("smoke_predictions.csv"))


# ============================================================
# NAVIGASI
# ============================================================

navigation = st.navigation(
    {
        "Umum": [
            st.Page(
                render_overview,
                title="Ringkasan",
                icon=":material/dashboard:",
                url_path="ringkasan",
                default=True,
            ),
        ],
        "Prediksi": [
            st.Page(
                render_live_prediction,
                title="Prediksi langsung",
                icon=":material/edit_note:",
                url_path="prediksi-langsung",
            ),
            st.Page(
                render_batch_prediction,
                title="Prediksi batch",
                icon=":material/upload_file:",
                url_path="prediksi-batch",
            ),
        ],
        "Evaluasi": [
            st.Page(
                render_model_performance,
                title="Performa model",
                icon=":material/monitoring:",
                url_path="performa-model",
            ),
            st.Page(
                render_dataset_explorer,
                title="Eksplorasi dataset",
                icon=":material/bar_chart:",
                url_path="eksplorasi-dataset",
            ),
            st.Page(
                render_methodology,
                title="Metodologi",
                icon=":material/menu_book:",
                url_path="metodologi",
            ),
        ],
    },
    expanded=True,
)

with st.sidebar:
    st.divider()
    st.caption("Analisis sentimen ulasan aplikasi keuangan.")
    st.caption("36 konfigurasi  \n6 aspek  \nSeed 42")

navigation.run()