"""Optional ground-truth evaluation for FinSight batch predictions."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score
from ui_theme import chart_style

LABEL_NAMES = ['Tidak dibahas', 'Negatif', 'Netral', 'Positif']


def validate_gold(data: pd.DataFrame, labels: list[str]) -> np.ndarray | None:
    """Return 0..3 gold labels, or None when none of the six columns exist."""
    present = [c for c in labels if c in data.columns]
    if not present:
        return None
    if len(present) != len(labels):
        missing = [c for c in labels if c not in data.columns]
        raise ValueError('Untuk evaluasi batch, keenam kolom gold harus tersedia. Kurang: ' + ', '.join(missing))
    gold = data[labels].apply(pd.to_numeric, errors='coerce')
    if gold.isna().any().any() or not gold.isin([0, 1, 2, 3]).all().all():
        raise ValueError('Label gold harus berupa angka bulat 0, 1, 2, atau 3 pada keenam kolom aspek.')
    return gold.to_numpy(dtype=int)


def render_batch_evaluation(gold: np.ndarray, predicted: np.ndarray, labels: list[str], aspects: dict):
    """Show 4x4 CM from this uploaded labeled batch, not historical test data."""
    st.divider()
    st.subheader('Evaluasi batch berlabel')
    st.caption('Confusion matrix ini dihitung dari label sebenarnya pada CSV yang diunggah dan prediksi model yang dipilih, bukan dari test ID/OOD.')
    if gold.shape != predicted.shape or gold.shape[1] != len(labels):
        st.error('Dimensi label dan prediksi tidak cocok; evaluasi tidak dapat ditampilkan.')
        return
    aspect = st.selectbox('Aspek evaluasi', labels, format_func=lambda c: aspects.get(c[2:], c), key='batch_cm_aspect')
    idx = labels.index(aspect)
    y_true, y_pred = gold[:, idx], predicted[:, idx]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
    a, b, c = st.columns(3)
    a.metric('Jumlah ulasan', len(y_true))
    b.metric('Akurasi', f'{np.mean(y_true == y_pred):.1%}')
    c.metric('Macro F1', f'{f1_score(y_true, y_pred, labels=[0,1,2,3], average="macro", zero_division=0):.3f}')
    fig = go.Figure(data=go.Heatmap(
        z=cm, x=LABEL_NAMES, y=LABEL_NAMES,
        colorscale=[[0, '#F3F5F3'], [1, '#668D7B']],
        text=cm.astype(str), texttemplate='%{text}',
        hovertemplate='Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>',
        colorbar=dict(title='Jumlah'),
    ))
    fig.update_layout(xaxis_title='Prediksi model', yaxis_title='Label sebenarnya', height=430)
    fig.update_yaxes(autorange='reversed')
    chart_style(fig)
    st.plotly_chart(fig, width='stretch', theme='streamlit', config={'displayModeBar': False})
    st.caption('Baris = label sebenarnya; kolom = prediksi. Sel diagonal adalah prediksi yang benar. Kelas yang tidak muncul tetap ditampilkan dengan nilai nol.')
