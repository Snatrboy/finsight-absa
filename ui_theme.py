"""FinSight UI theme and Plotly styling.

Antarmuka netral: warna dasar diatur oleh tema Streamlit (config.toml).
Warna hanya dipakai pada data (sentimen). Semua warna di file ini
bersifat netral/transparan sehingga aman di mode terang maupun gelap.
"""

import streamlit as st


SENTIMENT_COLORS = {
    "Tidak dibahas": "#87938B",
    "Negatif": "#C57970",
    "Netral": "#C3A46E",
    "Positif": "#78A187",
}

LINE = "rgba(127,127,127,0.28)"
LINE_STRONG = "rgba(127,127,127,0.60)"
GRID = "rgba(127,127,127,0.18)"
FILL = "rgba(127,127,127,0.07)"
FILL_ACTIVE = "rgba(127,127,127,0.16)"


_CSS = f"""
<style>
.block-container {{
    max-width: 1280px;
    padding-top: 2rem;
    padding-bottom: 3.5rem;
}}

/* Tipografi */
h1 {{
    font-size: 2rem !important;
    font-weight: 600;
    letter-spacing: -0.02em;
    line-height: 1.25;
    padding-bottom: 0.25rem;
}}
h2, h3 {{ font-weight: 600; letter-spacing: -0.01em; }}

/* Sidebar */
[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}

[data-testid="stSidebarNav"]::before {{
    content: "FinSight";
    display: block;
    font-size: 1.3rem;
    font-weight: 650;
    letter-spacing: -0.02em;
    padding: 0.6rem 0.75rem 0.9rem;
}}

[data-testid="stSidebarNavLink"] {{
    border-radius: 8px;
    padding: 0.45rem 0.75rem;
    margin-bottom: 2px;
}}
[data-testid="stSidebarNavLink"][aria-current="page"] {{
    background: {FILL_ACTIVE};
    font-weight: 600;
}}
[data-testid="stSidebarNavLink"]:hover {{ background: {FILL}; }}

/* Kartu metrik */
[data-testid="stMetric"] {{
    background: {FILL};
    border: 1px solid {LINE};
    border-radius: 10px;
    padding: 16px 18px;
    min-width: 0;
}}
[data-testid="stMetricValue"] {{ font-weight: 650; letter-spacing: -0.02em; }}

/* Catatan netral (pengganti st.info) */
.fs-note {{
    background: {FILL};
    border: 1px solid {LINE};
    border-left: 3px solid {LINE_STRONG};
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0 1rem;
    font-size: 0.92rem;
    line-height: 1.5;
}}

/* Tag filter netral */
[data-baseweb="tag"] {{
    background: {FILL_ACTIVE} !important;
    border-radius: 6px !important;
}}
[data-baseweb="tag"] span {{ color: inherit !important; }}
[data-baseweb="tag"] svg {{ fill: currentColor !important; }}

/* Tombol dan area unggah */
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-secondary"] {{ border-radius: 8px; font-weight: 600; }}
[data-testid="stFileUploaderDropzone"] {{
    border: 1px dashed {LINE};
    border-radius: 10px;
}}

[data-testid="stDataFrame"],
[data-testid="stPlotlyChart"] {{ max-width: 100%; }}

/* Tablet dan HP */
@media (max-width: 768px) {{
    .block-container {{ padding: 1.1rem 0.9rem 2.5rem; }}
    h1 {{ font-size: 1.6rem !important; }}
    h2 {{ font-size: 1.25rem !important; }}

    [data-testid="stHorizontalBlock"] {{ flex-wrap: wrap; gap: 0.75rem; }}
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
        min-width: 100% !important;
        flex: 1 1 100% !important;
    }}

    /* Kartu KPI tetap dua kolom di HP */
    .st-key-kpis [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
        min-width: calc(50% - 0.5rem) !important;
        flex: 1 1 calc(50% - 0.5rem) !important;
    }}
    [data-testid="stMetric"] {{ padding: 12px 14px; }}
    [data-testid="stMetricValue"] {{ font-size: 1.45rem; }}
}}
</style>
"""


def apply_theme() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="fs-note">{text}</div>', unsafe_allow_html=True)


def chart_style(fig):
    """Grafik transparan; warna teks mengikuti tema Streamlit."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 8, "r": 8, "t": 40, "b": 24},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
        },
        autosize=True,
    )
    axis = {
        "gridcolor": GRID,
        "linecolor": LINE,
        "zeroline": False,
        "automargin": True,
    }
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig