# ==========================================================================
# GoldPulse — Aplikasi Peramalan & Simulasi Harga Emas Harian
# Dibangun dengan Streamlit untuk proyek Analisis Deret Waktu
# ==========================================================================
import re
import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats as sstats
from scipy import optimize
import plotly.graph_objects as go

from statsmodels.tsa.holtwinters import SimpleExpSmoothing, Holt, ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf as sm_acf

# ==========================================================================
# KONFIGURASI HALAMAN & TEMA WARNA (Emas - Hitam - Putih, minimalis modern)
# ==========================================================================
st.set_page_config(
    page_title="GoldPulse | Peramalan Harga Emas",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

GOLD = "#D4AF37"
GOLD_SOFT = "#E9C767"
GOLD_DARK = "#A9842A"
BLACK = "#0E0E0F"
CARD_DARK = "#17181B"
WHITE = "#FFFFFF"
GRAY_BG = "#F6F5F2"
GRAY_TEXT = "#8C8C8C"
GREEN = "#2BA84A"
RED = "#D1473A"

# -------- palet warna kartu (terinspirasi referensi dashboard: kuning, pink, hijau, biru) --------
CARD_VARIANTS = {
    "gold":     {"bg": "#FBF1D6", "accent": "#9C7A1E", "icon_bg": "#F0DFA0"},
    "rose":     {"bg": "#FBE4EC", "accent": "#B14C68", "icon_bg": "#F3C3D4"},
    "sage":     {"bg": "#E3F0E4", "accent": "#3E7D55", "icon_bg": "#BEE0C4"},
    "sky":      {"bg": "#E3EEFA", "accent": "#2E6DA4", "icon_bg": "#BFDCF5"},
    "lavender": {"bg": "#EEE6FA", "accent": "#6E4F9E", "icon_bg": "#D6C2F0"},
    "white":    {"bg": "#FFFFFF", "accent": BLACK, "icon_bg": "#F0EFEA"},
}
SIZE_PX = {"hero": 34, "normal": 26, "small": 20}

CUSTOM_CSS = f"""
<style>
    .stApp {{
        background-color: {GRAY_BG};
    }}
    section[data-testid="stSidebar"] {{
        background-color: {BLACK};
        border-right: 1px solid #222;
    }}
    section[data-testid="stSidebar"] * {{
        color: {WHITE} !important;
    }}
    section[data-testid="stSidebar"] .stRadio > label {{
        color: {WHITE} !important;
    }}
    div[role="radiogroup"] label {{
        background-color: transparent;
        border-radius: 12px;
        padding: 9px 12px;
        margin-bottom: 3px;
        transition: all 0.15s ease-in-out;
        font-size: 14.5px;
    }}
    div[role="radiogroup"] label:hover {{
        background-color: #1f2023;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] label div[data-testid="stMarkdownContainer"] p {{
        font-size: 15px !important;
        font-weight: 500;
        letter-spacing: 0.2px;
    }}
    .gp-brand {{
        display:flex; align-items:center; gap:10px;
        padding: 6px 2px 18px 2px; border-bottom: 1px solid #262626;
        margin-bottom: 14px;
    }}
    .gp-brand-mark {{
        width:34px; height:34px; border-radius:9px;
        background: linear-gradient(135deg, {GOLD_SOFT}, {GOLD_DARK});
        display:flex; align-items:center; justify-content:center;
        font-weight:800; color:{BLACK}; font-size:16px;
    }}
    .gp-brand-text {{ font-size:18px; font-weight:700; letter-spacing:0.5px;}}
    .gp-brand-sub {{ font-size:11px; color:#9a9a9a; margin-top:-4px;}}

    h1, h2, h3 {{ color: {BLACK}; font-weight: 700; }}
    .gp-page-title {{ font-size: 32px; font-weight: 800; color:{BLACK}; margin-bottom:0px; letter-spacing:-0.3px;}}
    .gp-page-sub {{ color: {GRAY_TEXT}; font-size:15px; font-weight:400; margin-top:4px; margin-bottom: 20px;}}
    .gp-section-tag {{
        display:inline-block; font-size:11.5px; font-weight:800; letter-spacing:0.6px;
        text-transform:uppercase; color:{GOLD_DARK}; margin-bottom:2px;
    }}

    .gp-card {{
        background-color: {WHITE};
        border-radius: 16px;
        padding: 18px 20px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.04);
        border: 1px solid #ECEAE3;
    }}
    .gp-card-dark {{
        background-color: {CARD_DARK};
        border-radius: 16px;
        padding: 18px 20px;
        color: {WHITE};
    }}
    .gp-kpi-label {{ font-size: 12.5px; color:{GRAY_TEXT}; font-weight:600; text-transform:uppercase; letter-spacing:0.4px;}}
    .gp-kpi-value {{ font-size: 26px; font-weight:800; color:{BLACK}; margin-top:2px;}}
    .gp-kpi-value-gold {{ font-size: 26px; font-weight:800; color:{GOLD_DARK}; margin-top:2px;}}
    .gp-kpi-delta-up {{ color:{GREEN}; font-size:12.5px; font-weight:600;}}
    .gp-kpi-delta-down {{ color:{RED}; font-size:12.5px; font-weight:600;}}

    .gp-pill {{
        display:inline-block; padding:3px 12px; border-radius:999px;
        background-color: #FBF3DE; color:{GOLD_DARK}; font-size:12px; font-weight:700;
        border: 1px solid #F0DFAE;
    }}
    .gp-badge-best {{
        display:inline-block; padding:4px 14px; border-radius:999px;
        background: linear-gradient(135deg, {GOLD_SOFT}, {GOLD_DARK});
        color:{BLACK}; font-size:12.5px; font-weight:800;
    }}
    div[data-testid="stMetric"] {{
        background-color: {WHITE};
        border: 1px solid #ECEAE3;
        padding: 14px 16px 10px 16px;
        border-radius: 16px;
    }}
    div[data-testid="stMetricLabel"] {{ color:{GRAY_TEXT}; }}

    /* --- Paksa label widget, caption, & teks markdown default tetap gelap & terbaca,
       apa pun preferensi tema terang/gelap di browser/sistem operasi pengguna.
       Diterapkan di level kontainer saja (bukan ke setiap span/label di dalamnya),
       supaya tidak menimpa warna aksen yang sengaja kita atur sendiri (pill, dsb). --- */
    .stApp {{ color: {BLACK} !important; }}
    [data-testid="stWidgetLabel"] {{ color: {BLACK} !important; }}
    [data-testid="stCaptionContainer"] {{ color: {BLACK} !important; }}
    [data-testid="stMarkdownContainer"] {{ color: {BLACK} !important; }}
    /* sidebar tetap putih (selector lebih spesifik, jadi menang di area sidebar) */
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {{ color: {WHITE} !important; }}
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{ color: {WHITE} !important; }}
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{ color: {WHITE} !important; }}
    .stButton>button {{
        background-color: {BLACK}; color:{WHITE}; border-radius:10px;
        border: 1px solid {BLACK}; font-weight:600; padding: 8px 18px;
    }}
    .stButton>button:hover {{ background-color:{GOLD_DARK}; border-color:{GOLD_DARK}; color:{BLACK};}}
    .stDownloadButton>button {{
        background-color: {WHITE}; color:{BLACK}; border-radius:10px;
        border: 1.5px solid {BLACK}; font-weight:600;
    }}
    hr {{ border-top: 1px solid #E6E3D9; }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_TEMPLATE = dict(
    layout=go.Layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color=BLACK, family="Helvetica, Arial, sans-serif"),
        xaxis=dict(showgrid=True, gridcolor="#EFEDE6", zeroline=False),
        yaxis=dict(showgrid=True, gridcolor="#EFEDE6", zeroline=False),
        colorway=[GOLD_DARK, BLACK, GRAY_TEXT, RED, GREEN],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=40, b=10),
    )
)

# ==========================================================================
# FUNGSI BANTUAN UMUM (KPI card, loader data, dsb.)
# ==========================================================================
def kpi_card(label, value, sub=None, gold=False, variant=None, icon=None, size="normal"):
    """Kartu KPI berwarna. `variant` memilih palet (gold/rose/sage/sky/lavender/white);
    bila tidak diisi, `gold=True` dipakai sbg jalan pintas warna emas (kompatibel lama).
    `icon` = emoji kecil sbg 'logo' di pojok kartu. `size` = hero/normal/small (ukuran angka)."""
    v = CARD_VARIANTS.get(variant or ("gold" if gold else "white"), CARD_VARIANTS["white"])
    val_px = SIZE_PX.get(size, 26)
    sub_html = f'<div style="font-size:12px;color:{GRAY_TEXT};margin-top:4px;">{sub}</div>' if sub else ""
    icon_html = (
        f'<div style="width:30px;height:30px;border-radius:9px;background:{v["icon_bg"]};'
        f'display:flex;align-items:center;justify-content:center;font-size:15px;margin-bottom:8px;">{icon}</div>'
        if icon else ""
    )
    html = (
        f'<div style="background:{v["bg"]};border-radius:16px;padding:16px 18px;'
        f'border:1px solid rgba(0,0,0,0.045);">'
        f'{icon_html}'
        f'<div class="gp-kpi-label">{label}</div>'
        f'<div style="font-size:{val_px}px;font-weight:800;color:{v["accent"]};'
        f'line-height:1.15;margin-top:2px;">{value}</div>'
        f'{sub_html}'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)

def section_title(tag_text, title_text, variant="gold"):
    """Label kecil berwarna (pill) + judul bold — dipakai utk memecah bagian panjang
    menjadi blok-blok berwarna, meniru gaya referensi dashboard (dinamis, tidak kaku)."""
    v = CARD_VARIANTS.get(variant, CARD_VARIANTS["gold"])
    st.markdown(
        f'<div style="margin-top:14px;margin-bottom:2px;">'
        f'<span style="display:inline-block;padding:3px 12px;border-radius:999px;'
        f'background:{v["bg"]};color:{v["accent"]};font-size:11px;font-weight:800;'
        f'letter-spacing:0.6px;text-transform:uppercase;">{tag_text}</span>'
        f'<div style="font-size:19px;font-weight:800;color:{BLACK};margin-top:6px;">{title_text}</div>'
        f'</div>', unsafe_allow_html=True
    )

def page_header(title, subtitle, icon=None):
    icon_html = f'<span style="font-size:28px;margin-right:10px;vertical-align:-3px;">{icon}</span>' if icon else ""
    st.markdown(f'<div class="gp-page-title">{icon_html}{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="gp-page-sub">{subtitle}</div>', unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_data(file_bytes_or_path):
    df = pd.read_excel(file_bytes_or_path, sheet_name="GoldPulse")
    df.columns = ["Tanggal", "Harga"]
    df["Tanggal"] = pd.to_datetime(df["Tanggal"])
    df = df.sort_values("Tanggal").reset_index(drop=True)
    return df

def compute_log_return(price: pd.Series) -> pd.Series:
    return np.log(price / price.shift(1))

def train_test_split_ts(series: pd.Series, train_frac: float):
    n = len(series)
    n_train = int(round(n * train_frac))
    train, test = series.iloc[:n_train], series.iloc[n_train:]
    # pastikan frekuensi harian tetap melekat setelah slicing (dibutuhkan statsmodels)
    try:
        train = train.asfreq("D")
        test = test.asfreq("D")
    except Exception:
        pass
    return train, test

def get_price_series(df):
    """Series harga dengan DatetimeIndex berfrekuensi harian eksplisit (dibutuhkan
    statsmodels agar get_forecast() dapat menghasilkan indeks tanggal masa depan yang benar)."""
    s = df.set_index("Tanggal")["Harga"]
    try:
        s = s.asfreq("D")
    except Exception:
        pass
    return s

def aic_bic_from_rss(rss, nobs, k):
    """AIC/BIC pendekatan Gaussian conditional sum-of-squares (dipakai jika model tidak
    menyediakan AIC/BIC langsung, mis. pada ES manual atau GARCH manual)."""
    sigma2 = max(rss / nobs, 1e-12)
    aic = nobs * np.log(sigma2) + 2 * k
    bic = nobs * np.log(sigma2) + k * np.log(nobs)
    return aic, bic

def mae_rmse(actual, pred):
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    mae = np.mean(np.abs(actual - pred))
    rmse = np.sqrt(np.mean((actual - pred) ** 2))
    mape = np.mean(np.abs((actual - pred) / actual)) * 100
    return mae, rmse, mape

def ljung_box_test(residuals, lags=10):
    res = acorr_ljungbox(residuals, lags=[lags], return_df=True)
    return float(res["lb_stat"].iloc[0]), float(res["lb_pvalue"].iloc[0])

def acf_values(x, nlags=20):
    return sm_acf(x, nlags=nlags, fft=True)

def plot_series(x, y, name, color=GOLD_DARK, yaxis_title="", fill=False):
    fig = go.Figure(layout=PLOTLY_TEMPLATE["layout"])
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="lines", name=name,
        line=dict(color=color, width=1.8),
        fill="tozeroy" if fill else None,
        fillcolor="rgba(212,175,55,0.08)" if fill else None,
    ))
    fig.update_layout(height=380, yaxis_title=yaxis_title, hovermode="x unified")
    return fig

def plot_acf_bar(acfs, title, nlags):
    n_eff = acfs.shape[0]
    ci = 1.96 / np.sqrt(n_eff)
    fig = go.Figure(layout=PLOTLY_TEMPLATE["layout"])
    fig.add_trace(go.Bar(x=list(range(1, nlags + 1)), y=acfs[1:nlags + 1],
                          marker_color=GOLD_DARK, name="ACF"))
    fig.add_hline(y=ci, line_dash="dash", line_color=RED, opacity=0.6)
    fig.add_hline(y=-ci, line_dash="dash", line_color=RED, opacity=0.6)
    fig.update_layout(height=320, title=title, yaxis_title="ACF")
    return fig

# -------------------- GARCH(1,1) manual (tanpa dependensi paket 'arch') -----
def garch11_negloglik(params, r):
    omega, alpha, beta = params
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
        return 1e12
    n = len(r)
    sigma2 = np.empty(n)
    sigma2[0] = np.var(r)
    for t in range(1, n):
        sigma2[t] = omega + alpha * r[t - 1] ** 2 + beta * sigma2[t - 1]
    sigma2 = np.maximum(sigma2, 1e-12)
    ll = -0.5 * np.sum(np.log(2 * np.pi * sigma2) + r ** 2 / sigma2)
    return -ll

def fit_garch11(returns: np.ndarray):
    r_c = returns - returns.mean()
    x0 = [np.var(r_c) * 0.05, 0.08, 0.85]
    res = optimize.minimize(garch11_negloglik, x0=x0, args=(r_c,), method="Nelder-Mead",
                             options={"maxiter": 6000, "xatol": 1e-8, "fatol": 1e-8})
    omega, alpha, beta = res.x
    n = len(r_c)
    sigma2 = np.empty(n)
    sigma2[0] = np.var(r_c)
    for t in range(1, n):
        sigma2[t] = omega + alpha * r_c[t - 1] ** 2 + beta * sigma2[t - 1]
    nll = res.fun
    k = 3
    aic = 2 * nll + 2 * k
    bic = 2 * nll + k * np.log(n)
    return dict(omega=omega, alpha=alpha, beta=beta, sigma2=sigma2, aic=aic, bic=bic,
                persistence=alpha + beta, nll=nll)

# -------------------- SIMULATOR --------------------
def simulate_price_return(n_obs, p0, trend_choice, slope, mu_r, sigma,
                           seasonal_on, s_period, amplitude,
                           shock_on, shock_period, shock_pct,
                           vol_mode, garch_params, hivol_on, hivol_start, hivol_dur, hivol_mult,
                           seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n_obs)

    # --- komponen tren (hanya dipakai bila mode berbasis level P_t = T_t+S_t+eps_t) ---
    if trend_choice == "Naik":
        beta1 = abs(slope)
    elif trend_choice == "Turun":
        beta1 = -abs(slope)
    else:
        beta1 = 0.0

    # --- bangkitkan sigma_t (dasar) ---
    sigma_t = np.full(n_obs, sigma)
    if hivol_on:
        start = int(hivol_start)
        dur = int(hivol_dur)
        end = min(start + dur, n_obs)
        if start < n_obs:
            sigma_t[start:end] = sigma * hivol_mult

    # --- bangkitkan return r_t ---
    r = np.zeros(n_obs)
    if vol_mode == "GARCH":
        omega, alpha, beta = garch_params
        sigma2 = np.zeros(n_obs)
        sigma2[0] = omega / max(1 - alpha - beta, 1e-6)
        eps = np.zeros(n_obs)
        z = rng.standard_normal(n_obs)
        eps[0] = np.sqrt(sigma2[0]) * z[0]
        r[0] = mu_r + eps[0]
        for i in range(1, n_obs):
            sigma2[i] = omega + alpha * eps[i - 1] ** 2 + beta * sigma2[i - 1]
            eps[i] = np.sqrt(sigma2[i]) * z[i]
            r[i] = mu_r + eps[i]
    else:
        z = rng.standard_normal(n_obs)
        r = mu_r + sigma_t * z

    # --- tambahkan komponen musiman pada return (opsional, amplitudo kecil) ---
    if seasonal_on and s_period > 0:
        r = r + (amplitude / 100.0) * np.sin(2 * np.pi * t / s_period)

    # --- tren ditambahkan sebagai drift pada return agar konsisten dgn P_t=P_{t-1}e^{r_t} ---
    r = r + beta1

    # --- lonjakan harga (price shock) ---
    if shock_on:
        idx = int(shock_period)
        if 0 <= idx < n_obs:
            r[idx] += np.log(1 + shock_pct / 100.0)

    price = np.empty(n_obs + 1)
    price[0] = p0
    for i in range(1, n_obs + 1):
        price[i] = price[i - 1] * np.exp(r[i - 1])

    return price, r, sigma_t

# ==========================================================================
# PAGE 1 — DATA HARGA EMAS
# ==========================================================================
def page_data(df):
    page_header("Data Harga Emas", "Ringkasan data harian GoldPulse — sheet 'GoldPulse' pada dataset_proyek.xlsx", icon="🥇")

    price = df["Harga"]
    c1, c2, c3 = st.columns(3)
    with c1:
        kpi_card("Jumlah Observasi", f"{len(df):,}",
                  sub=f"{df['Tanggal'].min().date()} s/d {df['Tanggal'].max().date()}",
                  variant="sky", icon="📅")
    with c2:
        kpi_card("Harga Minimum", f"{price.min():,.2f}", sub="ribu Rp / gram",
                  variant="rose", icon="🔻")
    with c3:
        kpi_card("Harga Maksimum", f"{price.max():,.2f}", sub="ribu Rp / gram",
                  variant="gold", icon="🔺", size="hero")

    c4, c5, c6 = st.columns(3)
    with c4:
        kpi_card("Rata-rata", f"{price.mean():,.2f}", variant="sage", icon="📊")
    with c5:
        kpi_card("Median", f"{price.median():,.2f}", variant="lavender", icon="➗")
    with c6:
        kpi_card("Simpangan Baku", f"{price.std():,.2f}", variant="sky", icon="📐")

    st.write("")
    section_title("Visualisasi", "Grafik Harga Emas terhadap Waktu", variant="gold")
    fig = plot_series(df["Tanggal"], price, "Harga Emas (P_t)", color=GOLD_DARK,
                       yaxis_title="Ribu Rp / gram", fill=True)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Lihat tabel data mentah"):
        st.dataframe(df, use_container_width=True, height=300)

# ==========================================================================
# PAGE 2 — ANALISIS HARGA (eksplorasi pola)
# ==========================================================================
def page_price_analysis(df):
    page_header("Analisis Harga", "Eksplorasi tren, periode naik/turun, dan perubahan fluktuasi harga", icon="📈")

    price = df["Harga"]
    window = st.slider("Jendela rata-rata bergerak (hari) untuk identifikasi tren", 5, 60, 20, step=5)
    roll_mean = price.rolling(window).mean()
    roll_std = price.rolling(window).std()

    fig = go.Figure(layout=PLOTLY_TEMPLATE["layout"])
    fig.add_trace(go.Scatter(x=df["Tanggal"], y=price, name="Harga Aktual",
                              line=dict(color="#C9C9C9", width=1.2)))
    fig.add_trace(go.Scatter(x=df["Tanggal"], y=roll_mean, name=f"Rata-rata Bergerak ({window}h)",
                              line=dict(color=GOLD_DARK, width=2.2)))
    fig.update_layout(height=400, title="Harga vs Rata-rata Bergerak (indikasi tren)")
    st.plotly_chart(fig, use_container_width=True)

    # identifikasi periode naik / turun berdasarkan arah rata-rata bergerak
    direction = np.sign(roll_mean.diff()).fillna(0)
    streaks = []
    cur_dir, cur_start = None, None
    for i in range(len(direction)):
        d = direction.iloc[i]
        if d == 0:
            continue
        if d != cur_dir:
            if cur_dir is not None:
                streaks.append((cur_dir, cur_start, df["Tanggal"].iloc[i - 1]))
            cur_dir, cur_start = d, df["Tanggal"].iloc[i]
    if cur_dir is not None:
        streaks.append((cur_dir, cur_start, df["Tanggal"].iloc[-1]))
    streak_df = pd.DataFrame(streaks, columns=["Arah", "Mulai", "Selesai"])
    streak_df["Arah"] = streak_df["Arah"].map({1: "⬆ Naik", -1: "⬇ Turun"})
    streak_df["Durasi (hari)"] = (streak_df["Selesai"] - streak_df["Mulai"]).dt.days
    streak_df = streak_df.sort_values("Durasi (hari)", ascending=False).reset_index(drop=True)

    colA, colB = st.columns([1.2, 1])
    with colA:
        st.markdown("##### Periode Tren Terpanjang (berdasarkan arah rata-rata bergerak)")
        st.dataframe(streak_df.head(8), use_container_width=True, hide_index=True)
    with colB:
        st.markdown("##### Volatilitas Bergerak (indikasi periode fluktuatif)")
        thr = roll_std.mean() + roll_std.std()
        fig2 = go.Figure(layout=PLOTLY_TEMPLATE["layout"])
        fig2.add_trace(go.Scatter(x=df["Tanggal"], y=roll_std, name="Std bergerak",
                                   line=dict(color=BLACK, width=1.6)))
        fig2.add_hline(y=thr, line_dash="dash", line_color=RED,
                        annotation_text="ambang volatilitas tinggi")
        fig2.update_layout(height=330)
        st.plotly_chart(fig2, use_container_width=True)
        n_high = int((roll_std > thr).sum())
        st.caption(f"Terdeteksi **{n_high}** hari dengan volatilitas di atas ambang "
                   f"(mean + 1 std dari rolling-std {window} hari).")

    st.markdown("##### Perubahan Harga Harian (first difference, ΔP_t)")
    diff = price.diff()
    fig3 = plot_series(df["Tanggal"], diff, "ΔP_t", color=BLACK, yaxis_title="Perubahan harga")
    st.plotly_chart(fig3, use_container_width=True)

# ==========================================================================
# PAGE 3 — ANALISIS RETURN
# ==========================================================================
def page_return_analysis(df):
    page_header("Analisis Return", "Return log rₜ = log(Pₜ / Pₜ₋₁) dan statistik dasarnya", icon="🔁")

    price = df["Harga"]
    ret = compute_log_return(price).dropna()
    dates = df["Tanggal"].iloc[1:]

    st.latex(r"r_t = \log\left(\dfrac{P_t}{P_{t-1}}\right)")

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card("Rata-rata rₜ", f"{ret.mean():.5f}", variant="sky", icon="🔁")
    with c2: kpi_card("Simpangan Baku", f"{ret.std():.5f}", variant="gold", icon="📏", size="hero")
    with c3: kpi_card("Skewness", f"{sstats.skew(ret):.3f}", variant="rose", icon="↩️")
    with c4: kpi_card("Excess Kurtosis", f"{sstats.kurtosis(ret):.3f}", variant="lavender", icon="🏔️")

    section_title("Visualisasi", "Grafik Return Harian (rₜ)", variant="gold")
    fig = plot_series(dates, ret, "Return (log)", color=GOLD_DARK, yaxis_title="rₜ")
    fig.add_hline(y=0, line_color="#BBBBBB", line_width=1)
    st.plotly_chart(fig, use_container_width=True)

    c5, c6 = st.columns(2)
    with c5:
        section_title("Statistik", "Distribusi Return", variant="sage")
        fig_h = go.Figure(layout=PLOTLY_TEMPLATE["layout"])
        fig_h.add_trace(go.Histogram(x=ret, nbinsx=40, marker_color=GOLD_DARK, name="rₜ"))
        fig_h.update_layout(height=330)
        st.plotly_chart(fig_h, use_container_width=True)
    with c6:
        section_title("Statistik", "Statistik Ringkas Return", variant="sky")
        stat_tbl = pd.DataFrame({
            "Statistik": ["N", "Mean", "Median", "Std. Dev", "Min", "Max", "Skewness", "Excess Kurtosis"],
            "Nilai": [len(ret), ret.mean(), ret.median(), ret.std(), ret.min(), ret.max(),
                      sstats.skew(ret), sstats.kurtosis(ret)]
        })
        st.dataframe(stat_tbl, use_container_width=True, hide_index=True)
        st.caption("Excess kurtosis > 0 mengindikasikan *fat tail* (umum pada data finansial).")

# ==========================================================================
# PAGE 4 — PEMODELAN
# ==========================================================================
def fit_exp_smoothing(train, test, kind):
    """kind in {'SES','Holt','ETS'}"""
    if kind == "SES":
        model = SimpleExpSmoothing(train, initialization_method="estimated").fit(optimized=True)
        k = 2
    elif kind == "Holt":
        model = Holt(train, initialization_method="estimated").fit(optimized=True)
        k = 3
    else:  # ETS damped trend, additive error, no seasonal
        model = ExponentialSmoothing(train, trend="add", damped_trend=True,
                                      initialization_method="estimated").fit(optimized=True)
        k = 4
    fitted = model.fittedvalues
    resid = train.values - fitted.values
    rss = float(np.sum(resid ** 2))
    aic, bic = aic_bic_from_rss(rss, len(train), k)
    fc = model.forecast(len(test))
    mae, rmse, mape = mae_rmse(test.values, fc.values)
    return dict(kind=kind, model=model, fitted=fitted, resid=resid, aic=aic, bic=bic,
                mae=mae, rmse=rmse, mape=mape, forecast_test=fc)

def fit_arima_model(train, test, order):
    model = ARIMA(train, order=order).fit()
    aic, bic = model.aic, model.bic
    resid = model.resid
    fc = model.get_forecast(steps=len(test))
    fc_mean = fc.predicted_mean
    mae, rmse, mape = mae_rmse(test.values, fc_mean.values)
    return dict(kind=f"ARIMA{order}", model=model, resid=resid, aic=aic, bic=bic,
                mae=mae, rmse=rmse, mape=mape, forecast_test=fc_mean, forecast_obj=fc)

def fit_sarima_model(train, test, order, seasonal_order):
    model = SARIMAX(train, order=order, seasonal_order=seasonal_order,
                     enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    aic, bic = model.aic, model.bic
    resid = model.resid
    fc = model.get_forecast(steps=len(test))
    fc_mean = fc.predicted_mean
    mae, rmse, mape = mae_rmse(test.values, fc_mean.values)
    label = f"SARIMA{order}x{seasonal_order}"
    return dict(kind=label, model=model, resid=resid, aic=aic, bic=bic,
                mae=mae, rmse=rmse, mape=mape, forecast_test=fc_mean, forecast_obj=fc)

def page_modeling(df):
    page_header("Pemodelan", "Bangun model Exponential Smoothing, ARIMA, dan (opsional) SARIMA pada data training", icon="🧮")

    price = get_price_series(df)

    train_frac = st.slider("Proporsi data training", 0.6, 0.9, 0.8, step=0.05,
                            help="Pembagian dilakukan tanpa mengacak urutan waktu.")
    train, test = train_test_split_ts(price, train_frac)
    st.caption(f"Training: **{len(train)}** obs ({train.index.min().date()} – {train.index.max().date()})  |  "
               f"Testing: **{len(test)}** obs ({test.index.min().date()} – {test.index.max().date()})")

    st.markdown("---")
    section_title("Grup Model A", "Exponential Smoothing", variant="sage")
    es_choice = st.multiselect("Pilih metode Exponential Smoothing yang akan dijalankan",
                                ["SES", "Holt", "ETS"], default=["SES", "Holt", "ETS"])

    section_title("Grup Model B", "ARIMA (p, d, q)", variant="gold")
    c1, c2, c3 = st.columns(3)
    with c1: p = st.number_input("p (ordo AR)", 0, 5, 1)
    with c2: d = st.number_input("d (ordo differencing)", 0, 2, 1)
    with c3: q = st.number_input("q (ordo MA)", 0, 5, 1)
    run_arima = st.checkbox("Jalankan ARIMA dengan ordo di atas", value=True)

    section_title("Grup Model C — Opsional", "SARIMA (p,d,q)(P,D,Q)s", variant="lavender")
    run_sarima = st.checkbox("Aktifkan SARIMA (jika terindikasi struktur musiman)", value=False)
    if run_sarima:
        c4, c5, c6, c7 = st.columns(4)
        with c4: P = st.number_input("P", 0, 3, 1)
        with c5: D = st.number_input("D", 0, 2, 0)
        with c6: Q = st.number_input("Q", 0, 3, 1)
        with c7: s = st.number_input("s (periode musiman)", 2, 365, 7)

    if st.button("🔧 Jalankan / Perbarui Semua Model", type="primary"):
        results = {}
        with st.spinner("Melatih model..."):
            for kind in es_choice:
                try:
                    results[kind] = fit_exp_smoothing(train, test, kind)
                except Exception as e:
                    st.warning(f"Model {kind} gagal: {e}")
            if run_arima:
                try:
                    results[f"ARIMA({p},{d},{q})"] = fit_arima_model(train, test, (p, d, q))
                except Exception as e:
                    st.warning(f"ARIMA gagal: {e}")
            if run_sarima:
                try:
                    results[f"SARIMA({p},{d},{q})({P},{D},{Q})[{s}]"] = fit_sarima_model(
                        train, test, (p, d, q), (P, D, Q, s))
                except Exception as e:
                    st.warning(f"SARIMA gagal: {e}")
        st.session_state["model_results"] = results
        st.session_state["train_series"] = train
        st.session_state["test_series"] = test
        st.success(f"{len(results)} model berhasil dilatih. Buka halaman **Perbandingan Model** untuk melihat hasil.")

    if "model_results" in st.session_state:
        st.markdown("---")
        st.markdown("##### Ringkasan cepat model yang sudah dilatih")
        rows = []
        for name, r in st.session_state["model_results"].items():
            rows.append([name, r["aic"], r["bic"], r["mae"], r["rmse"]])
        quick_df = pd.DataFrame(rows, columns=["Model", "AIC", "BIC", "MAE", "RMSE"])
        st.dataframe(quick_df.style.format({"AIC": "{:.2f}", "BIC": "{:.2f}", "MAE": "{:.2f}", "RMSE": "{:.2f}"}),
                     use_container_width=True, hide_index=True)

# ==========================================================================
# PAGE 5 — PERBANDINGAN MODEL
# ==========================================================================
def model_group(name):
    """Kelompok model dipakai supaya AIC/BIC hanya dibandingkan sesama kelompok
    (mis. ARIMA dibandingkan dengan ARIMA lain, bukan langsung dengan SES) —
    karena cara menghitung AIC/BIC bisa berbeda antar jenis model."""
    if name in ("SES", "Holt", "ETS"):
        return "Exponential Smoothing"
    if name.startswith("SARIMA"):
        return "SARIMA"
    if name.startswith("ARIMA"):
        return "ARIMA"
    return "Lainnya"

def _rank_within_group(values: dict, group_of):
    """Peringkat bilangan asli (1, 2, 3, ...) dihitung TERPISAH per kelompok
    (1 = AIC/BIC terkecil/terbaik di kelompoknya), bukan dinormalisasi — supaya
    AIC/BIC hanya dibandingkan sesama kelompok model (mis. ARIMA vs ARIMA lain,
    bukan ARIMA langsung vs SES), karena cara menghitung AIC/BIC bisa berbeda
    antar jenis model. Dasi (nilai sama persis) diberi peringkat yang sama
    (method='min'), bukan pecahan."""
    names = list(values.keys())
    groups = {}
    for n in names:
        groups.setdefault(group_of(n), []).append(n)
    out = {}
    for members in groups.values():
        r = pd.Series({m: values[m] for m in members}).rank(method="min")
        for m in members:
            out[m] = r[m]
    return pd.Series(out)

def _rank_global(values: dict):
    """Peringkat bilangan asli (1, 2, 3, ...) dihitung lintas SEMUA model
    (dipakai utk MAE/RMSE, karena satuan & data testing-nya sama sehingga
    memang bisa dibandingkan langsung antar jenis model)."""
    return pd.Series(values).rank(method="min")

def compute_model_scores(results):
    """Skor gabungan tiap model (semakin KECIL semakin baik):
        Skor = 0,2 x peringkat AIC (sesama kelompok)
             + 0,2 x peringkat BIC (sesama kelompok)
             + 0,3 x peringkat RMSE (lintas semua model)
             + 0,3 x peringkat MAE  (lintas semua model)
             + 2   (penalti, jika p-value uji Ljung-Box <= 0,05)
    Peringkat memakai bilangan asli (1, 2, 3, ...), bukan dinormalisasi.
    AIC & BIC diperingkat HANYA sesama kelompok model (Exponential Smoothing /
    ARIMA / SARIMA dinilai terpisah) karena nilainya belum tentu pada skala
    yang sama antar jenis model; MAE & RMSE diperingkat lintas SEMUA model
    karena diukur pada data testing & satuan yang sama."""
    names = list(results.keys())
    aic_vals = {n: results[n]["aic"] for n in names}
    bic_vals = {n: results[n]["bic"] for n in names}
    mae_vals = {n: results[n]["mae"] for n in names}
    rmse_vals = {n: results[n]["rmse"] for n in names}

    aic_rank = _rank_within_group(aic_vals, model_group)
    bic_rank = _rank_within_group(bic_vals, model_group)
    mae_rank = _rank_global(mae_vals)
    rmse_rank = _rank_global(rmse_vals)

    penalty = {}
    for n in names:
        resid = results[n].get("resid")
        p_val = None
        if resid is not None and len(resid) > 15:
            try:
                _, p_val = ljung_box_test(pd.Series(resid).dropna(), lags=10)
            except Exception:
                p_val = None
        penalty[n] = 2.0 if (p_val is not None and p_val <= 0.05) else 0.0

    score = (0.2 * aic_rank + 0.2 * bic_rank + 0.3 * rmse_rank + 0.3 * mae_rank
             + pd.Series(penalty))
    return score

def recommend_model(results):
    """Model dengan skor terendah menang. Skor dibulatkan 6 desimal dulu sebelum
    dibandingkan (dua skor yang SEHARUSNYA persis sama bisa beda di urutan
    desimal ke-16 akibat pembulatan floating-point komputer, bukan perbedaan
    yang nyata). Kalau masih SERI setelah dibulatkan, dimenangkan oleh model
    dengan RMSE lebih kecil, supaya hasilnya tidak bergantung pada urutan model
    diproses (bukan pada seberapa akurat modelnya)."""
    score = compute_model_scores(results).round(6)
    rmse_vals = pd.Series({n: results[n]["rmse"] for n in results})
    order = pd.DataFrame({"score": score, "rmse": rmse_vals}).sort_values(["score", "rmse"])
    return order.index[0]

def page_model_comparison():
    page_header("Perbandingan Model", "Tabel perbandingan AIC/BIC/MAE/RMSE serta diagnostik residual", icon="⚖️")

    if "model_results" not in st.session_state:
        st.info("Belum ada model yang dilatih. Buka halaman **Pemodelan** terlebih dahulu.")
        return

    results = st.session_state["model_results"]
    scores = compute_model_scores(results)
    best = recommend_model(results)

    rows = []
    for name, r in results.items():
        rows.append([name, model_group(name), r["aic"], r["bic"], r["mae"], r["rmse"], r["mape"], scores[name]])
    comp_df = pd.DataFrame(rows, columns=["Model", "Kelompok", "AIC", "BIC", "MAE", "RMSE", "MAPE (%)", "Skor"])
    comp_df = comp_df.sort_values("Skor").reset_index(drop=True)

    st.markdown(f'<span class="gp-badge-best">★ Model Direkomendasikan: {best}</span>', unsafe_allow_html=True)
    st.write("")

    def _highlight_best_row(row):
        return ["background-color:#FBF3DE" if row["Model"] == best else "" for _ in row]

    st.dataframe(
        comp_df.style.format({"AIC": "{:.2f}", "BIC": "{:.2f}", "MAE": "{:.2f}", "RMSE": "{:.2f}",
                               "MAPE (%)": "{:.2f}", "Skor": "{:.3f}"})
                .apply(_highlight_best_row, axis=1),
        use_container_width=True, hide_index=True,
    )

    st.caption(
        "**Dasar pemilihan (Skor, semakin kecil semakin baik):** Skor = 0,2 × peringkat AIC "
        "+ 0,2 × peringkat BIC + 0,3 × peringkat RMSE + 0,3 × peringkat MAE, ditambah penalti "
        "+2 jika residual masih berautokorelasi (uji Ljung-Box, p-value ≤ 0,05). Peringkat AIC & BIC "
        "dihitung **hanya sesama kelompok model** (Exponential Smoothing vs ARIMA vs SARIMA dinilai "
        "terpisah, kolom **Kelompok**), karena nilai AIC/BIC antar jenis model belum tentu pada skala "
        "yang sama. Peringkat MAE & RMSE dihitung lintas **semua** model, karena diukur pada data "
        "testing & satuan yang sama sehingga memang bisa dibandingkan langsung."
    )

    st.markdown("---")
    st.markdown("##### Diagnostik Residual")
    model_pick = st.selectbox("Pilih model untuk diagnostik residual", list(results.keys()))
    r = results[model_pick]
    resid = pd.Series(r["resid"]).dropna()

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(layout=PLOTLY_TEMPLATE["layout"])
        fig.add_trace(go.Scatter(y=resid.values, mode="lines", line=dict(color=BLACK, width=1.2), name="Residual"))
        fig.add_hline(y=0, line_color=GOLD_DARK)
        fig.update_layout(height=320, title="Plot Residual")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        acfs = acf_values(resid, nlags=20)
        fig2 = plot_acf_bar(acfs, "ACF Residual", 20)
        st.plotly_chart(fig2, use_container_width=True)

    if len(resid) > 15:
        lb_stat, lb_p = ljung_box_test(resid, lags=10)
        verdict = "✅ Residual terindikasi *white noise* (tidak ada autokorelasi signifikan)." if lb_p > 0.05 \
                  else "⚠️ Masih terdapat autokorelasi pada residual — model dapat disempurnakan."
        st.markdown(f"**Uji Ljung-Box (lag 10):** statistik Q = `{lb_stat:.3f}`, p-value = `{lb_p:.4f}`  \n{verdict}")

# ==========================================================================
# PAGE 6 — PERAMALAN
# ==========================================================================
def refit_full_and_forecast(kind, full_series, horizon):
    """Refit model terpilih pada SELURUH data (train+test) lalu ramalkan ke depan."""
    if kind == "SES":
        m = SimpleExpSmoothing(full_series, initialization_method="estimated").fit(optimized=True)
        fc = m.forecast(horizon)
        return fc, None
    if kind == "Holt":
        m = Holt(full_series, initialization_method="estimated").fit(optimized=True)
        fc = m.forecast(horizon)
        return fc, None
    if kind == "ETS":
        m = ExponentialSmoothing(full_series, trend="add", damped_trend=True,
                                  initialization_method="estimated").fit(optimized=True)
        fc = m.forecast(horizon)
        return fc, None
    if kind.startswith("ARIMA"):
        order = eval(kind.replace("ARIMA", ""))
        m = ARIMA(full_series, order=order).fit()
        fco = m.get_forecast(horizon)
        ci = fco.conf_int(alpha=0.05)
        return fco.predicted_mean, ci
    if kind.startswith("SARIMA"):
        # parse "SARIMA(p,d,q)(P,D,Q)[s]"
        m1 = re.search(r"\((\d+),(\d+),(\d+)\)\((\d+),(\d+),(\d+)\)\[(\d+)\]", kind)
        p_, d_, q_, P_, D_, Q_, s_ = map(int, m1.groups())
        m = SARIMAX(full_series, order=(p_, d_, q_), seasonal_order=(P_, D_, Q_, s_),
                    enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        fco = m.get_forecast(horizon)
        ci = fco.conf_int(alpha=0.05)
        return fco.predicted_mean, ci
    raise ValueError("Model tidak dikenali")

def page_forecast(df):
    page_header("Peramalan Harga", "Peramalan harga emas ke depan menggunakan model terpilih", icon="🔮")

    if "model_results" not in st.session_state:
        st.info("Latih model terlebih dahulu di halaman **Pemodelan**.")
        return

    results = st.session_state["model_results"]
    best = recommend_model(results)
    model_pick = st.selectbox("Pilih model untuk peramalan", list(results.keys()),
                               index=list(results.keys()).index(best))
    horizon = st.radio("Horizon peramalan (hari)", [7, 14, 30], horizontal=True, index=0)

    if st.button("📈 Buat Peramalan", type="primary"):
        full_series = get_price_series(df)
        with st.spinner("Menghitung peramalan..."):
            fc_mean, ci = refit_full_and_forecast(model_pick, full_series, horizon)
        future_dates = pd.date_range(full_series.index[-1] + pd.Timedelta(days=1), periods=horizon)
        fc_mean.index = future_dates
        if ci is not None:
            ci.index = future_dates

        fig = go.Figure(layout=PLOTLY_TEMPLATE["layout"])
        tail = full_series.iloc[-90:]
        fig.add_trace(go.Scatter(x=tail.index, y=tail.values, name="Harga Aktual",
                                  line=dict(color=BLACK, width=1.6)))
        fig.add_trace(go.Scatter(x=fc_mean.index, y=fc_mean.values, name="Peramalan",
                                  line=dict(color=GOLD_DARK, width=2.4, dash="dot")))
        if ci is not None:
            fig.add_trace(go.Scatter(x=list(ci.index) + list(ci.index[::-1]),
                                      y=list(ci.iloc[:, 1]) + list(ci.iloc[:, 0][::-1]),
                                      fill="toself", fillcolor="rgba(212,175,55,0.18)",
                                      line=dict(color="rgba(0,0,0,0)"), name="CI 95%", showlegend=True))
        fig.update_layout(height=430, title=f"Peramalan {horizon} hari — Model: {model_pick}")
        st.plotly_chart(fig, use_container_width=True)

        fc_table = pd.DataFrame({"Tanggal": future_dates, "Peramalan Harga": fc_mean.values})
        if ci is not None:
            fc_table["Batas Bawah (95%)"] = ci.iloc[:, 0].values
            fc_table["Batas Atas (95%)"] = ci.iloc[:, 1].values
        st.dataframe(fc_table.style.format({c: "{:.2f}" for c in fc_table.columns if c != "Tanggal"}),
                     use_container_width=True, hide_index=True)
        csv = fc_table.to_csv(index=False).encode("utf-8")
        st.download_button("⬇ Unduh hasil peramalan (CSV)", csv, "peramalan_goldpulse.csv", "text/csv")

# ==========================================================================
# PAGE 7 — ANALISIS VOLATILITAS
# ==========================================================================
def page_volatility(df):
    page_header("Analisis Volatilitas", "Menelusuri jejak volatility clustering pada return harga emas", icon="🌪️")

    price = df["Harga"]
    ret = compute_log_return(price).dropna()
    dates = df["Tanggal"].iloc[1:]
    ret2 = ret ** 2
    ret_abs = ret.abs()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Return (rₜ)")
        st.plotly_chart(plot_series(dates, ret, "rₜ", color=GOLD_DARK), use_container_width=True)
    with c2:
        metric_choice = st.radio("Ukuran fluktuasi", ["rₜ² (kuadrat)", "|rₜ| (absolut)"], horizontal=True)
        y_vol = ret2 if metric_choice.startswith("rₜ²") else ret_abs
        st.plotly_chart(plot_series(dates, y_vol, metric_choice, color=BLACK), use_container_width=True)

    st.markdown("---")
    c3, c4 = st.columns(2)
    with c3:
        acfs2 = acf_values(ret2.values, nlags=20)
        st.plotly_chart(plot_acf_bar(acfs2, "ACF dari rₜ²", 20), use_container_width=True)
    with c4:
        acfs_abs = acf_values(ret_abs.values, nlags=20)
        st.plotly_chart(plot_acf_bar(acfs_abs, "ACF dari |rₜ|", 20), use_container_width=True)

    lb_stat, lb_p = ljung_box_test(ret2, lags=10)
    if lb_p < 0.05:
        st.success(
            f"**Uji Ljung-Box pada rₜ² (lag 10): Q = {lb_stat:.2f}, p-value = {lb_p:.5f} < 0.05.** "
            "ACF dari rₜ² dan |rₜ| menunjukkan autokorelasi positif yang signifikan pada beberapa lag awal — "
            "ini adalah indikasi **volatility clustering**: periode fluktuasi besar cenderung diikuti oleh "
            "periode fluktuasi besar lainnya, dan periode tenang diikuti periode tenang."
        )
    else:
        st.info(f"Uji Ljung-Box pada rₜ² (lag 10): Q = {lb_stat:.2f}, p-value = {lb_p:.5f} ≥ 0.05. "
                "Tidak terdapat indikasi volatility clustering yang kuat pada data ini.")

    st.markdown("---")
    section_title("Deteksi", "Periode Volatilitas Tinggi (rolling standard deviation)", variant="rose")
    win = st.slider("Jendela rolling (hari)", 5, 60, 20, step=5, key="vol_win")
    roll_std = ret.rolling(win).std()
    thr = roll_std.mean() + roll_std.std()
    fig = go.Figure(layout=PLOTLY_TEMPLATE["layout"])
    fig.add_trace(go.Scatter(x=dates, y=roll_std, name=f"Rolling Std ({win}h)", line=dict(color=GOLD_DARK)))
    fig.add_hline(y=thr, line_dash="dash", line_color=RED, annotation_text="ambang tinggi")
    fig.update_layout(height=330)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    section_title("Fitur Tambahan", "GARCH(1,1) — Estimasi Volatilitas Kondisional", variant="lavender")
    st.caption("Diimplementasikan langsung dengan estimasi *maximum likelihood* (tanpa dependensi paket eksternal 'arch').")
    if st.button("Estimasi GARCH(1,1) pada data return"):
        with st.spinner("Mengestimasi parameter GARCH..."):
            g = fit_garch11(ret.values)
        c5, c6, c7, c8 = st.columns(4)
        with c5: kpi_card("omega (ω)", f"{g['omega']:.2e}", variant="sky", icon="ω")
        with c6: kpi_card("alpha (α)", f"{g['alpha']:.4f}", variant="sage", icon="α")
        with c7: kpi_card("beta (β)", f"{g['beta']:.4f}", variant="rose", icon="β")
        with c8: kpi_card("Persistensi (α+β)", f"{g['persistence']:.4f}", variant="gold", icon="🌪️", size="hero")
        st.caption(f"AIC = {g['aic']:.2f}  |  BIC = {g['bic']:.2f}. Nilai α+β mendekati 1 menunjukkan "
                   "volatilitas bersifat *persisten* — konsisten dengan temuan volatility clustering di atas.")
        fig_g = plot_series(dates, np.sqrt(g["sigma2"]), "σₜ (GARCH conditional volatility)", color=GOLD_DARK)
        st.plotly_chart(fig_g, use_container_width=True)

# ==========================================================================
# PAGE 8 — SIMULATOR
# ==========================================================================
VOL_PRESETS = {"Rendah": 0.005, "Sedang": 0.012, "Tinggi": 0.025}

def page_simulator():
    page_header("Simulator Skenario", "Bangkitkan data harga & return sintetis dengan parameter yang dapat diatur", icon="🎛️")

    # Catatan: widget TIDAK dibungkus st.form agar opsi bersyarat (mis. parameter GARCH
    # yang hanya muncul saat 'GARCH' dipilih) dapat tampil secara reaktif/instan.
    section_title("Langkah 1", "Parameter Dasar", variant="sky")
    c1, c2, c3 = st.columns(3)
    with c1: n_obs = st.selectbox("Jumlah observasi", [100, 180, 365, 730], index=2)
    with c2: p0 = st.number_input("Harga awal", min_value=1.0, value=1250.0, step=10.0)
    with c3: seed = st.number_input("Random seed", min_value=0, value=123, step=1)

    section_title("Langkah 2", "Tren Harga", variant="gold")
    c4, c5 = st.columns(2)
    with c4: trend_choice = st.radio("Pilihan tren", ["Tidak ada", "Naik", "Turun"], horizontal=True)
    with c5: slope = st.number_input("Slope tren (β₁, dalam skala return harian)",
                                      value=0.0003, step=0.0001, format="%.4f")

    section_title("Langkah 3", "Return & Gangguan Acak", variant="sage")
    c6, c7 = st.columns(2)
    with c6: mu_r = st.number_input("Rata-rata return (μ)", value=0.0005, step=0.0001, format="%.4f")
    with c7: vol_level = st.radio("Volatilitas dasar", ["Rendah", "Sedang", "Tinggi"], horizontal=True)
    sigma = VOL_PRESETS[vol_level]
    st.caption(f"σ terpakai untuk tingkat '{vol_level}': **{sigma}**")

    section_title("Langkah 4", "Musiman", variant="lavender")
    c8, c9, c10 = st.columns(3)
    with c8: seasonal_on = st.checkbox("Aktifkan pola musiman")
    with c9: s_period = st.number_input("Periode musiman (s)", min_value=2, value=7)
    with c10: amplitude = st.number_input("Amplitudo musiman (%)", min_value=0.0, value=1.0)

    section_title("Langkah 5", "Lonjakan Harga (Price Shock)", variant="rose")
    c11, c12, c13 = st.columns(3)
    with c11: shock_on = st.checkbox("Aktifkan price shock")
    with c12: shock_period = st.number_input("Periode kejadian (indeks hari ke-)", min_value=0, value=180)
    with c13: shock_pct = st.number_input("Perubahan harga (%)", value=8.0, step=1.0)

    section_title("Langkah 6", "Model Volatilitas", variant="sky")
    vol_mode = st.radio("Model volatilitas", ["Konstan", "GARCH"], horizontal=True)
    garch_params = (1e-5, 0.1, 0.85)
    if vol_mode == "GARCH":
        cg1, cg2, cg3 = st.columns(3)
        with cg1: omega_in = st.number_input("omega (ω)", value=0.00001, format="%.6f")
        with cg2: alpha_in = st.number_input("alpha (α)", value=0.10, step=0.01, format="%.2f")
        with cg3: beta_in = st.number_input("beta (β)", value=0.85, step=0.01, format="%.2f")
        garch_params = (omega_in, alpha_in, beta_in)
        if alpha_in + beta_in >= 1:
            st.warning("⚠️ α + β ≥ 1: proses GARCH tidak stasioner (variansi tak hingga pada jangka panjang). "
                       "Pertimbangkan menurunkan nilai α atau β.")
        if omega_in <= 0:
            st.warning("⚠️ omega (ω) harus lebih besar dari 0.")

    section_title("Langkah 7 — Opsional", "Periode Volatilitas Tinggi (alternatif sederhana dari GARCH)", variant="lavender")
    c14, c15, c16 = st.columns(3)
    with c14: hivol_on = st.checkbox("Aktifkan periode volatilitas tinggi")
    with c15: hivol_start = st.number_input("Mulai periode (indeks ke-)", min_value=0, value=200)
    with c16: hivol_dur = st.number_input("Durasi (hari)", min_value=1, value=20)
    hivol_mult = st.slider("Pengali volatilitas pada periode tsb.", 1.0, 5.0, 3.0, step=0.5)

    submitted = st.button("🎲 Generate Data", type="primary")

    if submitted:
        price, r, sigma_t = simulate_price_return(
            n_obs, p0, trend_choice, slope, mu_r, sigma,
            seasonal_on, s_period, amplitude,
            shock_on, shock_period, shock_pct,
            vol_mode, garch_params, hivol_on, hivol_start, hivol_dur, hivol_mult, int(seed))
        st.session_state["last_sim"] = dict(price=price, r=r, n_obs=n_obs, p0=p0,
                                             trend=trend_choice, mu_r=mu_r, sigma=sigma,
                                             vol_mode=vol_mode, seed=seed)
        st.success("Data simulasi berhasil dibangkitkan.")

    if "last_sim" in st.session_state:
        sim = st.session_state["last_sim"]
        price, r = sim["price"], sim["r"]
        t_idx = np.arange(len(price))

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("##### Harga Simulasi")
            st.plotly_chart(plot_series(t_idx, price, "Harga Simulasi", color=GOLD_DARK, fill=True),
                             use_container_width=True)
        with c2:
            st.markdown("##### Return Simulasi")
            st.plotly_chart(plot_series(t_idx[1:], r, "Return Simulasi", color=BLACK), use_container_width=True)

        k1, k2, k3, k4 = st.columns(4)
        with k1: kpi_card("Harga Akhir", f"{price[-1]:,.2f}", variant="gold", icon="🥇", size="hero")
        with k2: kpi_card("Harga Min / Max", f"{price.min():,.0f} / {price.max():,.0f}", variant="sky", icon="↕️")
        with k3: kpi_card("Std Return", f"{r.std():.5f}", variant="sage", icon="〰️")
        cummax = np.maximum.accumulate(price)
        mdd = ((price - cummax) / cummax).min() * 100
        with k4: kpi_card("Max Drawdown", f"{mdd:.2f}%", variant="rose", icon="📉")

        st.markdown("##### Simpan sebagai skenario untuk dibandingkan")
        cc1, cc2 = st.columns(2)
        with cc1:
            if st.button("💾 Simpan sebagai Skenario 1"):
                st.session_state.setdefault("scenarios", {})["Skenario 1"] = dict(sim)
                st.success("Tersimpan sebagai Skenario 1.")
        with cc2:
            if st.button("💾 Simpan sebagai Skenario 2"):
                st.session_state.setdefault("scenarios", {})["Skenario 2"] = dict(sim)
                st.success("Tersimpan sebagai Skenario 2.")

# ==========================================================================
# PAGE 9 — PERBANDINGAN SKENARIO
# ==========================================================================
def page_scenario_comparison():
    page_header("Perbandingan Skenario", "Bandingkan dua (atau lebih) skenario simulasi yang telah disimpan", icon="🧭")

    scenarios = st.session_state.get("scenarios", {})
    if len(scenarios) < 2:
        st.info("Simpan minimal **2 skenario** terlebih dahulu dari halaman **Simulator** "
                "(gunakan parameter berbeda, misalnya volatilitas rendah vs tinggi, atau tanpa tren vs tren naik).")
        return

    names = list(scenarios.keys())
    c1, c2 = st.columns(2)
    with c1: pick_a = st.selectbox("Skenario A", names, index=0)
    with c2: pick_b = st.selectbox("Skenario B", names, index=min(1, len(names) - 1))

    sa, sb = scenarios[pick_a], scenarios[pick_b]

    fig = go.Figure(layout=PLOTLY_TEMPLATE["layout"])
    fig.add_trace(go.Scatter(y=sa["price"], name=f"{pick_a} — Harga", line=dict(color=GOLD_DARK, width=2)))
    fig.add_trace(go.Scatter(y=sb["price"], name=f"{pick_b} — Harga", line=dict(color=BLACK, width=2)))
    fig.update_layout(height=400, title="Perbandingan Harga")
    st.plotly_chart(fig, use_container_width=True)

    fig2 = go.Figure(layout=PLOTLY_TEMPLATE["layout"])
    fig2.add_trace(go.Scatter(y=sa["r"], name=f"{pick_a} — Return", line=dict(color=GOLD_DARK, width=1.2)))
    fig2.add_trace(go.Scatter(y=sb["r"], name=f"{pick_b} — Return", line=dict(color=BLACK, width=1.2)))
    fig2.update_layout(height=330, title="Perbandingan Return")
    st.plotly_chart(fig2, use_container_width=True)

    def summarize(s):
        price, r = s["price"], s["r"]
        cummax = np.maximum.accumulate(price)
        mdd = ((price - cummax) / cummax).min() * 100
        lb_stat, lb_p = ljung_box_test(pd.Series(r ** 2), lags=10)
        return dict(**{
            "Harga Akhir": f"{price[-1]:,.2f}",
            "Harga Min": f"{price.min():,.2f}",
            "Harga Max": f"{price.max():,.2f}",
            "Rata-rata Return": f"{r.mean():.5f}",
            "Std Return": f"{r.std():.5f}",
            "Max Drawdown (%)": f"{mdd:.2f}",
            "Ljung-Box p-value (rₜ²)": f"{lb_p:.4f}",
            "Indikasi Clustering": "Ya" if lb_p < 0.05 else "Tidak",
            "Model Volatilitas": s.get("vol_mode", "-"),
            "Tren": s.get("trend", "-"),
        })

    summary = pd.DataFrame({pick_a: summarize(sa), pick_b: summarize(sb)})
    st.markdown("##### Tabel Ringkasan Perbandingan")
    st.dataframe(summary, use_container_width=True)

# ==========================================================================
# PAGE 10 — PANDUAN PENGGUNAAN
# ==========================================================================
def page_guide():
    page_header("Panduan Penggunaan", "Panduan lengkap penggunaan aplikasi GoldPulse", icon="📘")
    st.caption("Klik tiap bagian di bawah ini untuk membuka detailnya.")

    with st.expander("I. Cara menjalankan program", expanded=True):
        st.markdown("""
Buka tautan berikut:

**https://goldpulse-app-adwproject.streamlit.app/**
""")

    with st.expander("II. Cara membaca data pada sheet GoldPulse"):
        st.markdown("""
1. Siapkan file **.xlsx** dengan struktur data pada sheet yang dinamakan **"GoldPulse"** sebagai berikut:

| Tanggal | Harga Emas (RibuRp per Gram) |
|---|---|
| 2025-01-01 | ... |
| 2025-01-02 | ... |
| ... | ... |
| 2026-12-31 | ... |

2. Unggah file **.xlsx** tersebut pada ujung kiri bawah aplikasi (panel **Sumber Data**).

Aplikasi akan membaca `dataset_proyek.xlsx` jika tidak ada file yang diunggah.
""")

    with st.expander("III. Cara melihat harga dan return"):
        st.markdown("""
- Tekan dan buka halaman **"Data Harga Emas"** untuk melihat ringkasan dari data.
- Tekan dan buka halaman **"Analisis Harga"** untuk melihat tren, periode naik/turun, dan perubahan
  fluktuasi harga. Anda dapat memilih **Jendela rata-rata bergerak (hari)** untuk identifikasi tren.
- Tekan dan buka halaman **"Analisis Return"** untuk melihat ringkasan mengenai return.
""")

    with st.expander("IV. Cara memilih model"):
        st.markdown("""
1. Tekan dan buka halaman **"Pemodelan"** dan pilih proporsi data training.
2. Pada bagian **"Grup Model A"**, pengguna dapat memilih model **SES**, **Holt**, dan **ETS**.
3. Pada bagian **"Grup Model B"**, pengguna dapat memilih untuk menjalankan model **ARIMA** dengan
   ordo yang dipilih, lalu centang **"Jalankan ARIMA dengan ordo di atas"**.
4. Pada bagian **"Grup Model C"**, pengguna dapat memilih untuk menjalankan model **SARIMA** dengan
   ordo musiman dan periode musiman yang dipilih (*ordo non-musiman bernilai sama dengan ordo model
   ARIMA yang telah dipilih*).
5. Pada bagian bawah halaman, tekan tombol **"Jalankan / Perbarui Semua Model"** untuk menjalankan
   model yang terpilih.
""")

    with st.expander("V. Cara membaca AIC dan BIC"):
        st.markdown("""
Tekan dan buka halaman **"Perbandingan Model"** untuk melihat nilai AIC dan BIC dari model yang
telah dipilih.

**AIC (*Akaike Information Criterion*)** dan **BIC (*Bayesian Information Criterion*)** mengukur
kecocokan model dan memberi penalti pada kerumitan model. AIC memberi penalti berdasarkan jumlah
parameter, sedangkan BIC memberi penalti berdasarkan jumlah parameter dan banyak observasi.

Secara umum, model dengan AIC atau BIC yang **lebih kecil** merupakan model yang lebih baik.
""")

    with st.expander("VI. Cara membaca MAE, RMSE, dan MAPE"):
        st.markdown("""
Tekan dan buka halaman **"Perbandingan Model"** untuk melihat nilai MAE, RMSE, dan MAPE dari model
yang telah dipilih.

- **MAE (*Mean Absolute Error*)** adalah rata-rata selisih absolut nilai aktual dan prediksi.
- **RMSE (*Root Mean Squared Error*)** adalah akar dari rata-rata kuadrat selisih nilai aktual
  dan prediksi.
- **MAPE (*Mean Absolute Percentage Error*)** adalah rata-rata selisih absolut nilai aktual dan
  prediksi yang dinyatakan dalam persen dari nilai aktual.

Model dengan nilai MAE, RMSE, atau MAPE yang **lebih rendah** merupakan model yang lebih akurat
dalam memprediksi data *testing*.
""")

    with st.expander("VII. Cara membaca grafik volatilitas"):
        st.markdown("""
Tekan dan buka halaman **"Analisis Volatilitas"** untuk melihat grafik-grafik volatilitas. Pilih
ukuran fluktuasi yang diinginkan.

Return (rₜ) menyatakan nilai logaritmik dari perbandingan harga emas hari ke-t terhadap hari
sebelumnya.

Pada grafik return (rₜ), fluktuasi yang besar dalam suatu periode menunjukkan perubahan harga emas
yang besar (volatil) di sekitar periode tersebut.

Pada grafik return kuadrat atau absolut (rₜ² atau |rₜ|), periode dengan rata-rata nilai yang tinggi
menunjukkan perubahan harga emas yang besar (volatil) di sekitar periode tersebut. Kedua grafik
tersebut menghilangkan arah perubahan harga sehingga volatilitas lebih mudah untuk dilihat.

Grafik ACF dari rₜ² atau |rₜ| menunjukkan korelasi return kuadrat atau absolut dengan selisih hari
(*lag*) tertentu. Grafik ACF yang positif dan meluruh dengan lambat mengindikasikan ***volatility
clustering***, yaitu periode dengan fluktuasi besar cenderung diikuti oleh periode dengan
fluktuasi besar, dan periode tenang cenderung diikuti oleh periode yang relatif tenang.
""")

    with st.expander("VIII. Cara memilih model terbaik"):
        st.markdown("""
Tekan dan buka halaman **"Perbandingan Model"** untuk melihat model terbaik.

Uji **Ljung-Box** dilakukan untuk memeriksa autokorelasi pada residual model. Nilai *p-value* yang
kecil mengindikasikan bahwa residual masih mempunyai autokorelasi.

Model terbaik dipilih dari model dengan nilai AIC, BIC, MAE, dan RMSE yang relatif lebih kecil dan
tidak terindikasi memiliki autokorelasi pada residualnya (*p-value* > 0,05 pada uji Ljung-Box).

Aplikasi memilih model terbaik dengan cara memberi peringkat pada setiap model terhadap ukuran AIC,
BIC, MAE, dan RMSE. Untuk setiap ukuran, model diberikan peringkat yang lebih kecil jika nilai
ukuran tersebut lebih kecil. Setiap model diberikan skor dari rata-rata keempat peringkat dengan
penalti (penambahan 2 pada skor) jika *p-value* uji Ljung-Box ≤ 0,05. Kemudian model dengan skor
terendah akan dipilih sebagai model terbaik.
""")

    with st.expander("IX. Cara melakukan peramalan"):
        st.markdown("""
1. Tekan dan buka halaman **"Peramalan"**.
2. Pilih model yang digunakan untuk peramalan.
3. Pilih horizon peramalan.
4. Tekan tombol **"Buat Peramalan"** untuk melihat hasil peramalan.
""")

    with st.expander("X. Cara memasukkan parameter simulasi"):
        st.markdown("""
1. Tekan dan buka halaman **"Simulator"**.
2. Tetapkan jumlah observasi dan harga yang diinginkan. Gunakan *random seed* dan parameter yang
   sama agar hasil simulasi dapat direproduksi.
3. Tetapkan tipe tren, lalu besar kemiringannya dengan **"Slope tren"**.
4. Tetapkan rata-rata return dan jenis volatilitas dasarnya.
5. Aktifkan pola musiman lalu pilih periode musiman dan amplitudo musiman. *(Opsional)*
6. Aktifkan lonjakan harga lalu pilih periode kejadian dan perubahan harga untuk lonjakan tersebut.
   *(Opsional)*
7. Aktifkan periode volatilitas tinggi, lalu pilih periode mulai, durasi, dan pengali volatilitas
   (besaran volatilitas) untuk periode volatilitas tinggi. *(Opsional)*
8. Tekan tombol **"Generate Data"** untuk membangkitkan hasil simulasi.
""")

    with st.expander("XI. Cara membandingkan skenario"):
        st.markdown("""
1. Pada halaman **"Simulator"**, masukkan parameter simulasi, bangkitkan hasil simulasi, lalu
   simpan sebagai skenario 1. Lakukan hal serupa untuk skenario 2 yang akan dibandingkan.
2. Tekan dan buka halaman **"Perbandingan Skenario"** untuk melihat perbandingan skenario yang
   telah dipilih.
""")

# ==========================================================================
# MAIN — NAVIGASI SIDEBAR
# ==========================================================================
def main():
    with st.sidebar:
        brand_html = (
            '<div class="gp-brand">'
            '<div class="gp-brand-mark">🥇</div>'
            '<div>'
            '<div class="gp-brand-text">GoldPulse</div>'
            '<div class="gp-brand-sub">Peramalan &amp; Simulasi Harga Emas</div>'
            '</div>'
            '</div>'
        )
        st.markdown(brand_html, unsafe_allow_html=True)

        nav_items = [
            ("data", "🥇", "Data Harga Emas"),
            ("harga", "📈", "Analisis Harga"),
            ("return", "🔁", "Analisis Return"),
            ("model", "🧮", "Pemodelan"),
            ("compare", "⚖️", "Perbandingan Model"),
            ("forecast", "🔮", "Peramalan"),
            ("vol", "🌪️", "Analisis Volatilitas"),
            ("sim", "🎛️", "Simulator"),
            ("scenario", "🧭", "Perbandingan Skenario"),
            ("guide", "📘", "Panduan"),
        ]
        nav_labels = [f"{icon}  {name}" for _, icon, name in nav_items]
        picked_label = st.radio("Navigasi", nav_labels, label_visibility="collapsed")
        page_key = nav_items[nav_labels.index(picked_label)][0]

        st.markdown("---")
        st.markdown("##### Sumber Data")
        uploaded = st.file_uploader("Unggah dataset_proyek.xlsx", type=["xlsx"])
        st.caption("Jika tidak diunggah, aplikasi akan mencoba membaca `dataset_proyek.xlsx` "
                   "pada folder yang sama dengan skrip ini.")

    # -------- load data (upload > file lokal) --------
    df = None
    try:
        if uploaded is not None:
            df = load_data(uploaded)
        else:
            df = load_data("dataset_proyek.xlsx")
    except Exception as e:
        st.error("Dataset belum ditemukan. Silakan unggah file **dataset_proyek.xlsx** "
                 "(sheet 'GoldPulse') melalui panel di sidebar.")
        st.stop()

    if page_key == "data":
        page_data(df)
    elif page_key == "harga":
        page_price_analysis(df)
    elif page_key == "return":
        page_return_analysis(df)
    elif page_key == "model":
        page_modeling(df)
    elif page_key == "compare":
        page_model_comparison()
    elif page_key == "forecast":
        page_forecast(df)
    elif page_key == "vol":
        page_volatility(df)
    elif page_key == "sim":
        page_simulator()
    elif page_key == "scenario":
        page_scenario_comparison()
    elif page_key == "guide":
        page_guide()


if __name__ == "__main__":
    main()
