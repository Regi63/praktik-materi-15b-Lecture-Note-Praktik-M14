import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path


st.set_page_config(
    page_title="Simulator Kebijakan Ekonomi",
    page_icon="📊",
    layout="wide",
)


MODEL_PATH = Path(__file__).with_name("model_bisnis.pkl")
FITUR = ["iklan", "diskon", "harga"]
TARGET = ["permintaan", "omzet", "keuntungan", "risiko_stok"]


@st.cache_resource
def muat_model():
    """Memuat model satu kali dan menyimpannya selama aplikasi berjalan."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "model_bisnis.pkl belum tersedia. Jalankan: py train_model.py"
        )
    paket_model = joblib.load(MODEL_PATH)
    return paket_model["model"]


def prediksi_skenario(model, iklan: float, diskon: float, harga: float) -> dict[str, float]:
    """Memprediksi hasil kebijakan menggunakan model Machine Learning."""
    input_data = pd.DataFrame([[iklan, diskon, harga]], columns=FITUR)
    hasil = model.predict(input_data)[0]
    return dict(zip(TARGET, map(float, hasil)))


@st.cache_data
def buat_kurva_respons(
    anggaran_maksimum: int, diskon: int, harga: int, _model
) -> pd.DataFrame:
    """Membuat data kurva respons iklan untuk visualisasi."""
    rentang_iklan = np.arange(0, anggaran_maksimum + 1, 5)
    input_data = pd.DataFrame(
        {
            "iklan": rentang_iklan,
            "diskon": diskon,
            "harga": harga,
        }
    )
    keuntungan = _model.predict(input_data)[:, TARGET.index("keuntungan")]
    return pd.DataFrame({"Anggaran iklan": rentang_iklan, "Keuntungan": keuntungan})


def format_rupiah(nilai: float) -> str:
    return f"Rp {nilai:,.1f} juta".replace(",", "X").replace(".", ",").replace("X", ".")


BASELINE = {"iklan": 10, "diskon": 5, "harga": 100}
model = muat_model()


def kembali_ke_baseline() -> None:
    """Mengembalikan nilai semua widget kebijakan ke kondisi awal."""
    st.session_state["iklan"] = BASELINE["iklan"]
    st.session_state["diskon"] = BASELINE["diskon"]
    st.session_state["harga"] = BASELINE["harga"]


st.title("📊 Simulator Kebijakan Ekonomi")
st.caption("Analisis skenario *what-if*: bandingkan kebijakan baru dengan kondisi baseline.")

with st.sidebar:
    st.header("Tuas Kebijakan")
    st.write("Geser nilai berikut untuk membentuk skenario baru.")
    iklan = st.slider(
        "Anggaran iklan (juta Rp)", 0, 100, BASELINE["iklan"], 1, key="iklan"
    )
    diskon = st.slider(
        "Besaran diskon (%)", 0, 40, BASELINE["diskon"], 1, key="diskon"
    )
    harga = st.slider(
        "Harga awal per unit (ribu Rp)", 70, 130, BASELINE["harga"], 1, key="harga"
    )
    st.divider()

    st.button(
        "Kembalikan ke baseline",
        on_click=kembali_ke_baseline,
        use_container_width=True,
    )

baseline = prediksi_skenario(model, **BASELINE)
skenario = prediksi_skenario(model, iklan, diskon, harga)

delta_untung = skenario["keuntungan"] - baseline["keuntungan"]
delta_omzet = skenario["omzet"] - baseline["omzet"]
delta_permintaan = skenario["permintaan"] - baseline["permintaan"]
delta_risiko = skenario["risiko_stok"] - baseline["risiko_stok"]

st.subheader("Ringkasan Hasil")
col1, col2, col3, col4 = st.columns(4)
col1.metric(
    "Prediksi keuntungan",
    format_rupiah(skenario["keuntungan"]),
    f"{delta_untung:+.1f} juta vs baseline",
)
col2.metric(
    "Prediksi omzet",
    format_rupiah(skenario["omzet"]),
    f"{delta_omzet:+.1f} juta vs baseline",
)
col3.metric(
    "Prediksi permintaan",
    f"{skenario['permintaan']:,.0f} unit",
    f"{delta_permintaan:+.0f} unit vs baseline",
)
col4.metric(
    "Risiko kekurangan stok",
    f"{skenario['risiko_stok']:.1f}%",
    f"{delta_risiko:+.1f} poin",
    delta_color="inverse",
)

if delta_untung > 3:
    st.success(
        f"Skenario ini diperkirakan meningkatkan keuntungan sebesar {format_rupiah(delta_untung)} "
        "dibandingkan baseline."
    )
elif delta_untung < -3:
    st.warning(
        f"Skenario ini diperkirakan menurunkan keuntungan sebesar {format_rupiah(abs(delta_untung))}. "
        "Periksa kembali kombinasi harga, diskon, dan iklan."
    )
else:
    st.info("Keuntungan skenario ini relatif sama dengan baseline.")

grafik_col, detail_col = st.columns([2, 1])

with grafik_col:
    st.subheader("Baseline vs Skenario Baru")
    kategori = ["Keuntungan", "Omzet"]
    nilai_baseline = [baseline["keuntungan"], baseline["omzet"]]
    nilai_skenario = [skenario["keuntungan"], skenario["omzet"]]
    posisi = np.arange(len(kategori))

    fig, ax = plt.subplots(figsize=(8, 4.2))
    lebar = 0.34
    ax.bar(posisi - lebar / 2, nilai_baseline, lebar, label="Baseline", color="#94a3b8")
    ax.bar(posisi + lebar / 2, nilai_skenario, lebar, label="Skenario baru", color="#2563eb")
    ax.set_ylabel("Juta rupiah")
    ax.set_xticks(posisi, kategori)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with detail_col:
    st.subheader("Detail Kebijakan")
    tabel = pd.DataFrame(
        {
            "Variabel": ["Anggaran iklan", "Diskon", "Harga awal"],
            "Baseline": ["Rp10 juta", "5%", "Rp100 ribu"],
            "Skenario": [f"Rp{iklan} juta", f"{diskon}%", f"Rp{harga} ribu"],
        }
    )
    st.dataframe(tabel, hide_index=True, use_container_width=True)

with st.expander("Lihat kurva respons anggaran iklan"):
    kurva = buat_kurva_respons(100, diskon, harga, model)
    st.line_chart(kurva, x="Anggaran iklan", y="Keuntungan", color="#2563eb")
    st.caption("Diskon dan harga dipertahankan sesuai skenario aktif.")

st.divider()
