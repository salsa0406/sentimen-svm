"""
Analisis Sentimen Ulasan E-Commerce Bahasa Indonesia Menggunakan Support Vector Machine
Aplikasi demo untuk model yang dilatih pada notebook UAS Text Mining Kelompok 5.

File yang harus ada di folder yang sama (dihasilkan sel terakhir notebook):
    model_terbaik.pkl, stopwords.pkl, kamus_slang.pkl
"""
import html
import io
import re
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from Sastrawi.Dictionary.ArrayDictionary import ArrayDictionary
from Sastrawi.Stemmer.Stemmer import Stemmer
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

BASE = Path(__file__).parent

# ---------------------------------------------------------------------------
# Angka ringkasan model. Samakan dengan output notebook kalian kalau dilatih ulang.
# ---------------------------------------------------------------------------
INFO = {
    "data_mentah": 21840,   # komentar pada dataset asli
    "data_model": 5416,     # data unik yang dipakai model (setelah buang duplikat/konflik)
    "data_latih": 4332,
    "data_uji": 1084,
    "param_c": 2,
    "ngram": "unigram + bigram",
    "f1_cv": 93.01,         # macro F1 cross validation (data training)
    "akurasi_uji": 95.02,   # (1084 - 54 salah tebak) / 1084 pada data testing
}

# Harus SAMA PERSIS dengan daftar di notebook (sel 3.2), karena memengaruhi hasil stemming.
KATA_SERAPAN = [
    "review", "seller", "packing", "shock", "wow", "oke", "top", "order", "checkout",
    "refund", "garansi", "ongkir", "kurir", "voucher", "diskon", "original", "fast", "respon",
]

def rb(n):
    """Angka dengan titik ribuan gaya Indonesia: 21840 -> 21.840"""
    return f"{int(n):,}".replace(",", ".")


WARNA = {"positive": "#2F7D5B", "neutral": "#A27F2C", "negative": "#B5473A"}
NAMA = {"positive": "Positif", "neutral": "Netral", "negative": "Negatif"}
URUTAN = ["positive", "neutral", "negative"]

CONTOH = [
    "Barangnya sesuai deskripsi, packing rapi, seller ramah.",
    "Biasa aja sih, standar sesuai harga.",
    "Kecewa banget, barang rusak dan seller tidak merespon.",
    "Bukan jelek kok, malah oke!",
    "Wow, senang banget ditipu!",
]

st.set_page_config(page_title="Sentimen Ulasan E-Commerce", layout="wide")

# ---------------------------------------------------------------------------
# Tampilan
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&family=Source+Sans+3:wght@400;500;600&display=swap');

html, body, [class*="css"], .stMarkdown, .stTextArea textarea, .stButton button {
    font-family: 'Source Sans 3', sans-serif;
}
h1, h2, h3, .judul, .label-besar { font-family: 'Source Serif 4', Georgia, serif !important; letter-spacing: -0.01em; }
#MainMenu, footer, [data-testid="stToolbar"], .stDeployButton { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.4rem; max-width: 1120px; }

.kepala { border-bottom: 1px solid #D9D3C4; padding-bottom: 1.1rem; margin-bottom: 1.4rem; }
.kepala .kecil { font-size: .78rem; letter-spacing: .12em; text-transform: uppercase; color: #6F7A74; margin-bottom: .35rem; }
.kepala h1 { font-size: 2.05rem; line-height: 1.2; margin: 0; color: #1E2A26; font-weight: 600; }
.kepala p { color: #55625C; margin: .55rem 0 0 0; max-width: 46rem; }

.stTabs [data-baseweb="tab-list"] { gap: 1.6rem; border-bottom: 1px solid #D9D3C4; }
.stTabs [data-baseweb="tab"] { padding: .5rem 0; height: auto; background: transparent; }
.stTabs [aria-selected="true"] { color: #1F5C4D; font-weight: 600; }

.stTextArea textarea { background: #FFFDF8; border: 1px solid #D2CBB8; border-radius: 6px; font-size: 1.02rem; }
.stTextArea textarea:focus { border-color: #1F5C4D; box-shadow: 0 0 0 1px #1F5C4D; }
.stButton > button, .stDownloadButton > button { border-radius: 6px; border: 1px solid #C9C2AE; font-weight: 500; }
.stButton > button[kind="primary"] { background: #1F5C4D; border-color: #1F5C4D; color: #fff; }
.stButton > button[kind="primary"]:hover { background: #17463B; border-color: #17463B; }

.hasil { background: #FFFDF8; border: 1px solid #DDD6C5; border-left-width: 5px; border-radius: 6px; padding: 1.1rem 1.3rem; }
.hasil .ket { font-size: .78rem; letter-spacing: .1em; text-transform: uppercase; color: #6F7A74; }
.hasil .label-besar { font-size: 2.1rem; font-weight: 600; line-height: 1.15; margin: .15rem 0 .2rem 0; }
.hasil .yakin { color: #55625C; font-size: .93rem; }
.skor { margin-top: 1rem; }
.skor .baris { display: flex; align-items: center; gap: .7rem; margin: .32rem 0; font-size: .92rem; }
.skor .nama { width: 4.2rem; color: #3B4742; }
.skor .rel { flex: 1; height: 8px; background: #EAE5D8; border-radius: 4px; overflow: hidden; }
.skor .isi { height: 100%; border-radius: 4px; }
.skor .nilai { width: 3.4rem; text-align: right; color: #6F7A74; font-variant-numeric: tabular-nums; }
.catatan { font-size: .82rem; color: #7A857F; margin-top: .6rem; }
.chip { display: inline-block; padding: .12rem .6rem; margin: .15rem .25rem .15rem 0; border-radius: 999px;
        background: #EDE8DA; color: #2B3631; font-size: .88rem; }
.kartu { background: #FFFDF8; border: 1px solid #DDD6C5; border-radius: 6px; padding: .9rem 1.1rem; }
.kartu .angka { font-family: 'Source Serif 4', serif; font-size: 1.7rem; font-weight: 600; color: #1F5C4D; line-height: 1.1; }
.kartu .ket2 { font-size: .85rem; color: #6F7A74; margin-top: .2rem; }
[data-testid="stSidebar"] { background: #EDE8DC; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Preprocessing: sama persis dengan fungsi preprocess() di notebook
# ---------------------------------------------------------------------------
class Preprocessor:
    def __init__(self, stop_words, kamus_slang):
        self.stop_words = stop_words
        self.kamus_slang = kamus_slang
        kamus_dasar = StemmerFactory().get_words() + KATA_SERAPAN
        self.stemmer = Stemmer(ArrayDictionary(kamus_dasar))
        self._cache = {}

    def stem(self, kata):
        if kata not in self._cache:
            self._cache[kata] = self.stemmer.stem(kata)
        return self._cache[kata]

    @staticmethod
    def cleaning(text):
        text = re.sub(r"http\S+|www\S+", " ", str(text))
        text = re.sub(r"@\w+", " ", text)
        text = re.sub(r"[^a-zA-Z\s]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def normalisasi(self, tokens):
        hasil = []
        for k in tokens:
            k = re.sub(r"(.)\1{2,}", r"\1", k)
            hasil.append(self.kamus_slang.get(k, k))
        return hasil

    def tahapan(self, text):
        bersih = self.cleaning(text)
        token = bersih.lower().split()
        norm = self.normalisasi(token)
        tanpa_stop = [k for k in norm if k not in self.stop_words]
        stem = [self.stem(k) for k in tanpa_stop]
        return {
            "Cleaning": bersih,
            "Case folding + tokenizing": token,
            "Normalisasi kata": norm,
            "Stopword removal": tanpa_stop,
            "Stemming": stem,
            "hasil": " ".join(stem),
        }

    def __call__(self, text):
        return self.tahapan(text)["hasil"]


@st.cache_resource(show_spinner="Memuat model...")
def muat_artefak():
    perlu = ["model_terbaik.pkl", "stopwords.pkl", "kamus_slang.pkl"]
    hilang = [f for f in perlu if not (BASE / f).exists()]
    if hilang:
        return None, None, hilang
    model = joblib.load(BASE / "model_terbaik.pkl")
    pre = Preprocessor(joblib.load(BASE / "stopwords.pkl"), joblib.load(BASE / "kamus_slang.pkl"))
    return model, pre, []


model, pre, hilang = muat_artefak()
if hilang:
    st.error(
        "File model belum ditemukan di folder aplikasi: **" + ", ".join(hilang) + "**. "
        "File ini dihasilkan sel terakhir notebook. Letakkan di folder yang sama dengan `app.py`, lalu muat ulang halaman."
    )
    st.stop()

svm = model.named_steps["svm"]
tfidf = model.named_steps["tfidf"]
KELAS = list(svm.classes_)


# ---------------------------------------------------------------------------
# Fungsi bantu prediksi
# ---------------------------------------------------------------------------
def prediksi(teks_bersih_list):
    """Kembalikan (label, skor) untuk daftar teks yang sudah dipreprocess."""
    skor = model.decision_function(teks_bersih_list)  # jarak ke batas keputusan tiap kelas
    label = np.array(KELAS)[skor.argmax(axis=1)]
    return label, skor


def tingkat_yakin(skor_baris):
    urut = np.sort(skor_baris)[::-1]
    selisih = urut[0] - urut[1]
    if selisih >= 1.0:
        return "tinggi"
    if selisih >= 0.4:
        return "sedang"
    return "rendah"


def kata_pendorong(teks_bersih, idx_kelas, n=6):
    """Kata/frasa yang paling mendorong prediksi ke kelas terpilih (bobot TF-IDF x koefisien SVM)."""
    x = tfidf.transform([teks_bersih])
    if x.nnz == 0:
        return []
    kontribusi = x.data * svm.coef_[idx_kelas][x.indices]
    nama = tfidf.get_feature_names_out()[x.indices]
    urut = np.argsort(kontribusi)[::-1]
    return [nama[i] for i in urut[:n] if kontribusi[i] > 0]


def set_contoh(teks):
    st.session_state["teks_ulasan"] = teks
    st.session_state["teks_dianalisis"] = teks


def hapus():
    st.session_state["teks_ulasan"] = ""
    st.session_state["teks_dianalisis"] = ""


st.session_state.setdefault("teks_ulasan", "")
st.session_state.setdefault("teks_dianalisis", "")

# ---------------------------------------------------------------------------
# Kepala halaman + sidebar
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="kepala">
  <div class="kecil">Text Mining &middot; Analisis Sentimen</div>
  <h1>Analisis Sentimen Ulasan E-Commerce Bahasa Indonesia</h1>
  <p>Tulis atau tempel ulasan pembeli, lalu model Support Vector Machine akan menggolongkannya
  menjadi sentimen positif, netral, atau negatif.</p>
</div>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Tentang model")
    st.markdown(
        f"""
- **Algoritma:** Support Vector Machine (linear)
- **Fitur:** TF-IDF, {INFO['ngram']}
- **Label:** positif, netral, negatif
- **Data:** ulasan e-commerce berbahasa Indonesia
  ({rb(INFO['data_mentah'])} komentar mentah)
"""
    )
    st.caption("Sumber data: Hugging Face, AIbnuHibban/e-commerce-sentiment-bahasa-indonesia")
    st.divider()
    st.caption("UAS Text Mining · Kelompok 5")

tab1, tab2, tab3 = st.tabs(["Satu ulasan", "Banyak ulasan", "Rincian model"])

# ---------------------------------------------------------------------------
# Tab 1: satu ulasan
# ---------------------------------------------------------------------------
with tab1:
    kiri, kanan = st.columns([1.15, 1], gap="large")

    with kiri:
        st.markdown("##### Ulasan")
        st.text_area(
            "Ulasan", key="teks_ulasan", height=170, label_visibility="collapsed",
            placeholder="Contoh: Barangnya bagus, pengiriman cepat, penjual ramah.",
        )
        b1, b2 = st.columns([1.5, 1])
        if b1.button("Analisis sentimen", type="primary", use_container_width=True):
            st.session_state["teks_dianalisis"] = st.session_state["teks_ulasan"]
        b2.button("Kosongkan", on_click=hapus, use_container_width=True)

        st.markdown("<div style='height:.4rem'></div>", unsafe_allow_html=True)
        st.caption("Coba contoh:")
        for i, c in enumerate(CONTOH):
            st.button(c, key=f"contoh{i}", on_click=set_contoh, args=(c,), use_container_width=True)

    with kanan:
        st.markdown("##### Hasil")
        teks = st.session_state["teks_dianalisis"].strip()
        if not teks:
            st.markdown(
                "<div class='kartu' style='color:#6F7A74'>Hasil akan muncul di sini setelah ulasan dianalisis.</div>",
                unsafe_allow_html=True,
            )
        else:
            tahap = pre.tahapan(teks)
            bersih = tahap["hasil"]
            if not bersih:
                st.warning(
                    "Setelah dibersihkan, ulasan ini tidak menyisakan kata yang bisa dianalisis "
                    "(misalnya hanya berisi angka, simbol, atau kata umum). Coba tulis ulasan yang lebih lengkap."
                )
            else:
                label, skor = prediksi([bersih])
                label, skor = label[0], skor[0]
                idx = KELAS.index(label)
                warna = WARNA[label]
                baris = ""
                for k in URUTAN:
                    s = float(skor[KELAS.index(k)])
                    lebar = 100 / (1 + np.exp(-2 * s))  # hanya untuk tampilan bar, bukan probabilitas
                    baris += (
                        f"<div class='baris'><span class='nama'>{NAMA[k]}</span>"
                        f"<span class='rel'><span class='isi' style='display:block;width:{lebar:.0f}%;background:{WARNA[k]}'></span></span>"
                        f"<span class='nilai'>{s:+.2f}</span></div>"
                    )
                st.markdown(
                    f"""
<div class="hasil" style="border-left-color:{warna}">
  <div class="ket">Sentimen terdeteksi</div>
  <div class="label-besar" style="color:{warna}">{NAMA[label]}</div>
  <div class="yakin">Tingkat keyakinan model: {tingkat_yakin(skor)}</div>
  <div class="skor">{baris}</div>
  <div class="catatan">Angka di kanan adalah skor SVM (jarak ke batas keputusan tiap kelas), bukan persentase.
  Kelas dengan skor tertinggi yang dipilih.</div>
</div>
""",
                    unsafe_allow_html=True,
                )
                kata = kata_pendorong(bersih, idx)
                if kata:
                    st.markdown("<div style='height:.7rem'></div>", unsafe_allow_html=True)
                    st.caption("Kata/frasa yang paling mendorong hasil ini")
                    st.markdown("".join(f"<span class='chip'>{html.escape(k)}</span>" for k in kata), unsafe_allow_html=True)

            with st.expander("Lihat tahap preprocessing"):
                for nama, isi in tahap.items():
                    if nama == "hasil":
                        continue
                    tampil = isi if isinstance(isi, str) else " | ".join(isi)
                    st.markdown(f"**{nama}**  \n`{tampil if tampil else '(kosong)'}`")
                st.caption("Teks yang masuk ke model: " + (tahap["hasil"] or "(kosong)"))

# ---------------------------------------------------------------------------
# Tab 2: banyak ulasan
# ---------------------------------------------------------------------------
with tab2:
    st.markdown("##### Analisis banyak ulasan sekaligus")
    st.write("Unggah file berisi kolom ulasan (CSV, Excel, atau JSON). Setiap baris akan dianalisis dan hasilnya bisa diunduh.")
    berkas = st.file_uploader("Berkas ulasan", type=["csv", "xlsx", "json"], label_visibility="collapsed")

    if berkas is not None:
        try:
            nama_file = berkas.name.lower()
            if nama_file.endswith(".csv"):
                df_in = pd.read_csv(berkas)
            elif nama_file.endswith(".xlsx"):
                df_in = pd.read_excel(berkas)
            else:
                df_in = pd.read_json(berkas)
        except Exception as e:
            st.error(f"File tidak bisa dibaca: {e}")
            df_in = None

        if df_in is not None and len(df_in):
            kolom_teks = [c for c in df_in.columns if df_in[c].dtype == object or str(df_in[c].dtype).startswith("str")]
            if not kolom_teks:
                st.error("Tidak ada kolom teks pada file ini.")
            else:
                awal = kolom_teks.index("comment") if "comment" in kolom_teks else 0
                kolom = st.selectbox("Kolom yang berisi ulasan", kolom_teks, index=awal)
                if len(df_in) > 20000:
                    st.warning("File lebih dari 20.000 baris, hanya 20.000 baris pertama yang dianalisis.")
                    df_in = df_in.head(20000)

                if st.button("Jalankan analisis", type="primary"):
                    ulasan = df_in[kolom].fillna("").astype(str).tolist()
                    bar = st.progress(0.0, text="Memproses ulasan...")
                    bersih = []
                    for i, u in enumerate(ulasan):
                        bersih.append(pre(u))
                        if i % 100 == 0:
                            bar.progress(i / len(ulasan), text="Memproses ulasan...")
                    bar.empty()

                    label = np.array(["tidak bisa dianalisis"] * len(ulasan), dtype=object)
                    yakin = np.array(["-"] * len(ulasan), dtype=object)
                    ada = [i for i, t in enumerate(bersih) if t]
                    if ada:
                        lab, sk = prediksi([bersih[i] for i in ada])
                        for j, i in enumerate(ada):
                            label[i] = lab[j]
                            yakin[i] = tingkat_yakin(sk[j])
                    st.session_state["hasil_massal"] = pd.DataFrame(
                        {"ulasan": ulasan, "teks_diproses": bersih, "sentimen": label, "keyakinan": yakin}
                    )

    hasil = st.session_state.get("hasil_massal")
    if hasil is not None:
        st.divider()
        valid = hasil[hasil["sentimen"].isin(URUTAN)]
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(f"<div class='kartu'><div class='angka'>{rb(len(hasil))}</div><div class='ket2'>ulasan dianalisis</div></div>", unsafe_allow_html=True)
        for kol, k in zip((c2, c3, c4), URUTAN):
            n = int((valid["sentimen"] == k).sum())
            pct = 100 * n / max(len(valid), 1)
            kol.markdown(
                f"<div class='kartu'><div class='angka' style='color:{WARNA[k]}'>{pct:.1f}%</div>"
                f"<div class='ket2'>{NAMA[k]} ({rb(n)})</div></div>",
                unsafe_allow_html=True,
            )
        if len(valid) < len(hasil):
            st.caption(f"{len(hasil) - len(valid)} ulasan tidak bisa dianalisis karena kosong setelah dibersihkan.")

        hitung = valid["sentimen"].value_counts().reindex(URUTAN).fillna(0).reset_index()
        hitung.columns = ["sentimen", "jumlah"]
        hitung["nama"] = hitung["sentimen"].map(NAMA)
        grafik = (
            alt.Chart(hitung)
            .mark_bar(size=46, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("nama:N", sort=[NAMA[k] for k in URUTAN], title=None, axis=alt.Axis(labelAngle=0, labelFontSize=13)),
                y=alt.Y("jumlah:Q", title="Jumlah ulasan"),
                color=alt.Color("sentimen:N", scale=alt.Scale(domain=URUTAN, range=[WARNA[k] for k in URUTAN]), legend=None),
                tooltip=["nama", "jumlah"],
            )
            .properties(height=260)
            .configure_view(strokeWidth=0)
            .configure_axis(grid=True, gridColor="#E6E0D0", domain=False, tickSize=0)
        )
        st.altair_chart(grafik, use_container_width=True)

        saring = st.multiselect("Tampilkan sentimen", URUTAN, default=URUTAN, format_func=lambda k: NAMA[k])
        st.dataframe(hasil[hasil["sentimen"].isin(saring) | (hasil["sentimen"] == "tidak bisa dianalisis")],
                     use_container_width=True, height=320, hide_index=True)
        st.download_button(
            "Unduh hasil (CSV)",
            hasil.to_csv(index=False).encode("utf-8-sig"),
            file_name="hasil_analisis_sentimen.csv",
            mime="text/csv",
        )

# ---------------------------------------------------------------------------
# Tab 3: rincian model
# ---------------------------------------------------------------------------
with tab3:
    st.markdown("##### Rincian model")
    a, b, c, d = st.columns(4)
    for kol, angka, ket in [
        (a, f"{INFO['akurasi_uji']:.2f}%", "akurasi pada data uji"),
        (b, f"{INFO['f1_cv']:.2f}%", "macro F1 (cross validation)"),
        (c, rb(INFO['data_latih']), "data latih"),
        (d, rb(INFO['data_uji']), "data uji"),
    ]:
        kol.markdown(f"<div class='kartu'><div class='angka'>{angka}</div><div class='ket2'>{ket}</div></div>", unsafe_allow_html=True)

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    st.markdown("**Alur pemrosesan**")
    st.markdown(
        """
1. **Preprocessing:** pembersihan teks, huruf kecil, pemecahan kata, normalisasi kata gaul, penghapusan stopword (kata negasi dipertahankan), dan stemming dengan Sastrawi.
2. **Ekstraksi fitur:** TF-IDF dengan kata tunggal dan pasangan dua kata, supaya frasa seperti "tidak bagus" ikut dihitung.
3. **Klasifikasi:** Support Vector Machine kernel linear, satu pemisah per kelas (one-vs-rest).
4. **Penyeimbangan data:** kelas netral diperbanyak dengan *random oversampling*, hanya pada data latih.
"""
    )
    st.markdown("**Keterbatasan**")
    st.markdown(
        f"""
- Model hanya mengenali kata yang pernah muncul pada data latih ({rb(len(tfidf.vocabulary_))} fitur), jadi bahasa gaul baru bisa terbaca keliru.
- Sarkasme dan kalimat bernada campuran masih menjadi bagian tersulit; hasilnya sebaiknya dibaca sebagai bantuan, bukan keputusan akhir.
- Data latih berasal dari satu dataset, sehingga gaya ulasan di platform lain bisa memberi hasil yang berbeda.
"""
    )
    st.caption(
        f"Pengaturan terbaik hasil tuning: C = {INFO['param_c']}, n-gram {INFO['ngram']}. "
        f"Data mentah {rb(INFO['data_mentah'])} komentar; {rb(INFO['data_model'])} data unik dipakai setelah duplikat dan konflik label dibuang."
    )
