import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Retur Pesanan", layout="wide")

folder = Path(__file__).parent


@st.cache_resource
def load_model():
    return joblib.load(folder / "model_retur.pkl")


model = load_model()

with open(folder / "info_fitur.json") as f:
    info = json.load(f)

label = {
    "support_contact_count": "Jumlah kontak ke CS",
    "survey_satisfaction_score": "Skor survei kepuasan (1-10)",
    "customer_rating": "Rating dari pelanggan (1-5)",
    "preferred_contact_channel": "Saluran kontak favorit",
    "order_amount_hike_pct": "Kenaikan nilai pesanan (%)",
    "order_priority": "Prioritas pesanan",
    "product_category": "Kategori produk",
    "payment_method": "Metode pembayaran",
}

# pilihan untuk kolom kategori (prioritas diurutkan dari rendah ke tinggi)
pilihan = dict(info["kategori"])
pilihan["order_priority"] = ["Low", "Normal", "High", "Urgent"]

# kolom kategori yang ditampilkan sebagai tombol pilihan
pakai_tombol = ["preferred_contact_channel", "product_category", "payment_method"]

# langkah geser untuk kolom angka
langkah = {
    "support_contact_count": 1,
    "survey_satisfaction_score": 0.5,
    "customer_rating": 1,
    "order_amount_hike_pct": 0.5,
}

# hanya 8 fitur paling berpengaruh yang ditanyakan,
# kolom lain dibiarkan kosong dan diisi otomatis oleh imputer di pipeline
bagian = {
    "Pelanggan": ["support_contact_count", "survey_satisfaction_score",
                  "customer_rating", "preferred_contact_channel"],
    "Pesanan": ["order_amount_hike_pct", "order_priority",
                "product_category", "payment_method"],
}

# sidebar
st.sidebar.header("Tentang Model")
st.sidebar.write("Model yang dipakai adalah Random Forest hasil tuning, "
                 "dengan preprocessing dan SMOTE di dalam pipeline.")
st.sidebar.write("Hasil pada data uji:")
st.sidebar.table(pd.DataFrame({"Nilai": [0.851, 0.706, 0.691, 0.698]},
                              index=["Accuracy", "Precision", "Recall", "F1-Score"]))
st.sidebar.caption("Form hanya menanyakan 8 data yang paling berpengaruh. "
                   "Data lainnya diisi otomatis dengan nilai yang paling umum.")

st.title("Prediksi Pengajuan Retur Pesanan")
st.caption("Atur data pesanan di bawah, lalu klik Prediksi.")

data = {}
with st.form("form_input", border=False):
    kolom_layar = st.columns(2)
    for kolom_ui, (judul, daftar) in zip(kolom_layar, bagian.items()):
        with kolom_ui:
            with st.container(border=True):
                st.subheader(judul)
                for kolom in daftar:
                    if kolom in langkah:
                        tipe = type(langkah[kolom])
                        bawah, tengah, atas = info["angka"][kolom]
                        tengah = round(tengah / langkah[kolom]) * langkah[kolom]
                        bawah, tengah, atas = tipe(bawah), tipe(tengah), tipe(atas)
                        data[kolom] = st.slider(label[kolom], bawah, atas, tengah,
                                                step=langkah[kolom], key=kolom)
                    elif kolom in pakai_tombol:
                        data[kolom] = st.pills(label[kolom], pilihan[kolom],
                                               default=pilihan[kolom][0], key=kolom)
                    else:
                        data[kolom] = st.select_slider(label[kolom], pilihan[kolom], key=kolom)

    tombol = st.form_submit_button("Prediksi", type="primary", use_container_width=True)

kosong = [label[k] for k, v in data.items() if v is None]

if tombol and kosong:
    st.info("Pilih dulu: " + ", ".join(kosong))
elif tombol:
    df_input = pd.DataFrame([data]).reindex(columns=info["kolom"])
    peluang = model.predict_proba(df_input)[0][1]
    hasil = model.predict(df_input)[0]

    with st.container(border=True):
        kiri, kanan = st.columns([2, 1])
        with kiri:
            st.subheader("Hasil Prediksi")
            if hasil == 1:
                st.markdown("### Pesanan ini :orange[berisiko diretur]")
                st.write("Sebaiknya pelanggan dihubungi lebih awal untuk mencegah retur.")
            else:
                st.markdown("### Pesanan ini :blue[kemungkinan tidak diretur]")
                st.write("Tidak ada tanda risiko retur yang tinggi.")
        with kanan:
            st.metric("Peluang Retur", f"{peluang * 100:.1f}%")
            st.progress(float(peluang))

# feature importance
st.divider()
st.subheader("Faktor yang Paling Memengaruhi Retur")

nama_fitur = model.named_steps["columntransformer"].get_feature_names_out()
nama_fitur = [n.split("__")[1] for n in nama_fitur]
importance = pd.Series(model.named_steps["randomforestclassifier"].feature_importances_,
                       index=nama_fitur).sort_values(ascending=False).head(10)

st.bar_chart(importance, horizontal=True, sort=False, color="#1E88E5")
st.caption("Semakin sering pelanggan menghubungi CS dan semakin rendah skor kepuasannya, "
           "semakin besar peluang pesanan diretur.")
