import streamlit as st
import pandas as pd
from Preprocessing import upload_file, run_preprocessing
from Evaluasi import pilih_model, klasifikasi, hasil_evaluasi

# === Streamlit App ===
st.title("📥 Upload dan Analisis File Tweet")
st.markdown("Silakan upload file CSV yang berisi tweet")

# --- Upload File ---
df = upload_file()

# --- Preprocessing ---
if st.button("🔄 Preprocessing Data"):
    run_preprocessing()

if "df_preprocessed" in st.session_state:
    st.write("✅ Hasil Preprocessing:")
    st.dataframe(st.session_state.df_preprocessed[['no_stopwords', 'sentiment']])
else:
    empty_pre = pd.DataFrame({"no_stopwords": [], "sentiment": []})
    st.dataframe(empty_pre)

# --- Pilih Model ---
model_choice = pilih_model()

# --- Klasifikasi ---
st.markdown("---")
st.subheader("📊 Hasil Klasifikasi")
klasifikasi(model_choice)

# --- Evaluasi ---
st.markdown("---")
st.subheader("📈 Evaluasi Hasil Model")
hasil_evaluasi()

#cd D:\A_SKRIPSI_CODING\projek_skripsi
#streamlit run app.py