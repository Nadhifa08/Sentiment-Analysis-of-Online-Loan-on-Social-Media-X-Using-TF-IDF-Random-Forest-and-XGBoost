import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import xgboost as xgb

# === Pilih Model ===
def pilih_model():
    model_choice = st.radio("Pilih Model Klasifikasi:", ('XGBoost', 'Random Forest'))
    st.write("📌 Model yang dipilih:", model_choice)
    return model_choice

# === Training Model ===
def train_model(model_choice, X_train_vec, y_train_enc):
    if model_choice == "Random Forest":
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    else:
        model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')

    model.fit(X_train_vec, y_train_enc)
    return model

# === Testing Model ===
def test_model(model, X_test_vec, label_encoder):
    y_pred_enc = model.predict(X_test_vec)
    y_pred = label_encoder.inverse_transform(y_pred_enc)
    return y_pred

# === Tampilkan Hasil Prediksi ===
def tampilkan_hasil(y_test, y_pred, df_preprocessed):
    df_pred = pd.DataFrame({
        'Tweet': df_preprocessed.loc[y_test.index, 'tweet'],
        'Actual': y_test,
        'Predicted': y_pred
    }).sort_index()
    st.dataframe(df_pred)

# === Hitung Metrik Evaluasi ===
def hitung_metrik(y_test, y_pred, labels):
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=[f"Actual: {label}" for label in labels],
                         columns=[f"Predicted: {label}" for label in labels])
    st.dataframe(cm_df)

    report = classification_report(y_test, y_pred, output_dict=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Accuracy**")
        st.info(f"{accuracy_score(y_test, y_pred):.4f}")
        st.markdown("**Precision**")
        st.success(f"{report['weighted avg']['precision']:.4f}")
    with col2:
        st.markdown("**Recall**")
        st.warning(f"{report['weighted avg']['recall']:.4f}")
        st.markdown("**F1 Score**")
        st.error(f"{report['weighted avg']['f1-score']:.4f}")

# === Klasifikasi (wrapper) ===
def klasifikasi(model_choice):
    if st.button("Klasifikasi"):
        if not all(k in st.session_state for k in ['X_train_vec', 'X_test_vec', 'y_train', 'y_test']):
            st.error("❌ Data belum dipreprocessing.")
            return
        
        X_train_vec = st.session_state.X_train_vec
        X_test_vec = st.session_state.X_test_vec
        y_train = st.session_state.y_train
        y_test = st.session_state.y_test
        df_preprocessed = st.session_state.df_preprocessed

        le = LabelEncoder()
        y_train_enc = le.fit_transform(y_train)
        y_test_enc = le.transform(y_test)

        # --- Training ---
        model = train_model(model_choice, X_train_vec, y_train_enc)

        # --- Testing ---
        y_pred = test_model(model, X_test_vec, le)

        # --- Tampilkan hasil ---
        tampilkan_hasil(y_test, y_pred, df_preprocessed)

        # Simpan ke session_state
        st.session_state.y_pred = y_pred
        st.session_state.labels = le.classes_
    else:
        empty_df = pd.DataFrame({"Tweet": [], "Actual": [], "Predicted": []})
        st.dataframe(empty_df)

# === Evaluasi (wrapper) ===
def hasil_evaluasi():
    if 'y_test' in st.session_state and 'y_pred' in st.session_state:
        y_test = st.session_state.y_test
        y_pred = st.session_state.y_pred
        labels = st.session_state.labels

        # --- Hitung metrik ---
        hitung_metrik(y_test, y_pred, labels)

    else:
        labels = ["Positif", "Negatif", "Netral"]
        cm_empty = pd.DataFrame(0, index=[f"Actual: {l}" for l in labels],
                                columns=[f"Predicted: {l}" for l in labels])
        st.dataframe(cm_empty)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Accuracy**")
            st.info("-")
            st.markdown("**Precision**")
            st.success("-")
        with col2:
            st.markdown("**Recall**")
            st.warning("-")
            st.markdown("**F1 Score**")
            st.error("-")
