import pandas as pd
import re, string, csv, requests
import nltk
from io import StringIO
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import streamlit as st

nltk.download('stopwords')
nltk.download('punkt')

# === Upload File ===
def upload_file():
    uploaded_file = st.file_uploader("Upload file CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
        except:
            text = uploaded_file.read().decode("utf-8")
            df = pd.DataFrame({'tweet': text.splitlines()})

        st.session_state.df = df.copy()
        st.write("✅ File berhasil dibaca. Berikut preview-nya:")
        st.dataframe(df)
        return df
    else:
        empty_preview = pd.DataFrame({"tweet": []})
        st.dataframe(empty_preview)
        return None

# === Slangwords, Stopwords, Stemmer ===
slangwords = {
    "@": "di", "abis": "habis", "wtb": "beli", "masi": "masih", "wts": "jual", "wtt": "tukar",
    "bgt": "banget", "maks": "maksimal", "wkwk": "(tertawa)", "ga": "tidak", "gak": "tidak",
    "gua": "saya", "lo": "kamu", "pengen": "ingin", "btw": "ngomong-ngomong", "skrg": "sekarang",
    "dmn": "di mana", "napa": "kenapa", "bro": "saudara", "cuy": "teman", "ntaps": "mantap",
    "org": "orang", "dgn": "dengan", "brg": "barang", "sis": "saudari", "gan": "saudara",
    "tp": "tetapi", "gpp": "tidak apa-apa", "gw": "saya", "krn": "karena", "udh": "sudah",
    "brb": "segera kembali", "tdr": "tidur", "idk": "tidak tahu", "otw": "sedang di jalan", "kpn": "kapan",
    "sy": "saya", "no": "Tidak"
}
stop_words = stopwords.words('indonesian')
stemmer = StemmerFactory().create_stemmer()

# === Lexicon ===
lexicon_positive = {}
lexicon_negative = {}

# def load_lexicon():
#     pos_url = 'https://raw.githubusercontent.com/angelmetanosaa/dataset/main/lexicon_positive.csv'
#     neg_url = 'https://raw.githubusercontent.com/angelmetanosaa/dataset/main/lexicon_negative.csv'
#     for url, lexicon in [(pos_url, lexicon_positive), (neg_url, lexicon_negative)]:
#         response = requests.get(url)
#         if response.status_code == 200:
#             reader = csv.reader(StringIO(response.text), delimiter=',')
#             for row in reader:
#                 lexicon[row[0]] = int(row[1])
# load_lexicon()


lexicon_positive = {}
lexicon_negative = {}

def load_lexicon():
    pos_url = 'https://raw.githubusercontent.com/fajri91/InSet/master/positive.tsv'
    neg_url = 'https://raw.githubusercontent.com/fajri91/InSet/master/negative.tsv'
    
    for url, lexicon in [(pos_url, lexicon_positive), (neg_url, lexicon_negative)]:
        response = requests.get(url)

        if response.status_code == 200:
            reader = csv.reader(StringIO(response.text), delimiter='\t')

            # Lewati header
            next(reader, None)

            for row in reader:
                if len(row) >= 2:
                    try:
                        # Coba ubah ke int
                        lexicon[row[0]] = int(row[1])
                    except ValueError:
                        # Jika bukan angka → skip baris
                        continue

# Panggil fungsi
load_lexicon()

# === Fungsi Preprocessing ===
def remove_emoji(text):
    emoji_pattern = re.compile("["
        u"\U0001F600-\U0001F64F" 
        u"\U0001F300-\U0001F5FF" 
        u"\U0001F680-\U0001F6FF" 
        u"\U0001F700-\U0001F77F" 
        u"\U0001F780-\U0001F7FF" 
        u"\U0001F800-\U0001F8FF" 
        u"\U0001F900-\U0001F9FF" 
        u"\U0001FA00-\U0001FA6F" 
        u"\U0001FA70-\U0001FAFF" 
        u"\U00002702-\U000027B0" 
        u"\U000024C2-\U0001F251"
        "]+", flags=re.UNICODE)
    return emoji_pattern.sub(r'', text)

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"@[\w]+", '', text)
    text = remove_emoji(text)
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = re.sub(r'\d+', '', text)
    # return text.lower()
    return text

def case_folding_text(text: str):
    if not isinstance(text, str):
        return ""
    return text.lower()

def normalize_text(text):
    return ' '.join([slangwords.get(word, word) for word in text.split()])

def tokenize(text):
    return word_tokenize(text)

def remove_stopword(words):
    return [word for word in words if word not in stop_words]

# def stemming(words):
#     return [stemmer.stem(word) for word in words]

def preprocess_pipeline(text):
    cleaned = clean_text(text)
    case_folding = case_folding_text(cleaned)
    normalized = normalize_text(case_folding)
    tokenized = tokenize(normalized)
    no_stopwords = remove_stopword(tokenized)
    return no_stopwords

def labelling(text):
    words = text if isinstance(text, list) else text.split()
    score = 0
    for word in words:
        score += lexicon_positive.get(word, 0)
        score += lexicon_negative.get(word, 0)
    if score > 0:
        return 'positif'
    elif score < 0:
        return 'negatif'
    else:
        return 'netral'

# === Jalankan Preprocessing ===
def run_preprocessing():
    if "df" not in st.session_state:
        st.warning("❗ Silakan unggah file terlebih dahulu.")
        return
    
    df = st.session_state.df.copy()
    df.drop_duplicates(subset='tweet', keep='first', inplace=True)
    df['no_stopwords'] = df['tweet'].apply(preprocess_pipeline)
    df['sentiment'] = df['no_stopwords'].apply(labelling)
    df['preprocessing'] = df['no_stopwords'].apply(lambda x: " ".join(x) if isinstance(x, list) else str(x))

    # Split 80:20
    X = df['preprocessing']
    y = df['sentiment']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # TF-IDF
    tfidf = TfidfVectorizer()
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)

    # Simpan ke session_state
    st.session_state.df_preprocessed = df
    st.session_state.X_train_vec = X_train_vec
    st.session_state.X_test_vec = X_test_vec
    st.session_state.y_train = y_train
    st.session_state.y_test = y_test
    st.session_state.tfidf = tfidf
    st.session_state.X_test_index = X_test.index
