#Import Data
import pandas as pd
import numpy as np
import re

from nltk.corpus import stopwords
import nltk
from nltk.tokenize import word_tokenize

# pip install Sastrawi
# pip install xgboost
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import seaborn as sns
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
import requests
import csv
from io import StringIO


#Load Dataset
data = pd.read_csv('C:/Users/hp/Downloads/pinjol.csv')
df = pd.DataFrame(data[['tweet']])

df.drop_duplicates(subset="tweet", keep='first', inplace=True)#Menghapus duplikat data

from flask import Flask
app = Flask(__name__)
# Preprocessing Data
#Cleaning
def remove_emoji(text):
    if text is not None and isinstance(text, str):
        emoji_pattern = re.compile("["
            u"\U0001F600-\U0001F64F"  # emoticons
            u"\U0001F300-\U0001F5FF"  # symbols & pictographs
            u"\U0001F680-\U0001F6FF"  # transport & map symbols
            u"\U0001F700-\U0001F77F"  # alchemical symbols
            u"\U0001F780-\U0001F7FF"  # Geometric Shapes Extended
            u"\U0001F800-\U0001F8FF"  # Supplemental Arrows-C
            u"\U0001F900-\U0001F9FF"  # Supplemental Symbols and Pictographs
            u"\U0001FA00-\U0001FA6F"  # Chess Symbols
            u"\U0001FA70-\U0001FAFF"  # Symbols and Pictographs Extended-A
            u"\U00002702-\U000027B0"  # Additional emoticons
            u"\U000024C2-\U0001F251"  # flags
            "]+", flags=re.UNICODE)
        return emoji_pattern.sub(r'', text)
    else:
        return text

def remove_symbols(text):
    return re.sub(r'[^a-zA-Z0-9\s]', '', text) if isinstance(text, str) else text

def remove_numbers(text):
    return re.sub(r'\d', '', text) if isinstance(text, str) else text

def remove_username(text):
    return re.sub(r"@[^\s]+", '', text)

def remove_links(text):
    return re.sub(r"http\S+|www\S+|https\S+", '', text, flags=re.MULTILINE) if isinstance(text, str) else text


if 'tweet' in df.columns:
    df['cleaning'] = df['tweet']
    df['cleaning'] = df['cleaning'].apply(remove_username)
    df['cleaning'] = df['cleaning'].apply(remove_emoji)
    df['cleaning'] = df['cleaning'].apply(remove_symbols)
    df['cleaning'] = df['cleaning'].apply(remove_numbers)
    df['cleaning'] = df['cleaning'].apply(remove_links)
else:
    raise ValueError("Kolom 'tweet' tidak ditemukan dalam DataFrame")


#Case Folding
def case_folding(text):
    return text.lower()
    return text

df['case_folding'] = df['cleaning'].apply(case_folding)

#Normalisasi
slangwords = {"@": "di", "abis": "habis", "wtb": "beli", "masi": "masih", "wts": "jual", "wtt": "tukar", "bgt": "banget", "maks": "maksimal", "abis": "habis", "masi": "masih","bgt": "banget", "wkwk": "(tertawa)", "ga": "tidak", "gak": "tidak", "gua": "saya", "lo": "kamu", "pengen": "ingin", "btw": "ngomong-ngomong", "skrg": "sekarang", "dmn": "di mana", "napa": "kenapa", "bro": "saudara", "cuy": "teman", "ntaps": "mantap", "org": "orang", "dgn": "dengan", "brg": "barang", "sis": "saudari", "gan": "saudara", "tp": "tetapi", "gpp": "tidak apa-apa", "gw": "saya", "krn": "karena", "udh": "sudah", "brb": "segera kembali", "tdr": "tidur", "idk": "tidak tahu", "otw": "sedang di jalan", "kpn": "kapan"}

def fix_slangwords(text):
    words = text.split()
    fixed_words = []

    for word in words:
        if word.lower() in slangwords:
            fixed_words.append(slangwords[word.lower()])
        else:
            fixed_words.append(word)

    fixed_text = ' '.join(fixed_words)
    return fixed_text

df['normalisasi'] = df['case_folding']. apply(fix_slangwords)

#Tokenizing
def tokenizingText(text):
    text = word_tokenize(text)
    return text

df['tokenize'] = df['normalisasi'].apply(tokenizingText)


#Stopword Removal
nltk.download('stopwords')

stop_words = stopwords.words('indonesian')

def remove_stopwords(text):
    return [word for word in text if word not in stop_words]
df['stopword removal'] = df['tokenize'].apply(lambda x: remove_stopwords(x))

#Stemming
def stemmingText(text):
    # Jika input berupa list, gabungkan dulu jadi string
    if isinstance(text, list):
        text = ' '.join(text)

    # Buat stemmer
    factory = StemmerFactory()
    stemmer = factory.create_stemmer()

    # Split dan stem
    words = text.split()
    stemmed_words = [stemmer.stem(word) for word in words]

    return ' '.join(stemmed_words)

df['stemming'] = df['stopword removal'].apply(stemmingText)
df.head()

#Leballing Data
lexicon_positive = dict()# Membaca data kamus kata-kata positif dari GitHub

response = requests.get('https://raw.githubusercontent.com/angelmetanosaa/dataset/main/lexicon_positive.csv')# Mengirim permintaan HTTP untuk mendapatkan file CSV dari GitHub

if response.status_code == 200:
    reader = csv.reader(StringIO(response.text), delimiter=',')# Membaca teks respons sebagai file CSV menggunakan pembaca CSV dengan pemisah koma

    for row in reader:# Mengulangi setiap baris dalam file CSV
        lexicon_positive[row[0]] = int(row[1])        # Menambahkan kata-kata positif dan skornya ke dalam kamus lexicon_positive
else:
    print("Failed to fetch positive lexicon data")

lexicon_negative = dict()# Membaca data kamus kata-kata negatif dari GitHub

response = requests.get('https://raw.githubusercontent.com/angelmetanosaa/dataset/main/lexicon_negative.csv')# Mengirim permintaan HTTP untuk mendapatkan file CSV dari GitHub

if response.status_code == 200:
    reader = csv.reader(StringIO(response.text), delimiter=',')# Membaca teks respons sebagai file CSV menggunakan pembaca CSV dengan pemisah koma

    for row in reader:# Mengulangi setiap baris dalam file CSV
        lexicon_negative[row[0]] = int(row[1])# Menambahkan kata-kata negatif dan skornya dalam kamus lexicon_negative
else:
    print("Failed to fetch negative lexicon data")


def sentiment_analysis_lexicon_indonesia(text):# Fungsi untuk menentukan polaritas sentimen dari tweet

    score = 0# Inisialisasi skor sentimen ke 0

    for word in text:# Mengulangi setiap kata dalam teks

        if (word in lexicon_positive):# Jika kata ada dalam kamus positif, tambahkan skornya ke skor sentimen
            score = score + lexicon_positive[word]

    for word in text:# Mengulangi setiap kata dalam teks (sekali lagi)

        if (word in lexicon_negative):
            score = score + lexicon_negative[word]# Jika kata ada dalam kamus negatif, kurangkan skornya dari skor sentimen

    polarity=''# Inisialisasi variabel polaritas

    if (score > 0):
        polarity = 'positive'# Jika skor sentimen lebih besar atau sama dengan 0, maka polaritas adalah positif
    elif (score < 0):
        polarity = 'negative'# Jika skor sentimen kurang dari 0, maka polaritas adalah negatif
    else:
        polarity = 'neutral'# Ini adalah bagian yang bisa digunakan untuk menentukan polaritas netral jika diperlukan

    return score, polarity# Mengembalikan skor sentimen dan polaritas teks

results = df['stopword removal'].apply(sentiment_analysis_lexicon_indonesia)
results = list(zip(*results))
df['polarity_score'] = results[0]
df['polarity'] = results[1]
print(df['polarity'].value_counts())


#Spliting Data
X = df['cleaning']  # data fitur (teks sudah dibersihkan)
y = df['polarity']  # label

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size: {len(X_train)}")
print(f"Test size: {len(X_test)}")

#Metode TF-IDF
tfidf = TfidfVectorizer() # Inisialisasi vektorisasi TF-IDF
tfidf_train = tfidf.fit_transform(X_train)# Fit dan transform data training
tfidf_test = tfidf.transform(X_test)# Transform data testing menggunakan TF-IDF yang sama

# (Opsional) ubah ke array jika diperlukan
# tfidf_train_array = tfidf_train.toarray()
# tfidf_test_array = tfidf_test.toarray()

#MODEL ALGORITMA
#XGBoost
label_encoder = LabelEncoder()# Inisialisasi encoder dan fit-transform label
y_train_encoded = label_encoder.fit_transform(y_train)
y_test_encoded = label_encoder.transform(y_test)

xgb_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb_model.fit(tfidf_train, y_train_encoded)# Latih model pada label yang sudah di-encode
y_pred_encoded = xgb_model.predict(tfidf_test) # Prediksi dan kembalikan ke label asli
y_pred = label_encoder.inverse_transform(y_pred_encoded)

print("XGBoost Classification Report:")# Evaluasi
print(classification_report(y_test, y_pred))

plt.figure(figsize=(8, 6))# Visualisasi Confusion Matrix
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - XGBoost")

#RANDOM FOREST

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)# Inisialisasi model Random Forest
rf_model.fit(tfidf_train, y_train_encoded)  # Latih model dengan data training
y_pred_encoded = rf_model.predict(tfidf_test)# Prediksi data test
y_pred = label_encoder.inverse_transform(y_pred_encoded) # Jika kamu memakai LabelEncoder seperti sebelumnya:

print("Random Forest Classification Report:")# Evaluasi
print(classification_report(y_test, y_pred))
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

conf_matrix = confusion_matrix(y_test, y_pred)# Confusion matrix

plt.figure(figsize=(8, 6))# Visualisasi confusion matrix
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - Random Forest")
plt.show ()

# Route utama untuk menangani form upload CSV
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST' and 'file' in request.files:  # Jika form menerima file CSV dari user
        file = request.files['file']  # Mengambil file yang diupload
        df = pd.read_csv(file)  # Membaca file CSV dan mengubahnya menjadi DataFrame

        # Memastikan file CSV memiliki kolom 'tweet'
        if 'tweet' not in df.columns:
            return render_template('index.html', error="CSV harus memiliki kolom 'tweet'.")

        # Melakukan preprocessing pada setiap tweet di kolom 'tweet'
        df['cleaned_tweet'] = df['tweet'].apply(preprocess_text)

        # Melakukan analisis sentimen pada teks yang sudah dibersihkan
        df['sentiment'] = df['cleaned_tweet'].apply(lambda x: predict_sentiment(x))

        # Menghitung persentase setiap sentimen untuk membuat pie chart
        sentiment_counts = df['sentiment'].value_counts(normalize=True) * 100
        pie_chart_data = [
            sentiment_counts.get('positif', 0),  # Persentase tweet positif
            sentiment_counts.get('negatif', 0),  # Persentase tweet negatif
            sentiment_counts.get('netral', 0)    # Persentase tweet netral
        ]

        # Membuat rangkuman hasil analisis sentimen
        summary = f"Dari {len(df)} tweet, {sentiment_counts.get('positif', 0):.2f}% adalah positif, {sentiment_counts.get('negatif', 0):.2f}% negatif, dan {sentiment_counts.get('netral', 0):.2f}% netral."

        # Menampilkan hasil di halaman web dengan data sentimen dan pie chart
        return render_template('index.html', results=df.to_dict(orient='records'),
                               pie_chart_data=pie_chart_data, summary=summary)

    # Jika belum ada data yang diupload, set pie_chart_data ke [0, 0, 0] untuk tampilan awal
    pie_chart_data = [0, 0, 0]
    return render_template('index.html', pie_chart_data=pie_chart_data)

# Menjalankan aplikasi Flask
if __name__ == '__main__':
    app.run(debug=True)  # Menjalankan aplikasi dalam mode debug




