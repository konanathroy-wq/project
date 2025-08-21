import os
import sqlite3
from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

from keras.models import load_model
import pickle
from PIL import Image
from keras.preprocessing.image import img_to_array
from keras.applications.efficientnet import preprocess_input
import numpy as np

UPLOAD_FOLDER = 'static/uploads'
MODEL_PATH = 'best_model_efficientnetb4.keras'
TOKENIZER_PATH = 'tokenizer.pkl'
MAX_LENGTH_PATH = 'max_length.pkl'
DB_PATH = 'users.db'

# Make sure upload folder exists BEFORE app runs
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
    print('UPLOAD_FOLDER created (startup):', UPLOAD_FOLDER)
else:
    print('UPLOAD_FOLDER exists (startup):', UPLOAD_FOLDER)

app = Flask(__name__)
app.secret_key = 'your_secret_key'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ---------------- DATABASE ----------------
def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fullname TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )''')
init_db()

def get_user(email):
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM users WHERE email=?", (email,))
        return cur.fetchone()

def add_user(fullname, email, password):
    try:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("INSERT INTO users (fullname, email, password) VALUES (?, ?, ?)",
                         (fullname, email, generate_password_hash(password)))
        return True
    except sqlite3.IntegrityError:
        return False

# ---------------- ML PART ----------------
model = load_model(MODEL_PATH)
with open(TOKENIZER_PATH, 'rb') as f:
    tokenizer = pickle.load(f)
with open(MAX_LENGTH_PATH, 'rb') as f:
    max_length = pickle.load(f)

from keras.applications.efficientnet import EfficientNetB4
from keras.models import Model
base_model = EfficientNetB4(weights='imagenet')
feature_model = Model(inputs=base_model.input, outputs=base_model.layers[-2].output)

def preprocess_image(image_path):
    image = Image.open(image_path).convert('RGB').resize((380, 380))
    image_array = img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = preprocess_input(image_array)
    return image_array

def extract_features(image_path):
    image_array = preprocess_image(image_path)
    feature = feature_model.predict(image_array, verbose=0)
    return feature

def idx_to_word(integer, tokenizer):
    for word, index in tokenizer.word_index.items():
        if index == integer:
            return word
    return None

def predict_caption(model, image_feature, tokenizer, max_length):
    in_text = 'startseq'
    for i in range(max_length):
        seq = tokenizer.texts_to_sequences([in_text])[0]
        seq = [0]*(max_length - len(seq)) + seq if len(seq) < max_length else seq[-max_length:]
        seq = np.array(seq).reshape(1, max_length)
        yhat = model.predict([image_feature, seq], verbose=0)
        yhat = np.argmax(yhat)
        word = idx_to_word(yhat, tokenizer)
        if word is None or word == 'endseq':
            break
        in_text += ' ' + word
    return in_text.replace('startseq', '').replace('endseq', '').strip()

# ---------------- ROUTES ----------------
@app.route('/')
def home():
    return redirect(url_for('login'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if 'user_id' in session:
        return redirect(url_for('main_app'))
    if request.method == 'POST':
        fullname = request.form['fullname'].strip()
        email = request.form['email'].strip()
        password = request.form['password']
        if add_user(fullname, email, password):
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        else:
            flash('Email already exists!', 'danger')
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('main_app'))
    if request.method == 'POST':
        email = request.form['email'].strip()
        password = request.form['password']
        user = get_user(email)
        if user and check_password_hash(user[3], password):
            session['user_id'] = user[0]
            session['username'] = user[1]
            return redirect(url_for('main_app'))
        else:
            flash('Invalid credentials!', 'danger')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/main', methods=['GET', 'POST'])
def main_app():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    caption = None
    filename = None
    if request.method == 'POST':
        if 'image' in request.files:
            file = request.files['image']
            if file.filename:
                filename = secure_filename(file.filename)
                upload_folder_abs = os.path.join(os.getcwd(), app.config['UPLOAD_FOLDER'])
                if not os.path.exists(upload_folder_abs):
                    os.makedirs(upload_folder_abs)
                filepath = os.path.join(upload_folder_abs, filename)
                file.save(filepath)
                feature = extract_features(filepath)
                caption = predict_caption(model, feature, tokenizer, max_length)
    return render_template('index.html', username=session.get('username'), caption=caption, filename=filename)

if __name__ == '__main__':
    app.run(debug=True)
