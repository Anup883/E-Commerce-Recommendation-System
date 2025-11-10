import os
import random
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import mysql.connector
from mysql.connector import Error
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ========== CONFIG ==========
DB_USER = "root"  # XAMPP default username
DB_PASSWORD = ""  # empty password by default
DB_HOST = "localhost"
DB_NAME = "ecom"

# Directory setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")


# ========== CREATE DATABASE IF NOT EXISTS ==========
def ensure_database():
    """Ensures the required MySQL database exists."""
    try:
        conn = mysql.connector.connect(
            host=DB_HOST,
            user=DB_USER,
            password=DB_PASSWORD
        )
        conn.autocommit = True
        cursor = conn.cursor()
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS `ecom` DEFAULT CHARACTER SET 'utf8mb4'")
        cursor.close()
        conn.close()
        print(f"✅ Database 'ecom' verified/created.")
    except Error as e:
        print("❌ Error connecting to or creating database:", e)
        raise


# Call the function to ensure the database is ready before Flask setup
ensure_database()

# ========== FLASK APP SETUP ==========
app = Flask(__name__)
app.secret_key = "your_secret_key_here"  # Use a strong, complex key for production

# Configure SQLAlchemy for MySQL Connector
app.config["SQLALCHEMY_DATABASE_URI"] = f"mysql+mysqlconnector://root:@localhost/ecom"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)


# ========== DATABASE MODEL ==========
class Signup(db.Model):
    """ORM model for user sign-up/authentication data."""
    __tablename__ = "signup"
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(100), nullable=False, unique=True)
    password = db.Column(db.String(200), nullable=False)  # stores hashed password

    def __repr__(self):
        return f"<User {self.username}>"


# ========== LOAD DATA FILES SAFELY ==========
def safe_read_csv(filename):
    """Attempts to read a CSV file and handles errors gracefully."""
    path = os.path.join(MODELS_DIR, filename)
    try:
        df = pd.read_csv(path)
        print(f"✅ Loaded: {filename}")
        # Ensure required columns are present even if the file is empty or corrupted
        if filename == "clean_data.csv" and not all(
                col in df.columns for col in ["Name", "Brand", "Rating", "ReviewCount", "Tags", "ImageURL"]):
            print(f"⚠️ Missing required columns in {filename}. Returning empty DataFrame.")
            return pd.DataFrame(columns=["Name", "Brand", "Rating", "ReviewCount", "Tags", "ImageURL"])
        return df
    except FileNotFoundError:
        print(f"⚠️ File not found: {filename}. Returning empty DataFrame.")
    except Exception as e:
        print(f"⚠️ Could not load {filename}: {e}. Returning empty DataFrame.")
    return pd.DataFrame(columns=["Name", "Brand", "Rating", "ReviewCount", "Tags", "ImageURL"])


# Load dataframes globally
trending_products = safe_read_csv("trending_products.csv")
train_data = safe_read_csv("clean_data.csv")


# ========== HELPER FUNCTIONS ==========
def truncate(text, length):
    """Truncates text to a specified length and appends '...'."""
    text = str(text)
    return text[:length] + "..." if len(text) > length else text


def content_based_recommendations(train_data, item_name, top_n=10):
    """Generates recommendations based on TF-IDF and Cosine Similarity."""
    if train_data.empty:
        print("❌ Training data is empty.")
        return pd.DataFrame()

    if "Tags" not in train_data.columns:
        print("❌ 'Tags' column missing in dataset.")
        return pd.DataFrame()

    # Find the row index of the item, ensuring exact match
    item_row = train_data[train_data["Name"].astype(str).str.strip().str.lower() == item_name.strip().lower()]
    if item_row.empty:
        print(f"⚠️ Item '{item_name}' not found in the training data.")
        return pd.DataFrame()

    item_index = item_row.index[0]
    tags_data = train_data["Tags"].astype(str).fillna('')

    # TF-IDF Vectorization
    tfidf_vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf_vectorizer.fit_transform(tags_data)

    # Calculate Cosine Similarity
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    # Get top N similar items
    similar_items = list(enumerate(cosine_sim[item_index]))
    similar_items = sorted(similar_items, key=lambda x: x[1], reverse=True)
    top_similar_items = similar_items[1:top_n + 1]

    indices = [x[0] for x in top_similar_items]
    recommended_items = train_data.iloc[indices][["Name", "ReviewCount", "Brand", "ImageURL", "Rating"]].reset_index(
        drop=True)
    return recommended_items


def get_random_image_urls(n):
    """Provides a list of random image URLs for display."""
    random_image_urls = [
        "https://images.unsplash.com/photo-1505740420928-5e560c06d30e?auto=format&fit=crop&q=60&w=600",
        "https://images.unsplash.com/photo-1542291026-7eec264c27fc?auto=format&fit=crop&q=60&w=600",
        "https://images.unsplash.com/photo-1526178613552-2b45d65df060?auto=format&fit=crop&q=60&w=600",
        "https://images.unsplash.com/photo-1572569511254-d8f925fe2c4c?auto=format&fit=crop&q=60&w=600",
        "static/img/img_1.png", "static/img/img_2.png", "static/img/img_3.png",
        "static/img/img_4.png", "static/img/img_5.png", "static/img/img_6.png",
        "static/img/img_7.png", "static/img/img_8.png"
    ]
    if n > len(random_image_urls):
        n = len(random_image_urls)
    return random.sample(random_image_urls, n)


def get_random_prices(n):
    """Provides a list of random prices for display."""
    base_prices = [240, 450, 360, 170, 100, 122, 1206, 550, 330, 650, 899, 719, 299]
    return [random.choice(base_prices) for _ in range(n)]


def get_home_context(extra_message=None):
    """Bundles data required for the index page."""
    top_products = trending_products.head(8).reset_index(drop=True)
    n = top_products.shape[0]

    return dict(
        trending_products=top_products,
        truncate=truncate,
        random_product_image_urls=get_random_image_urls(n),
        random_prices=get_random_prices(n),
        signup_message=extra_message
    )


# ========== ROUTES ==========
@app.route("/")
def index():
    return render_template("index.html", **get_home_context())


@app.route("/main")
def main():
    return render_template("main.html", truncate=truncate, content_based_rec=pd.DataFrame())


@app.route("/index")
def redirect_index():
    return redirect(url_for('index'))


# ---------- SIGNUP ----------
@app.route("/signup", methods=["POST"])
def signup():
    username = request.form.get("username")
    email = request.form.get("email")
    password = request.form.get("password")

    if not (username and email and password):
        return render_template("index.html", **get_home_context("⚠️ Please fill all fields."))

    with app.app_context():
        existing = Signup.query.filter_by(email=email).first()
        if existing:
            return render_template("index.html", **get_home_context("⚠️ Email already registered!"))

        hashed_password = generate_password_hash(password)
        user = Signup(username=username, email=email, password=hashed_password)
        db.session.add(user)
        db.session.commit()

    return render_template("index.html", **get_home_context("✅ Sign-up successful! Please log in."))


# ---------- SIGNIN ----------
@app.route("/signin", methods=["POST"])
def signin():
    form = request.form
    # debug - prints submitted form keys/values to the console (remove in production)
    print("Signin form submitted:", dict(form))

    # Accept several common field names for identifier and password
    identifier_keys = ("username", "email", "identifier", "login", "user",
                       "signin_username", "signin_email", "user_email")
    password_keys = ("password", "pwd", "pass", "signin_password", "user_password")

    identifier = None
    for k in identifier_keys:
        v = form.get(k)
        if v and v.strip():
            identifier = v.strip()
            break

    password = None
    for k in password_keys:
        v = form.get(k)
        if v:
            password = v
            break

    if not (identifier and password):
        return render_template("index.html", **get_home_context("❌ Please enter username/email and password."))

    # Try username first, then email
    with app.app_context():
        user = Signup.query.filter_by(username=identifier).first()
        if not user:
            user = Signup.query.filter_by(email=identifier).first()

        if user and check_password_hash(user.password, password):
            return redirect(url_for('main'))
        else:
            return render_template("index.html", **get_home_context("❌ Invalid credentials! Please check username/email or password."))


# ---------- RECOMMENDATIONS ----------
@app.route("/recommendations", methods=['POST'])
def recommendations():
    prod = request.form.get('prod')
    try:
        nbr = int(request.form.get('nbr', 5))
    except ValueError:
        nbr = 5

    content_based_rec = content_based_recommendations(train_data, prod, top_n=nbr)

    if content_based_rec.empty:
        message = f"No recommendations available for product: '{prod}'. Try another search."
        return render_template('main.html', message=message, content_based_rec=pd.DataFrame(), truncate=truncate)
    else:
        num_recs = content_based_rec.shape[0]
        random_product_image_urls = get_random_image_urls(num_recs)
        random_price = random.choice(get_random_prices(10))

        return render_template('main.html',
                               content_based_rec=content_based_rec,
                               truncate=truncate,
                               random_price=random_price)


# ========== MAIN EXECUTION ==========
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)
