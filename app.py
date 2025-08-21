from flask import Flask, render_template, request, redirect, url_for, session, flash
from flask_sqlalchemy import SQLAlchemy
import numpy as np
from tensorflow.keras.models import load_model
import joblib
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps

app = Flask(__name__)
app.secret_key = 'your_secret_key'  # Replace with a strong secret key

# Configure the SQLite database
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
db = SQLAlchemy(app)


# User model to store user details
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)


# Login required decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash("Please log in to access this page", "warning")
            return redirect(url_for('login'))
        return f(*args, **kwargs)

    return decorated_function


# Load the saved risk-level model and scaler
model = load_model("improved_bidirectional_lstm_model.h5")
scaler = joblib.load("scaler.save")


# Landing page route (accessible to everyone)
@app.route("/")
def landing():
    return render_template("landing.html")


# Signup route to register new users
@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = request.form["username"]
        email = request.form["email"]
        password = request.form["password"]
        confirm_password = request.form["confirm_password"]

        if password != confirm_password:
            flash("Passwords do not match", "danger")
            return redirect(url_for("signup"))

        # Check if username or email already exists
        existing_user = User.query.filter((User.username == username) | (User.email == email)).first()
        if existing_user:
            flash("Username or email already exists", "danger")
            return redirect(url_for("signup"))

        # Hash the password before saving using the correct hash method
        hashed_password = generate_password_hash(password, method='pbkdf2:sha256')
        new_user = User(username=username, email=email, password=hashed_password)
        db.session.add(new_user)
        db.session.commit()

        flash("Signup successful! Please log in.", "success")
        return redirect(url_for("login"))
    return render_template("signup.html")


# Login route to authenticate users
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username_or_email = request.form["username_or_email"]
        password = request.form["password"]

        # Allow login with either username or email
        user = User.query.filter((User.username == username_or_email) | (User.email == username_or_email)).first()
        if user and check_password_hash(user.password, password):
            session['user_id'] = user.id
            session['username'] = user.username
            flash("Logged in successfully", "success")
            return redirect(url_for("theory"))
        else:
            flash("Invalid credentials", "danger")
            return redirect(url_for("login"))
    return render_template("login.html")


# Logout route to clear the session
@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out successfully", "success")
    return redirect(url_for("landing"))


# Protected route for the theory page (only accessible after login)
@app.route("/theory")
@login_required
def theory():
    return render_template("theory.html")


# Protected route for the prediction input form
@app.route("/input")
@login_required
def input_page():
    return render_template("input.html")


# Protected route to handle prediction requests
@app.route("/predict", methods=["POST"])
@login_required
def predict():
    try:
        # Retrieve input values from the form
        sex = float(request.form["sex"])
        heart_rate = float(request.form["heart_rate"])
        blood_pressure = float(request.form["blood_pressure"])
        glucose_level = float(request.form["glucose_level"])
        cholesterol_level = float(request.form["cholesterol_level"])
        activity_level = float(request.form["activity_level"])
        sleep_duration = float(request.form["sleep_duration"])
        stress_level = float(request.form["stress_level"])

        # Create an input array in the same order as used during training
        data = np.array([[sex, heart_rate, blood_pressure, glucose_level,
                          cholesterol_level, activity_level, sleep_duration, stress_level]])

        # Check if all input features are zero; if so, return an invalid output.
        if np.all(data == 0):
            return render_template("predict.html", prediction="Invalid", prob="N/A")

        # Scale the input and reshape to (samples, timesteps, features)
        data_scaled = scaler.transform(data)
        data_seq = data_scaled.reshape(data_scaled.shape[0], data_scaled.shape[1], 1)
        # Make prediction
        prediction_prob = model.predict(data_seq)
        predicted_class = int(prediction_prob[0][0] > 0.5)

        return render_template("predict.html", prediction=predicted_class, prob=prediction_prob[0][0])
    except Exception as e:
        return f"Error: {e}"


if __name__ == "__main__":
    # Create the database tables if they don't exist
    with app.app_context():
        db.create_all()
    app.run(debug=True, port=8000)
