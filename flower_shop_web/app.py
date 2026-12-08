
import os
import uuid
import json
import numpy as np
import tensorflow as tf

from datetime import datetime, timedelta
from functools import wraps

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    url_for,
    session,
    redirect
)

from PIL import Image
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash


# =====================================
# Flask Configuration
# =====================================

app = Flask(__name__)

app.config.update(
  SECRET_KEY=os.environ.get("BLOOM_SECRET_KEY"),

    PERMANENT_SESSION_LIFETIME=timedelta(hours=2),
    SESSION_COOKIE_NAME="bloom_admin_session",
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=True,
    SESSION_COOKIE_PATH="/",
    SESSION_REFRESH_EACH_REQUEST=True
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "flower_model.keras")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
ORDER_FILE = os.path.join(BASE_DIR, "orders.json")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


# =====================================
# Admin Account
# =====================================

ADMIN_USERNAME = os.environ.get("BLOOM_ADMIN_USERNAME")

ADMIN_PASSWORD = os.environ.get("BLOOM_ADMIN_PASSWORD")

if not ADMIN_USERNAME or not ADMIN_PASSWORD:
    raise RuntimeError("Admin credentials are not configured.")

ADMIN_PASSWORD_HASH = generate_password_hash(ADMIN_PASSWORD)


# =====================================
# Admin Protection
# =====================================

def admin_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if session.get("admin_logged_in") is not True:
            return redirect(url_for("admin_login"))

        return function(*args, **kwargs)

    return wrapper


@app.after_request
def prevent_admin_cache(response):

    if request.path.startswith("/admin"):

        response.headers["Cache-Control"] = (
            "no-store, no-cache, must-revalidate, max-age=0"
        )

        response.headers["Pragma"] = "no-cache"

    return response


# =====================================
# Flower Classes
# =====================================

FLOWER_NAMES = {
    0: "Iris Setosa",
    1: "Iris Versicolor",
    2: "Iris Virginica",
    3: "Rose",
    4: "Sunflower",
    5: "Tulip"
}

IMAGE_SIZE = (180, 180)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# =====================================
# Flower Information
# =====================================

FLOWER_INFO = {

    "Iris Setosa": {
        "description": "A beautiful small flower with delicate petals.",
        "color": "Blue and purple",
        "care": "Needs sunlight and well-drained soil."
    },

    "Iris Versicolor": {
        "description": "An elegant iris flower with colorful petals.",
        "color": "Purple, blue and yellow",
        "care": "Prefers moist soil and moderate sunlight."
    },

    "Iris Virginica": {
        "description": "A tall iris flower with attractive petals.",
        "color": "Blue, violet and white",
        "care": "Needs sunlight and moist soil."
    },

    "Rose": {
        "description": "A popular flower known for its beauty and fragrance.",
        "color": "Red, pink, white and yellow",
        "care": "Needs regular watering and enough sunlight."
    },

    "Sunflower": {
        "description": "A large bright flower that follows the sunlight.",
        "color": "Yellow",
        "care": "Needs plenty of direct sunlight and regular watering."
    },

    "Tulip": {
        "description": "An elegant spring flower with cup-shaped petals.",
        "color": "Red, pink, yellow, purple and white",
        "care": "Needs well-drained soil and moderate sunlight."
    }
}


# =====================================
# Flower Shop Prices (OMR)
# =====================================

FLOWER_PRICES = {
    "Iris Setosa": 3.000,
    "Iris Versicolor": 3.500,
    "Iris Virginica": 4.000,
    "Rose": 5.000,
    "Sunflower": 2.500,
    "Tulip": 4.500
}


# =====================================
# Load AI Model
# =====================================

print("Loading Flower AI Model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Flower AI Model Loaded Successfully!")


# =====================================
# Read Saved Orders
# =====================================

def read_orders():

    if not os.path.exists(ORDER_FILE):
        return []

    try:

        with open(ORDER_FILE, "r", encoding="utf-8") as file:
            orders = json.load(file)

        return orders if isinstance(orders, list) else []

    except (json.JSONDecodeError, OSError):
        return []


# =====================================
# Save Orders
# =====================================

def save_orders(orders):

    with open(ORDER_FILE, "w", encoding="utf-8") as file:
        json.dump(orders, file, indent=4, ensure_ascii=False)


# =====================================
# Home Page
# =====================================

@app.route("/")
def home():

    return render_template("index.html")


# =====================================
# Shopping Cart
# =====================================

@app.route("/cart")
def cart():

    return render_template("cart.html")


# =====================================
# Checkout
# =====================================

@app.route("/checkout")
def checkout():

    return render_template("checkout.html")


# =====================================
# Place Order
# =====================================

@app.route("/place-order", methods=["POST"])
def place_order():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):

        return jsonify({
            "success": False,
            "message": "Invalid order information."
        }), 400

    customer = data.get("customer", {})
    cart_items = data.get("items", [])

    if not isinstance(customer, dict) or not isinstance(cart_items, list):

        return jsonify({
            "success": False,
            "message": "Invalid customer or cart information."
        }), 400

    name = str(customer.get("name", "")).strip()
    phone = str(customer.get("phone", "")).strip()
    address = str(customer.get("address", "")).strip()

    if not name or not phone or not address:

        return jsonify({
            "success": False,
            "message": "Please complete all customer information."
        }), 400

    if len(name) > 100 or len(phone) > 30 or len(address) > 500:

        return jsonify({
            "success": False,
            "message": "Customer information is too long."
        }), 400

    if not cart_items or len(cart_items) > 30:

        return jsonify({
            "success": False,
            "message": "Your cart is empty or contains too many items."
        }), 400

    order_items = []
    total = 0

    for item in cart_items:

        if not isinstance(item, dict):

            return jsonify({
                "success": False,
                "message": "Invalid product information."
            }), 400

        flower_name = item.get("name")

        if flower_name not in FLOWER_PRICES:

            return jsonify({
                "success": False,
                "message": "Invalid flower product."
            }), 400

        try:
            quantity = int(item.get("quantity", 1))

        except (ValueError, TypeError):

            return jsonify({
                "success": False,
                "message": "Invalid product quantity."
            }), 400

        if quantity < 1 or quantity > 100:

            return jsonify({
                "success": False,
                "message": "Product quantity must be between 1 and 100."
            }), 400

        price = FLOWER_PRICES[flower_name]
        subtotal = price * quantity

        order_items.append({
            "name": flower_name,
            "price": price,
            "quantity": quantity,
            "subtotal": round(subtotal, 3)
        })

        total += subtotal

    order = {

        "order_id": "BLOOM-" + uuid.uuid4().hex[:8].upper(),

        "customer": {
            "name": name,
            "phone": phone,
            "address": address
        },

        "items": order_items,

        "total": round(total, 3),

        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    try:

        orders = read_orders()
        orders.append(order)
        save_orders(orders)

    except OSError as e:

        print("Order Saving Error:", e)

        return jsonify({
            "success": False,
            "message": "Unable to save your order. Please try again."
        }), 500

    return jsonify({
        "success": True,
        "order_url": url_for(
            "order_confirmation",
            order_id=order["order_id"]
        )
    })


# =====================================
# Order Confirmation
# =====================================

@app.route("/confirmation/<order_id>")
def order_confirmation(order_id):

    orders = read_orders()

    order = next(
        (item for item in orders if item.get("order_id") == order_id),
        None
    )

    if order is None:
        return "Order not found.", 404

    return render_template(
        "confirmation.html",
        order=order
    )


# =====================================
# Admin Login
# =====================================

@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():

    if session.get("admin_logged_in") is True:
        return redirect(url_for("admin"))

    error = None

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        print("================================")
        print("Admin login attempt:", repr(username))

        if (
            username == ADMIN_USERNAME
            and check_password_hash(ADMIN_PASSWORD_HASH, password)
        ):

            session.clear()

            session["admin_logged_in"] = True
            session.permanent = True

            print("Admin login successful!")
            print("Session value:", session.get("admin_logged_in"))
            print("================================")

            return redirect(url_for("admin"))

        error = "Incorrect username or password."

        print("Admin login failed!")
        print("================================")

    return render_template(
        "admin_login.html",
        error=error
    )


# =====================================
# Admin Logout
# =====================================

@app.route("/admin/logout")
@admin_required
def admin_logout():

    session.clear()

    return redirect(url_for("home"))


# =====================================
# Admin Dashboard
# =====================================

@app.route("/admin")
@admin_required
def admin():

    print("Admin dashboard accessed.")
    print("Admin session:", session.get("admin_logged_in"))

    orders = read_orders()

    total_orders = len(orders)

    total_sales = sum(
        float(order.get("total", 0))
        for order in orders
    )

    total_flowers = sum(
        int(item.get("quantity", 0))
        for order in orders
        for item in order.get("items", [])
    )

    orders = list(reversed(orders))

    return render_template(
        "admin.html",
        orders=orders,
        total_orders=total_orders,
        total_sales=round(total_sales, 3),
        total_flowers=total_flowers
    )


# =====================================
# Admin Order Details
# =====================================

@app.route("/admin/order/<order_id>")
@admin_required
def admin_order_details(order_id):

    orders = read_orders()

    order = next(
        (item for item in orders if item.get("order_id") == order_id),
        None
    )

    if order is None:
        return "Order not found.", 404

    return render_template(
        "order_details.html",
        order=order
    )


# =====================================
# AI Flower Prediction
# =====================================

@app.route("/predict", methods=["POST"])
def predict():

    if "flower_image" not in request.files:

        return render_template(
            "index.html",
            error="Please select a flower image."
        )

    file = request.files["flower_image"]

    if file.filename == "":

        return render_template(
            "index.html",
            error="No image selected."
        )

    filename = secure_filename(file.filename)
    extension = os.path.splitext(filename)[1].lower()

    if extension not in ALLOWED_EXTENSIONS:

        return render_template(
            "index.html",
            error="Please upload a JPG or PNG image."
        )

    try:

        image = Image.open(file.stream).convert("RGB")
        original_image = image.copy()

        image = image.resize(IMAGE_SIZE)

        image_array = np.array(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        predictions = model.predict(image_array, verbose=0)

        predicted_index = int(np.argmax(predictions[0]))

        confidence = float(
            predictions[0][predicted_index]
        ) * 100

        flower_name = FLOWER_NAMES[predicted_index]

        flower_details = FLOWER_INFO.get(flower_name, {})

        saved_name = str(uuid.uuid4()) + extension

        save_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            saved_name
        )

        original_image.save(save_path)

        return render_template(
            "result.html",
            flower_name=flower_name,
            confidence=round(confidence, 2),
            image_file=saved_name,
            flower_info=flower_details
        )

    except Exception as e:

        print("Prediction Error:", e)

        return render_template(
            "index.html",
            error="Unable to analyze this image. Please try another image."
        )


# =====================================
# Handle Large Images
# =====================================

@app.errorhandler(413)
def file_too_large(error):

    return render_template(
        "index.html",
        error="Image is too large. Maximum size is 10 MB."
    ), 413


# =====================================
# Run Flask
# =====================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
