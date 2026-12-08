
import os
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk

# Fix Tcl and Tk paths
os.environ["TCL_LIBRARY"] = (
    r"C:\Users\alray\AppData\Local\Programs\Python\Python313\tcl\tcl8.6"
)
os.environ["TK_LIBRARY"] = (
    r"C:\Users\alray\AppData\Local\Programs\Python\Python313\tcl\tk8.6"
)

from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

# Load Dataset
iris = load_iris()
X = iris.data
y = iris.target

# Train Model
model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)

# Image Folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.join(BASE_DIR, "images")

# Main Window
window = tk.Tk()
window.title("Iris Flower Classification")
window.geometry("500x750")
window.configure(bg="#F0F4F8")
window.resizable(False, False)

# Title
tk.Label(
    window,
    text="Iris Flower Classification",
    font=("Arial", 20, "bold"),
    bg="#F0F4F8",
    fg="#34495E"
).pack(pady=20)

tk.Label(
    window,
    text="Machine Learning Prediction System",
    font=("Arial", 11),
    bg="#F0F4F8",
    fg="#666666"
).pack(pady=5)

# Input Fields
entries = []

labels = [
    "Sepal Length (cm)",
    "Sepal Width (cm)",
    "Petal Length (cm)",
    "Petal Width (cm)"
]

for label_text in labels:
    tk.Label(
        window,
        text=label_text,
        font=("Arial", 12),
        bg="#F0F4F8"
    ).pack(pady=(8, 3))

    entry = tk.Entry(
        window,
        font=("Arial", 12),
        justify="center",
        width=20
    )
    entry.pack()
    entries.append(entry)

# Image Display
image_label = tk.Label(
    window,
    bg="#F0F4F8"
)
image_label.pack(pady=10)

# Result
result_label = tk.Label(
    window,
    text="Prediction Result Will Appear Here",
    font=("Arial", 12, "bold"),
    bg="#F0F4F8",
    fg="#34495E"
)
result_label.pack(pady=10)

# Prediction Function
def predict_flower():

    try:
        values = [float(entry.get()) for entry in entries]

        if any(value <= 0 for value in values):
            messagebox.showerror(
                "Invalid Input",
                "Please enter positive values."
            )
            return

        if not (
            4.0 <= values[0] <= 8.0
            and 2.0 <= values[1] <= 4.5
            and 1.0 <= values[2] <= 7.0
            and 0.1 <= values[3] <= 2.5
        ):
            messagebox.showerror(
                "Invalid Input",
                "Please enter valid Iris measurements."
            )
            return

        # Predict Flower
        prediction = model.predict([values])
        flower_name = iris.target_names[prediction[0]].lower()

        result_label.config(
            text="Predicted Flower: " + flower_name.upper(),
            fg="#287A52"
        )

        # Get Image Path
        image_path = os.path.join(
            IMAGE_DIR,
            flower_name + ".jpg"
        )

        # Check Image
        if not os.path.isfile(image_path):
            image_label.config(image="")
            image_label.image = None

            messagebox.showerror(
                "Image Not Found",
                "Cannot find: " + image_path
            )
            return

        # Open and Display Image
        flower_image = Image.open(image_path)
        flower_image.thumbnail((200, 150))

        photo = ImageTk.PhotoImage(flower_image)

        image_label.config(image=photo)
        image_label.image = photo

    except ValueError:
        messagebox.showerror(
            "Input Error",
            "Please enter valid numbers."
        )

    except Exception as error:
        messagebox.showerror(
            "Error",
            str(error)
        )

# Clear Function
def clear_fields():

    for entry in entries:
        entry.delete(0, tk.END)

    result_label.config(
        text="Prediction Result Will Appear Here",
        fg="#34495E"
    )

    image_label.config(image="")
    image_label.image = None

# Predict Button
tk.Button(
    window,
    text="PREDICT FLOWER",
    font=("Arial", 13, "bold"),
    bg="#537D9D",
    fg="white",
    width=22,
    command=predict_flower
).pack(pady=10)

# Clear Button
tk.Button(
    window,
    text="CLEAR",
    font=("Arial", 12, "bold"),
    bg="#D6E2EA",
    fg="#34495E",
    width=22,
    command=clear_fields
).pack(pady=5)

# Run Application
window.mainloop()
