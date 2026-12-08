
import os
import sys
import threading
import queue
import tkinter as tk
from tkinter import filedialog, messagebox

# =====================================
# 1. Tcl / Tk Settings
# =====================================

os.environ["TCL_LIBRARY"] = (
    r"C:\Users\alray\AppData\Local\Programs\Python\Python313\tcl\tcl8.6"
)
os.environ["TK_LIBRARY"] = (
    r"C:\Users\alray\AppData\Local\Programs\Python\Python313\tk\tk8.6"
)

from PIL import Image, ImageTk, ImageOps
import numpy as np
import tensorflow as tf

# =====================================
# 2. Project Settings
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "flower_shop_web/flower_model.keras")

FLOWER_NAMES = [
    "Iris Setosa",
    "Iris Versicolor",
    "Iris Virginica",
    "Rose",
    "Sunflower",
    "Tulip"
]

IMAGE_SIZE = (180, 180)

PREVIEW_WIDTH = 300
PREVIEW_HEIGHT = 200

# =====================================
# 3. Colors
# =====================================

BG_COLOR = "#EAF1E5"
PANEL_COLOR = "#F8FAF5"
DARK_GREEN = "#355E3B"
GREEN = "#668B62"
LIGHT_GREEN = "#DCE8D5"
TEXT_COLOR = "#304333"
WHITE = "#FFFFFF"

# =====================================
# 4. Main Window
# =====================================

root = tk.Tk()
root.title("Flower Classification System")
root.geometry("1000x720")
root.resizable(False, False)
root.configure(bg=BG_COLOR)

# =====================================
# 5. Variables
# =====================================

selected_image_path = None
selected_image = None

model = None
model_ready = False
prediction_running = False

result_queue = queue.Queue()

# =====================================
# 6. Header
# =====================================

header = tk.Frame(
    root,
    bg=DARK_GREEN,
    height=80
)

header.place(
    x=0,
    y=0,
    width=1000,
    height=80
)

tk.Label(
    header,
    text="Flower Classification System",
    font=("Arial", 23, "bold"),
    bg=DARK_GREEN,
    fg=WHITE
).pack(pady=(10, 2))

tk.Label(
    header,
    text="Upload a flower image and let AI predict its type",
    font=("Arial", 11),
    bg=DARK_GREEN,
    fg=WHITE
).pack()

# =====================================
# 7. Main Content
# =====================================

content = tk.Frame(
    root,
    bg=BG_COLOR
)

content.place(
    x=25,
    y=95,
    width=950,
    height=460
)

# =====================================
# 8. Image Panel
# =====================================

image_panel = tk.Frame(
    content,
    bg=PANEL_COLOR,
    width=445,
    height=450,
    highlightbackground=LIGHT_GREEN,
    highlightthickness=2
)

image_panel.pack(
    side="left",
    padx=10,
    pady=5
)

image_panel.pack_propagate(False)

tk.Label(
    image_panel,
    text="Flower Image",
    font=("Arial", 18, "bold"),
    bg=PANEL_COLOR,
    fg=DARK_GREEN
).pack(pady=(15, 10))

# Image Preview

preview_frame = tk.Frame(
    image_panel,
    bg=WHITE,
    width=PREVIEW_WIDTH,
    height=PREVIEW_HEIGHT,
    highlightbackground=GREEN,
    highlightthickness=2
)

preview_frame.pack(pady=5)
preview_frame.pack_propagate(False)

image_label = tk.Label(
    preview_frame,
    text="Choose a flower image",
    font=("Arial", 13),
    bg=WHITE,
    fg=GREEN
)

image_label.pack(
    fill="both",
    expand=True
)

# Image Information

info_label = tk.Label(
    image_panel,
    text="No image selected",
    font=("Arial", 10),
    bg=PANEL_COLOR,
    fg=TEXT_COLOR,
    wraplength=390,
    justify="center"
)

info_label.pack(pady=8)

# =====================================
# 9. Right Panel
# =====================================

right_panel = tk.Frame(
    content,
    bg=PANEL_COLOR,
    width=445,
    height=450,
    highlightbackground=LIGHT_GREEN,
    highlightthickness=2
)

right_panel.pack(
    side="right",
    padx=10,
    pady=5
)

right_panel.pack_propagate(False)

tk.Label(
    right_panel,
    text="AI Prediction",
    font=("Arial", 18, "bold"),
    bg=PANEL_COLOR,
    fg=DARK_GREEN
).pack(pady=(30, 20))

result_label = tk.Label(
    right_panel,
    text="Prediction will appear here",
    font=("Arial", 17, "bold"),
    bg=PANEL_COLOR,
    fg=GREEN,
    wraplength=370,
    justify="center"
)

result_label.pack(pady=25)

confidence_label = tk.Label(
    right_panel,
    text="Confidence: --",
    font=("Arial", 14),
    bg=PANEL_COLOR,
    fg=TEXT_COLOR
)

confidence_label.pack(pady=12)

status_label = tk.Label(
    right_panel,
    text="Loading AI Model...",
    font=("Arial", 11),
    bg=PANEL_COLOR,
    fg=GREEN
)

status_label.pack(pady=15)

# =====================================
# 10. Choose Image
# =====================================

def choose_image():

    global selected_image_path
    global selected_image

    file_path = filedialog.askopenfilename(
        title="Select Flower Image",
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png *.bmp"),
            ("All Files", "*.*")
        ]
    )

    if not file_path:
        return

    try:

        original = Image.open(file_path).convert("RGB")

        display_image = ImageOps.fit(
            original,
            (PREVIEW_WIDTH, PREVIEW_HEIGHT),
            method=Image.Resampling.LANCZOS
        )

        selected_image = ImageTk.PhotoImage(display_image)
        selected_image_path = file_path

        image_label.config(
            image=selected_image,
            text=""
        )

        image_label.image = selected_image

        info_label.config(
            text="Selected: " + os.path.basename(file_path)
        )

        result_label.config(
            text="Ready for prediction",
            fg=GREEN
        )

        confidence_label.config(
            text="Confidence: --"
        )

    except Exception as error:

        messagebox.showerror(
            "Image Error",
            str(error)
        )

# =====================================
# 11. Prediction Worker
# =====================================

def prediction_worker(image_path):

    try:

        img = Image.open(image_path).convert("RGB")
        img = img.resize(IMAGE_SIZE)

        image_array = np.array(
            img,
            dtype=np.float32
        )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        predictions = model.predict(
            image_array,
            verbose=0
        )

        result_queue.put(
            ("prediction", predictions[0])
        )

    except Exception as error:

        result_queue.put(
            ("prediction_error", str(error))
        )

# =====================================
# 12. Predict Flower
# =====================================

def predict_flower():

    global prediction_running

    if not selected_image_path:

        messagebox.showwarning(
            "No Image",
            "Please choose an image first."
        )

        return

    if not model_ready:

        messagebox.showinfo(
            "Please Wait",
            "The AI model is still loading."
        )

        return

    if prediction_running:
        return

    prediction_running = True

    result_label.config(
        text="Analyzing image...",
        fg=GREEN
    )

    confidence_label.config(
        text="Please wait..."
    )

    threading.Thread(
        target=prediction_worker,
        args=(selected_image_path,),
        daemon=True
    ).start()

# =====================================
# 13. Clear Image
# =====================================

def clear_image():

    global selected_image_path
    global selected_image

    selected_image_path = None
    selected_image = None

    image_label.config(
        image="",
        text="Choose a flower image"
    )

    image_label.image = None

    info_label.config(
        text="No image selected"
    )

    result_label.config(
        text="Prediction will appear here",
        fg=GREEN
    )

    confidence_label.config(
        text="Confidence: --"
    )

# =====================================
# 14. Image Buttons
# =====================================

buttons_frame = tk.Frame(
    image_panel,
    bg=PANEL_COLOR,
    width=425,
    height=65
)

buttons_frame.pack(pady=5)
buttons_frame.pack_propagate(False)

choose_button = tk.Button(
    buttons_frame,
    text="Choose Image",
    font=("Arial", 10, "bold"),
    bg=GREEN,
    fg=WHITE,
    activebackground=DARK_GREEN,
    activeforeground=WHITE,
    width=14,
    height=2,
    relief="flat",
    cursor="hand2",
    command=choose_image
)

choose_button.pack(
    side="left",
    padx=5,
    pady=8
)

predict_button = tk.Button(
    buttons_frame,
    text="Predict Flower",
    font=("Arial", 10, "bold"),
    bg=DARK_GREEN,
    fg=WHITE,
    activebackground=GREEN,
    activeforeground=WHITE,
    width=15,
    height=2,
    relief="flat",
    cursor="hand2",
    command=predict_flower
)

predict_button.pack(
    side="left",
    padx=5,
    pady=8
)

clear_button = tk.Button(
    buttons_frame,
    text="Clear",
    font=("Arial", 10, "bold"),
    bg="#A7B99D",
    fg=TEXT_COLOR,
    activebackground=LIGHT_GREEN,
    activeforeground=TEXT_COLOR,
    width=9,
    height=2,
    relief="flat",
    cursor="hand2",
    command=clear_image
)

clear_button.pack(
    side="left",
    padx=5,
    pady=8
)

# =====================================
# 15. Back to Home
# =====================================

def back_to_home():

    answer = messagebox.askyesno(
        "Back to Home",
        "Do you want to return to the Home Page?"
    )

    if answer:

        root.destroy()

        import subprocess

        home_path = os.path.join(
            BASE_DIR,
            "home.py"
        )

        subprocess.Popen([
            sys.executable,
            home_path
        ])


back_button = tk.Button(
    root,
    text="← Back to Home",
    font=("Arial", 13, "bold"),
    bg=DARK_GREEN,
    fg=WHITE,
    activebackground=GREEN,
    activeforeground=WHITE,
    width=25,
    height=2,
    relief="flat",
    cursor="hand2",
    command=back_to_home
)

# Fixed position outside all panels
back_button.place(
    x=375,
    y=575,
    width=250,
    height=48
)

# =====================================
# 16. Footer
# =====================================

footer = tk.Label(
    root,
    text="Developed by Al-rayyan hamed al-bahri",
    font=("Arial", 9, "italic"),
    bg=BG_COLOR,
    fg=DARK_GREEN
)

footer.place(
    x=0,
    y=675,
    width=1000,
    height=25
)

# =====================================
# 17. Load Model
# =====================================

def load_model():

    global model
    global model_ready

    try:

        loaded_model = tf.keras.models.load_model(
            MODEL_PATH
        )

        model = loaded_model
        model_ready = True

        result_queue.put(
            ("model_ready", None)
        )

    except Exception as error:

        result_queue.put(
            ("model_error", str(error))
        )


def start_model_loading():

    threading.Thread(
        target=load_model,
        daemon=True
    ).start()

# =====================================
# 18. Check Queue
# =====================================

def check_queue():

    global prediction_running

    try:

        while True:

            task, data = result_queue.get_nowait()

            if task == "model_ready":

                status_label.config(
                    text="AI Model Loaded Successfully",
                    fg=DARK_GREEN
                )

            elif task == "model_error":

                status_label.config(
                    text="Model loading failed",
                    fg="red"
                )

                messagebox.showerror(
                    "Model Error",
                    data
                )

            elif task == "prediction":

                prediction_running = False

                predicted_index = int(
                    np.argmax(data)
                )

                confidence = float(
                    data[predicted_index]
                ) * 100

                if predicted_index < len(FLOWER_NAMES):
                    flower_name = FLOWER_NAMES[predicted_index]
                else:
                    flower_name = "Unknown"

                result_label.config(
                    text=f"Predicted Flower:\n{flower_name}",
                    fg=DARK_GREEN
                )

                confidence_label.config(
                    text=f"Confidence: {confidence:.2f}%"
                )

            elif task == "prediction_error":

                prediction_running = False

                result_label.config(
                    text="Prediction failed",
                    fg="red"
                )

                messagebox.showerror(
                    "Prediction Error",
                    data
                )

    except queue.Empty:
        pass

    root.after(100, check_queue)

# =====================================
# 19. Run Application
# =====================================

start_model_loading()
check_queue()

root.mainloop()


# =====================================
# 15. Footer
# =====================================

footer = tk.Label(
    root,
    text="Developed by Al-rayyan hamed al-bahri",
    font=("Arial", 9, "italic"),
    bg=BG_COLOR,
    fg=DARK_GREEN
)
footer.pack(pady=(0, 5))

# =====================================
# 16. Load Model
# =====================================

def load_model():
    global model, model_ready

    try:
        loaded_model = tf.keras.models.load_model(
            MODEL_PATH
        )

        model = loaded_model
        model_ready = True

        result_queue.put(
            ("model_ready", None)
        )

    except Exception as error:
        result_queue.put(
            ("model_error", str(error))
        )


def start_model_loading():
    threading.Thread(
        target=load_model,
        daemon=True
    ).start()

# =====================================
# 17. Check Queue
# =====================================

def check_queue():
    global prediction_running

    try:
        while True:
            task, data = result_queue.get_nowait()

            if task == "model_ready":
                status_label.config(
                    text="AI Model Loaded Successfully",
                    fg=DARK_GREEN
                )

            elif task == "model_error":
                status_label.config(
                    text="Model loading failed",
                    fg="red"
                )

                messagebox.showerror(
                    "Model Error",
                    data
                )

            elif task == "prediction":
                prediction_running = False

                predicted_index = int(
                    np.argmax(data)
                )

                confidence = float(
                    data[predicted_index]
                ) * 100

                if predicted_index < len(FLOWER_NAMES):
                    flower_name = FLOWER_NAMES[predicted_index]
                else:
                    flower_name = "Unknown"

                result_label.config(
                    text=f"Predicted Flower:\n{flower_name}",
                    fg=DARK_GREEN
                )

                confidence_label.config(
                    text=f"Confidence: {confidence:.2f}%"
                )

            elif task == "prediction_error":
                prediction_running = False

                result_label.config(
                    text="Prediction failed",
                    fg="red"
                )

                messagebox.showerror(
                    "Prediction Error",
                    data
                )

    except queue.Empty:
        pass

    root.after(100, check_queue)

# =====================================
# 18. Run Application
# =====================================

start_model_loading()
check_queue()

root.mainloop()
