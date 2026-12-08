import os
import sys
import threading
import queue
import subprocess

# =====================================
# 1. Tcl / Tk Settings
# =====================================

os.environ["TCL_LIBRARY"] = (
    r"C:\Users\alray\AppData\Local\Programs\Python\Python313\tcl\tcl8.6"
)
os.environ["TK_LIBRARY"] = (
    r"C:\Users\alray\AppData\Local\Programs\Python\Python313\tk\tk8.6"
)

import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np

# =====================================
# 2. Project Settings
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "flower_shop_web/flower_model.keras")
HOME_PATH = os.path.join(BASE_DIR, "home.py")

IMAGE_SIZE = (180, 180)

# IMPORTANT:
# Must match the class order used during training.

FLOWER_NAMES = [
    "Rose",
    "Iris Setosa",
    "Sunflower",
    "Tulip",
    "Iris Versicolor",
    "Iris Virginica"
]

BG = "#f4f8f2"
GREEN = "#52745a"
PURPLE = "#9370a0"
WHITE = "#ffffff"

model = None
selected_image = None
photo_reference = None
analysis_running = False

task_queue = queue.Queue()

# =====================================
# 3. Main Window
# =====================================

root = tk.Tk()
root.title("Dataset & Accuracy")
root.geometry("1100x700")
root.resizable(False, False)
root.configure(bg=BG)

root.grid_rowconfigure(0, weight=0)
root.grid_rowconfigure(1, weight=1)
root.grid_rowconfigure(2, weight=0)
root.grid_columnconfigure(0, weight=1)

# =====================================
# 4. Back to Home Function (Moved Up)
# =====================================

def back_to_home():

    if not os.path.exists(HOME_PATH):

        messagebox.showerror(
            "Error",
            "home.py was not found!",
            parent=root
        )

        return

    root.destroy()

    subprocess.Popen(
        [sys.executable, HOME_PATH],
        cwd=BASE_DIR
    )

# =====================================
# 5. Header (With Back Button on Top Left)
# =====================================

header = tk.Frame(root, bg=BG, height=85)
header.grid(row=0, column=0, sticky="ew")
header.grid_propagate(False)

# زر العودة في أعلى يسار الشاشة
back_button = tk.Button(
    header,
    text="← Back to Home",
    command=back_to_home,
    font=("Arial", 10, "bold"),
    bg="#789b7d",
    fg=WHITE,
    activebackground="#668b6c",
    activeforeground=WHITE,
    relief="flat",
    cursor="hand2"
)
back_button.place(x=18, y=15, width=140, height=36)

tk.Label(
    header,
    text="Dataset & Image Analysis",
    font=("Arial", 22, "bold"),
    bg=BG,
    fg=GREEN
).place(relx=0.5, y=8, anchor="n")

tk.Label(
    header,
    text="Explore flower images using Artificial Intelligence",
    font=("Arial", 11),
    bg=BG,
    fg="#718477"
).place(relx=0.5, y=42, anchor="n")

status_label = tk.Label(
    header,
    text="Loading AI Model...",
    font=("Arial", 10, "bold"),
    bg=BG,
    fg=PURPLE
)

status_label.place(relx=0.5, y=63, anchor="n")

# =====================================
# 6. Content Area
# =====================================

content = tk.Frame(root, bg=BG)

content.grid(
    row=1,
    column=0,
    sticky="nsew",
    padx=18,
    pady=2
)

content.grid_propagate(False)

content.grid_columnconfigure(0, weight=0, minsize=330)
content.grid_columnconfigure(1, weight=1)
content.grid_rowconfigure(0, weight=1)

# =====================================
# 7. Left Panel
# =====================================

left_frame = tk.Frame(
    content,
    bg=WHITE,
    width=330
)

left_frame.grid(
    row=0,
    column=0,
    sticky="nsew",
    padx=(0, 12)
)

left_frame.grid_propagate(False)

tk.Label(
    left_frame,
    text="Selected Image",
    font=("Arial", 14, "bold"),
    bg=WHITE,
    fg=GREEN
).place(
    x=0,
    y=10,
    width=330,
    height=28
)

# =====================================
# 8. Image Preview
# =====================================

preview_frame = tk.Frame(
    left_frame,
    bg="#edf3ec",
    width=290,
    height=210
)

preview_frame.place(
    x=20,
    y=42,
    width=290,
    height=210
)

preview_frame.pack_propagate(False)

image_label = tk.Label(
    preview_frame,
    text="Choose a flower image",
    font=("Arial", 12),
    bg="#edf3ec",
    fg=GREEN,
    anchor="center",
    justify="center"
)

image_label.place(
    x=10,
    y=10,
    width=270,
    height=190
)

# =====================================
# 9. Image Information
# =====================================

tk.Label(
    left_frame,
    text="Image Information",
    font=("Arial", 13, "bold"),
    bg=WHITE,
    fg=GREEN
).place(
    x=20,
    y=265,
    width=290,
    height=24
)

info_label = tk.Label(
    left_frame,
    text="No image selected",
    font=("Arial", 10),
    bg=WHITE,
    fg="#555555",
    justify="left",
    anchor="nw",
    wraplength=280
)

info_label.place(
    x=25,
    y=295,
    width=280,
    height=130
)

# =====================================
# 10. Right Panel
# =====================================

right_frame = tk.Frame(
    content,
    bg=BG
)

right_frame.grid(
    row=0,
    column=1,
    sticky="nsew"
)

right_frame.grid_propagate(False)

right_frame.grid_columnconfigure(0, weight=1)
right_frame.grid_rowconfigure(3, weight=1)

tk.Label(
    right_frame,
    text="AI Prediction Result",
    font=("Arial", 16, "bold"),
    bg=BG,
    fg=GREEN
).grid(
    row=0,
    column=0,
    pady=(6, 4)
)

prediction_label = tk.Label(
    right_frame,
    text="Choose an image to begin",
    font=("Arial", 14, "bold"),
    bg=BG,
    fg=PURPLE
)

prediction_label.grid(
    row=1,
    column=0,
    pady=4
)

confidence_label = tk.Label(
    right_frame,
    text="Confidence: --",
    font=("Arial", 11),
    bg=BG,
    fg=GREEN
)

confidence_label.grid(
    row=2,
    column=0,
    pady=2
)

# =====================================
# 11. Chart
# =====================================

chart_section = tk.Frame(
    right_frame,
    bg=BG
)

chart_section.grid(
    row=3,
    column=0,
    sticky="nsew",
    padx=5,
    pady=2
)

chart_section.grid_rowconfigure(1, weight=1)
chart_section.grid_columnconfigure(0, weight=1)

tk.Label(
    chart_section,
    text="Prediction Probability by Flower Class",
    font=("Arial", 12, "bold"),
    bg=BG,
    fg=GREEN
).grid(
    row=0,
    column=0,
    pady=(2, 5)
)

chart_canvas = tk.Canvas(
    chart_section,
    bg=WHITE,
    highlightthickness=1,
    highlightbackground="#dce7dc",
    height=240
)

chart_canvas.grid(
    row=1,
    column=0,
    sticky="nsew"
)

chart_canvas.create_text(
    330,
    120,
    text="Choose an image to view results",
    fill="#888888",
    font=("Arial", 11)
)

# =====================================
# 12. Chart Drawing
# =====================================

def draw_chart(probabilities):

    chart_canvas.delete("all")
    chart_canvas.update_idletasks()

    chart_width = max(
        chart_canvas.winfo_width(),
        400
    )

    label_width = 145
    right_space = 65

    bar_width = max(
        chart_width - label_width - right_space,
        100
    )

    colors = [
        "#83a98b",
        "#9db99c",
        "#b5cba9",
        "#d5b6a5",
        "#e2c68d",
        "#b8a3c7"
    ]

    for i, name in enumerate(FLOWER_NAMES):

        y = 18 + i * 38
        value = float(probabilities[i]) * 100

        filled_width = bar_width * value / 100

        chart_canvas.create_text(
            label_width - 8,
            y + 9,
            text=name,
            anchor="e",
            font=("Arial", 9, "bold"),
            fill="#526b56"
        )

        chart_canvas.create_rectangle(
            label_width,
            y,
            label_width + bar_width,
            y + 19,
            fill="#edf1ed",
            outline=""
        )

        chart_canvas.create_rectangle(
            label_width,
            y,
            label_width + filled_width,
            y + 19,
            fill=colors[i],
            outline=""
        )

        chart_canvas.create_text(
            label_width + bar_width + 8,
            y + 9,
            text=f"{value:.2f}%",
            anchor="w",
            font=("Arial", 9, "bold"),
            fill="#526b56"
        )

# =====================================
# 13. Choose Image
# =====================================

def choose_image():

    global selected_image, photo_reference

    path = filedialog.askopenfilename(
        parent=root,
        title="Choose Flower Image",
        initialdir=BASE_DIR,
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp")
        ]
    )

    if not path:
        return

    try:

        with Image.open(path) as original:

            width, height = original.size
            file_type = original.format or "Unknown"
            image = original.convert("RGB")

        selected_image = path

        target_width = 270
        target_height = 190

        preview = image.copy()

        original_ratio = preview.width / preview.height
        target_ratio = target_width / target_height

        if original_ratio > target_ratio:

            new_height = target_height
            new_width = int(new_height * original_ratio)

        else:

            new_width = target_width
            new_height = int(new_width / original_ratio)

        preview = preview.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS
        )

        left = (new_width - target_width) // 2
        top = (new_height - target_height) // 2

        preview = preview.crop((
            left,
            top,
            left + target_width,
            top + target_height
        ))

        photo_reference = ImageTk.PhotoImage(preview)

        image_label.configure(
            image=photo_reference,
            text=""
        )

        image_label.image = photo_reference

        file_size = os.path.getsize(path) / 1024

        info_label.configure(
            text=(
                f"File Name: {os.path.basename(path)}\n"
                f"Width: {width} pixels\n"
                f"Height: {height} pixels\n"
                f"File Type: {file_type}\n"
                f"File Size: {file_size:.2f} KB"
            )
        )

        prediction_label.configure(
            text="Image selected successfully",
            fg=PURPLE
        )

        confidence_label.configure(
            text="Confidence: --"
        )

        chart_canvas.delete("all")

        chart_canvas.create_text(
            330,
            120,
            text="Click Analyze Image to see results",
            fill="#888888",
            font=("Arial", 11)
        )

        analyze_button.configure(
            state="normal" if model is not None else "disabled",
            text="Analyze Image"
        )

    except Exception as error:

        messagebox.showerror(
            "Image Error",
            str(error),
            parent=root
        )


# =====================================
# 14. Choose Image Button
# =====================================

choose_button = tk.Button(
    left_frame,
    text="Choose Image",
    command=choose_image,
    font=("Arial", 11, "bold"),
    bg="#789b7d",
    fg=WHITE,
    activebackground="#668b6c",
    activeforeground=WHITE,
    relief="flat",
    cursor="hand2"
)

choose_button.place(
    x=35,
    y=445,
    width=260,
    height=44
)

# =====================================
# 15. Prediction Worker
# =====================================

def prediction_worker(image_array):

    try:

        print("Prediction started")

        predictions = model.predict(
            image_array,
            verbose=0
        )[0]

        print("Prediction completed:", predictions)

        task_queue.put(
            ("prediction_ready", predictions.tolist())
        )

    except Exception as error:

        print("PREDICTION ERROR:", repr(error))

        task_queue.put(
            ("prediction_error", str(error))
        )

# =====================================
# 16. Analyze Image Function
# =====================================

def analyze_image():

    global analysis_running

    if selected_image is None:

        messagebox.showwarning(
            "Choose Image",
            "Please choose an image first.",
            parent=root
        )

        return

    if model is None:

        messagebox.showinfo(
            "Please Wait",
            "The AI model is still loading.",
            parent=root
        )

        return

    if analysis_running:
        return

    try:

        with Image.open(selected_image) as original:

            image = original.convert("RGB").resize(
                IMAGE_SIZE,
                Image.Resampling.LANCZOS
            )

        image_array = np.array(
            image,
            dtype=np.float32
        )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        analysis_running = True

        analyze_button.configure(
            state="disabled",
            text="Analyzing..."
        )

        prediction_label.configure(
            text="AI is analyzing the image...",
            fg=PURPLE
        )

        confidence_label.configure(
            text="Please wait..."
        )

        chart_canvas.delete("all")

        chart_canvas.create_text(
            330,
            120,
            text="AI is analyzing your image...",
            fill=PURPLE,
            font=("Arial", 12, "bold")
        )

        threading.Thread(
            target=prediction_worker,
            args=(image_array,),
            daemon=True
        ).start()

    except Exception as error:

        analysis_running = False

        analyze_button.configure(
            state="normal",
            text="Analyze Image"
        )

        messagebox.showerror(
            "Analysis Error",
            str(error),
            parent=root
        )

# =====================================
# 17. Analyze Image Button
# =====================================

analyze_button = tk.Button(
    right_frame,
    text="Analyze Image",
    command=analyze_image,
    font=("Arial", 11, "bold"),
    bg=PURPLE,
    fg=WHITE,
    activebackground="#80608e",
    activeforeground=WHITE,
    width=28,
    height=1,
    relief="flat",
    state="disabled",
    cursor="hand2"
)

analyze_button.grid(
    row=4,
    column=0,
    pady=(10, 8),
    ipadx=20,
    ipady=8
)

# =====================================
# 18. Load Model
# =====================================

def load_model_worker():

    try:

        import tensorflow as tf

        if not os.path.exists(MODEL_PATH):

            raise FileNotFoundError(
                "flower_model.keras was not found!"
            )

        print("Loading AI model...")

        loaded_model = tf.keras.models.load_model(
            MODEL_PATH
        )

        print("Model loaded successfully!")

        task_queue.put(
            ("model_ready", loaded_model)
        )

    except Exception as error:

        print("MODEL ERROR:", repr(error))

        task_queue.put(
            ("model_error", str(error))
        )

# =====================================
# 19. Process Tasks
# =====================================

def check_tasks():

    global model, analysis_running

    try:

        while True:

            task = task_queue.get_nowait()

            if task[0] == "model_ready":

                model = task[1]

                status_label.configure(
                    text="✓ AI Model Loaded Successfully",
                    fg="#548b62"
                )

                if selected_image is not None:

                    analyze_button.configure(
                        state="normal"
                    )

            elif task[0] == "model_error":

                status_label.configure(
                    text="Model loading failed",
                    fg="red"
                )

                analyze_button.configure(
                    state="disabled"
                )

                messagebox.showerror(
                    "Model Error",
                    task[1],
                    parent=root
                )

            elif task[0] == "prediction_ready":

                analysis_running = False

                probabilities = np.array(
                    task[1],
                    dtype=float
                )

                if (
                    len(probabilities) != len(FLOWER_NAMES)
                    or not np.all(np.isfinite(probabilities))
                ):

                    raise ValueError(
                        "Model output does not match six flower classes."
                    )

                best_index = int(np.argmax(probabilities))

                best_name = FLOWER_NAMES[best_index]

                confidence = (
                    float(probabilities[best_index]) * 100
                )

                prediction_label.configure(
                    text=f"Predicted Flower: {best_name}",
                    fg=GREEN
                )

                confidence_label.configure(
                    text=f"Confidence: {confidence:.2f}%"
                )

                draw_chart(probabilities)

                analyze_button.configure(
                    state="normal",
                    text="Analyze Image"
                )

            elif task[0] == "prediction_error":

                analysis_running = False

                analyze_button.configure(
                    state="normal",
                    text="Analyze Image"
                )

                prediction_label.configure(
                    text="Analysis failed",
                    fg="red"
                )

                messagebox.showerror(
                    "Prediction Error",
                    task[1],
                    parent=root
                )

    except queue.Empty:
        pass

    except Exception as error:

        analysis_running = False

        analyze_button.configure(
            state="normal",
            text="Analyze Image"
        )

        messagebox.showerror(
            "Display Error",
            str(error),
            parent=root
        )

    if root.winfo_exists():

        root.after(
            100,
            check_tasks
        )

# =====================================
# 20. Permanent Footer (Developer Name Only)
# =====================================

footer = tk.Frame(
    root,
    bg=BG,
    height=30
)

footer.grid(
    row=2,
    column=0,
    sticky="ew"
)

footer.grid_propagate(False)

tk.Label(
    footer,
    text="Developed by: Al-rayyan hamed al-bahri",
    font=("Arial", 9, "bold"),
    bg=BG,
    fg=GREEN
).pack(pady=4)

# =====================================
# 21. Start Application
# =====================================

threading.Thread(
    target=load_model_worker,
    daemon=True
).start()

root.after(
    100,
    check_tasks
)

root.protocol(
    "WM_DELETE_WINDOW",
    back_to_home
)

root.mainloop()