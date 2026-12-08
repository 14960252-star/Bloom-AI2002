
import os

# =========================
# Tcl and Tk Settings
# =========================

os.environ["TCL_LIBRARY"] = (
    r"C:\Users\alray\AppData\Local\Programs\Python\Python313\tcl\tcl8.6"
)
os.environ["TK_LIBRARY"] = (
    r"C:\Users\alray\AppData\Local\Programs\Python\Python313\tk\tk8.6"
)

import sys
import subprocess
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk, ImageSequence

# =========================
# Project Paths
# =========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

GIF_PATH = os.path.join(BASE_DIR, "garden_background.gif")
CLASSIFIER_PATH = os.path.join(BASE_DIR, "flower_interface.py")
ANALYSIS_PATH = os.path.join(BASE_DIR, "image_analysis.py")

# =========================
# Colors
# =========================

GREEN = "#52745a"
PURPLE = "#9370a0"
WHITE = "#ffffff"
PANEL_COLOR = "#f8fbf5"

# =========================
# Main Window
# =========================

root = tk.Tk()
root.title("Flower Classification")
root.geometry("1000x700")
root.resizable(False, False)
root.configure(bg="#eaf2e8")

# =========================
# Background
# =========================

background_label = tk.Label(
    root,
    bg="#eaf2e8",
    bd=0
)
background_label.place(
    x=0, y=0,
    width=1000,
    height=700
)

frames = []
delays = []
current_frame = 0

if os.path.exists(GIF_PATH):
    try:
        gif = Image.open(GIF_PATH)

        for frame in ImageSequence.Iterator(gif):
            picture = frame.convert("RGB")
            picture = picture.resize(
                (1000, 700),
                Image.Resampling.LANCZOS
            )

            frames.append(ImageTk.PhotoImage(picture))
            delays.append(frame.info.get("duration", 180))

    except Exception as error:
        print("Background Error:", error)


def animate_background():
    global current_frame

    if not frames:
        return

    background_label.configure(
        image=frames[current_frame]
    )

    delay = max(delays[current_frame], 150)

    current_frame = (current_frame + 1) % len(frames)

    root.after(delay, animate_background)


# =========================
# Main Panel
# =========================

main_panel = tk.Frame(
    root,
    bg=PANEL_COLOR,
    highlightbackground="#8da98e",
    highlightthickness=2,
    bd=0
)

main_panel.place(
    x=200,
    y=95,
    width=600,
    height=490
)

# =========================
# Button Style
# =========================

def create_button(parent, text, command, color, active_color):
    return tk.Button(
        parent,
        text=text,
        command=command,
        font=("Arial", 13, "bold"),
        bg=color,
        fg=WHITE,
        activebackground=active_color,
        activeforeground=WHITE,
        width=30,
        height=2,
        relief="flat",
        bd=0,
        cursor="hand2",
        takefocus=True
    )


# =========================
# Open Other Pages
# =========================

def open_page(file_path, page_name):

    if not os.path.isfile(file_path):
        messagebox.showerror(
            "File Not Found",
            f"{page_name} was not found!\n\n"
            f"Please check the project folder.",
            parent=root
        )
        return

    try:
        subprocess.Popen(
            [sys.executable, file_path],
            cwd=BASE_DIR
        )

        root.withdraw()

    except Exception as error:
        messagebox.showerror(
            "Opening Error",
            str(error),
            parent=root
        )


def open_classifier():
    open_page(CLASSIFIER_PATH, "flower_interface.py")


def open_analysis():
    open_page(ANALYSIS_PATH, "image_analysis.py")


# =========================
# Exit
# =========================

def exit_project():

    answer = messagebox.askyesno(
        "Thank You!",
        "Thank you for using Flower Classification Project!\n\n"
        "Developed by:\n"
        "Al-rayyan hamed al-bahri\n\n"
        "Do you want to exit?",
        parent=root
    )

    if answer:
        root.destroy()


# =========================
# Home Page Content
# =========================

tk.Label(
    main_panel,
    text="🌷",
    font=("Arial", 45),
    bg=PANEL_COLOR
).place(
    relx=0.5,
    y=20,
    anchor="n"
)

tk.Label(
    main_panel,
    text="Welcome to Flower Classification",
    font=("Arial", 22, "bold"),
    bg=PANEL_COLOR,
    fg=GREEN
).place(
    relx=0.5,
    y=105,
    anchor="n"
)

tk.Label(
    main_panel,
    text="Artificial Intelligence & Machine Learning",
    font=("Arial", 11),
    bg=PANEL_COLOR,
    fg="#829584"
).place(
    relx=0.5,
    y=155,
    anchor="n"
)

tk.Label(
    main_panel,
    text="Discover the beauty of flowers with AI",
    font=("Arial", 12, "italic"),
    bg=PANEL_COLOR,
    fg="#718a72"
).place(
    relx=0.5,
    y=190,
    anchor="n"
)

# =========================
# Classification Button
# =========================

create_button(
    main_panel,
    "🌸  Flower Classification",
    open_classifier,
    "#789b7d",
    "#63866a"
).place(
    relx=0.5,
    y=250,
    anchor="n"
)

# =========================
# Dataset Button
# =========================

create_button(
    main_panel,
    "📊  Dataset & Accuracy",
    open_analysis,
    PURPLE,
    "#826c98"
).place(
    relx=0.5,
    y=330,
    anchor="n"
)

# =========================
# Exit Button
# =========================

create_button(
    main_panel,
    "✕  Exit",
    exit_project,
    "#b98282",
    "#a76e6e"
).place(
    relx=0.5,
    y=410,
    anchor="n"
)

# =========================
# Developer Credit
# =========================

tk.Label(
    root,
    text="Developed by: Al-rayyan hamed al-bahri",
    font=("Arial", 10, "bold"),
    bg=PANEL_COLOR,
    fg=GREEN,
    padx=12,
    pady=5
).place(
    relx=0.5,
    y=660,
    anchor="center"
)

# =========================
# Start
# =========================

if frames:
    animate_background()

root.protocol("WM_DELETE_WINDOW", exit_project)

root.mainloop()
