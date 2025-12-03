# src/realtime_node.py

import pyaudio
import numpy as np
import joblib
import threading
import queue
import time
import tkinter as tk
from tkinter import ttk

from features import extract_features

MODEL_PATH = "../models/acoustic_svm.pkl"

SR = 16000
FRAME_DURATION = 0.5        # seconds per frame for buffering
FRAME_SIZE = int(SR * FRAME_DURATION)
CHANNELS = 1
FORMAT = pyaudio.paInt16

CRITICAL_CLASSES = ["siren", "scream", "impact"]   # tweak for presentation
ALERT_THRESHOLD = 0.70

class AcousticNodeGUI:
    def __init__(self, root, classes):
        self.root = root
        self.root.title("Real-Time Acoustic Incident Detection Node")

        self.status_label = tk.Label(root, text="Status: INITIALIZING",
                                     font=("Segoe UI", 16, "bold"),
                                     fg="black")
        self.status_label.pack(pady=10)

        self.alert_label = tk.Label(root, text="No alerts",
                                    font=("Segoe UI", 14))
        self.alert_label.pack(pady=5)

        # Probabilities table
        self.tree = ttk.Treeview(root, columns=("class", "prob"), show="headings", height=len(classes))
        self.tree.heading("class", text="Class")
        self.tree.heading("prob", text="Probability")
        self.tree.column("class", width=150)
        self.tree.column("prob", width=120)
        self.tree.pack(pady=10)

        for c in classes:
            self.tree.insert("", tk.END, values=(c, "0.00"))

        # Log box
        self.log = tk.Text(root, height=8, width=50, state="disabled")
        self.log.pack(pady=10)

        self.classes = classes

    def update_probs(self, probs):
        # probs: dict {class: prob}
        for i, c in enumerate(self.classes):
            p = probs.get(c, 0.0)
            self.tree.set(self.tree.get_children()[i], "prob", f"{p:.2f}")

    def set_status(self, text, alert=False):
        if alert:
            self.status_label.config(text=text, fg="red")
        else:
            self.status_label.config(text=text, fg="green")

    def log_event(self, text):
        self.log.config(state="normal")
        self.log.insert(tk.END, text + "\n")
        self.log.see(tk.END)
        self.log.config(state="disabled")


class RealTimeAcousticNode:
    def __init__(self, model_path):
        self.model = joblib.load(model_path)
        self.classes = list(self.model.classes_)
        self.audio_interface = pyaudio.PyAudio()
        self.buffer = np.array([], dtype=np.int16)
        self.audio_queue = queue.Queue()

        # Tkinter GUI
        self.root = tk.Tk()
        self.gui = AcousticNodeGUI(self.root, self.classes)

        # Audio stream in separate thread
        self.stream = self.audio_interface.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=SR,
            input=True,
            frames_per_buffer=1024,
            stream_callback=self._callback
        )

        self.stream.start_stream()

        # Start processing loop
        self.root.after(100, self.process_loop)

    def _callback(self, in_data, frame_count, time_info, status):
        data = np.frombuffer(in_data, dtype=np.int16)
        self.audio_queue.put(data)
        return (None, pyaudio.paContinue)

    def process_loop(self):
        # Pull from queue, build 1-second chunks
        while not self.audio_queue.empty():
            chunk = self.audio_queue.get()
            self.buffer = np.concatenate((self.buffer, chunk))

        if len(self.buffer) >= FRAME_SIZE:
            frame = self.buffer[:FRAME_SIZE]
            self.buffer = self.buffer[FRAME_SIZE:]

            # Convert to float
            y = frame.astype(np.float32) / 32768.0

            feat = extract_features(y, SR).reshape(1, -1)

            # Predict
            probs = self.model.predict_proba(feat)[0]
            pred_idx = np.argmax(probs)
            pred_class = self.model.classes_[pred_idx]
            prob = probs[pred_idx]

            prob_dict = {cls: p for cls, p in zip(self.model.classes_, probs)}
            self.gui.update_probs(prob_dict)

            # Decision + logging
            ts = time.strftime("%H:%M:%S")
            if (pred_class in CRITICAL_CLASSES) and (prob >= ALERT_THRESHOLD):
                self.gui.set_status(f"ALERT: {pred_class.upper()} ({prob:.2f})", alert=True)
                self.gui.log_event(f"{ts} - ALERT: {pred_class} ({prob:.2f})")
            else:
                self.gui.set_status("Status: NORMAL", alert=False)

        # Schedule next check
        self.root.after(100, self.process_loop)

    def run(self):
        self.gui.set_status("Status: LISTENING", alert=False)
        try:
            self.root.mainloop()
        finally:
            self.stream.stop_stream()
            self.stream.close()
            self.audio_interface.terminate()

if __name__ == "__main__":
    node = RealTimeAcousticNode(MODEL_PATH)
    node.run()
