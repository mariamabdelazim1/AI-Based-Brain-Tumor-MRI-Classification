# brain_tumor_gui.py

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import threading
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import io
from pathlib import Path
from brain_tumor_model import BrainTumorModel

# Reduce epochs for demo or adjust as needed
EPOCHS_BASELINE = 5
EPOCHS_TL = 3


class BrainTumorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Brain Tumor MRI Classification GUI")
        self.geometry("900x700")

        self.model_obj = None
        self.classes = []

        # Dataset folder selection
        frame1 = ttk.LabelFrame(self, text="1. Select Dataset Folder")
        frame1.pack(fill='x', padx=10, pady=5)

        self.dataset_path_var = tk.StringVar()
        ttk.Entry(frame1, textvariable=self.dataset_path_var, width=70).pack(side='left', padx=5)
        ttk.Button(frame1, text="Browse", command=self.browse_dataset).pack(side='left')

        self.classes_label = ttk.Label(self, text="Classes: None")
        self.classes_label.pack(pady=5)

        # Sample images
        samples_frame = ttk.LabelFrame(self, text="Sample Images")
        samples_frame.pack(fill='both', expand=True, padx=10, pady=5)
        self.samples_canvas = tk.Canvas(samples_frame, height=200)
        self.samples_canvas.pack(side='left', fill='both', expand=True)
        self.samples_scrollbar = ttk.Scrollbar(samples_frame, orient='horizontal', command=self.samples_canvas.xview)
        self.samples_scrollbar.pack(side='bottom', fill='x')
        self.samples_canvas.configure(xscrollcommand=self.samples_scrollbar.set)
        self.samples_inner_frame = ttk.Frame(self.samples_canvas)
        self.samples_canvas.create_window((0, 0), window=self.samples_inner_frame, anchor='nw')
        self.samples_inner_frame.bind("<Configure>", lambda e: self.samples_canvas.configure(
            scrollregion=self.samples_canvas.bbox("all")))

        # Training buttons
        train_frame = ttk.LabelFrame(self, text="2. Train Models")
        train_frame.pack(fill='x', padx=10, pady=5)

        self.btn_train_cnn = ttk.Button(train_frame, text="Train Baseline CNN", command=self.train_cnn,
                                        state='disabled')
        self.btn_train_cnn.pack(side='left', padx=5)

        self.btn_train_tl = ttk.Button(train_frame, text="Train Transfer Learning Model", command=self.train_tl,
                                       state='disabled')
        self.btn_train_tl.pack(side='left', padx=5)

        # Output log box
        output_frame = ttk.LabelFrame(self, text="Output Log")
        output_frame.pack(fill='both', expand=True, padx=10, pady=5)
        self.output_text = tk.Text(output_frame, height=10)
        self.output_text.pack(fill='both', expand=True)

        # Placeholder for plots
        self.plot_canvas = None

    def browse_dataset(self):
        folder = filedialog.askdirectory()
        if folder:
            self.dataset_path_var.set(folder)
            self.load_dataset(folder)

    def load_dataset(self, folder):
        try:
            base_path = Path(folder)
            self.model_obj = BrainTumorModel(base_path)
            self.write_output("Preparing dataset, please wait...")
            # Prepare dataset in thread to avoid freeze
            threading.Thread(target=self.prepare_dataset_thread, daemon=True).start()
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def prepare_dataset_thread(self):
        classes = self.model_obj.prepare_datasets()
        self.classes = classes
        self.write_output(f"Dataset loaded with classes: {', '.join(classes)}")
        self.update_classes_label()
        self.show_sample_images()
        # Enable buttons
        self.btn_train_cnn.config(state='normal')
        self.btn_train_tl.config(state='normal')

    def update_classes_label(self):
        self.classes_label.config(text="Classes: " + ", ".join(self.classes))

    def show_sample_images(self):
        # Clear previous images
        for widget in self.samples_inner_frame.winfo_children():
            widget.destroy()

        for cls in self.classes:
            folder = self.model_obj.base_path / cls
            imgs = list(folder.glob("*.*"))
            sample_imgs = imgs[:3] if len(imgs) >= 3 else imgs

            col_frame = ttk.Frame(self.samples_inner_frame)
            col_frame.pack(side='left', padx=5)
            ttk.Label(col_frame, text=cls).pack()

            for img_path in sample_imgs:
                pil_img = Image.open(img_path).convert("RGB").resize((100, 100))
                img_tk = ImageTk.PhotoImage(pil_img)
                lbl = ttk.Label(col_frame, image=img_tk)
                lbl.image = img_tk
                lbl.pack(pady=2)

    def write_output(self, text):
        self.output_text.insert(tk.END, text + "\n")
        self.output_text.see(tk.END)

    def train_cnn(self):
        self.write_output("Starting Baseline CNN training...")
        self.btn_train_cnn.config(state='disabled')
        self.btn_train_tl.config(state='disabled')
        threading.Thread(target=self._train_cnn_thread, daemon=True).start()

    def _train_cnn_thread(self):
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
        callbacks = [EarlyStopping(patience=3, restore_best_weights=True),
                     ReduceLROnPlateau(patience=2, factor=0.5)]
        history = self.model_obj.train_cnn(EPOCHS_BASELINE, callbacks)
        self.write_output("Baseline CNN training complete.")
        self.plot_training_history(history, "Baseline CNN Training")
        self.evaluate_model(self.model_obj.cnn_model)
        self.btn_train_cnn.config(state='normal')
        self.btn_train_tl.config(state='normal')

    def train_tl(self):
        self.write_output("Starting Transfer Learning training...")
        self.btn_train_cnn.config(state='disabled')
        self.btn_train_tl.config(state='disabled')
        threading.Thread(target=self._train_tl_thread, daemon=True).start()

    def _train_tl_thread(self):
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
        callbacks = [EarlyStopping(patience=3, restore_best_weights=True),
                     ReduceLROnPlateau(patience=2, factor=0.5)]
        history = self.model_obj.train_transfer_learning(EPOCHS_TL, callbacks)
        self.write_output("Transfer Learning training complete.")
        self.plot_training_history(history, "Transfer Learning Training")
        self.evaluate_model(self.model_obj.tl_model)
        self.btn_train_cnn.config(state='normal')
        self.btn_train_tl.config(state='normal')

    def plot_training_history(self, history, title):
        if self.plot_canvas:
            self.plot_canvas.get_tk_widget().destroy()

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(history.history['accuracy'], label='Train Accuracy')
        ax.plot(history.history['val_accuracy'], label='Val Accuracy')
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Accuracy')
        ax.legend()
        fig.tight_layout()

        self.plot_canvas = FigureCanvasTkAgg(fig, master=self)
        self.plot_canvas.draw()
        self.plot_canvas.get_tk_widget().pack(pady=10)

    def evaluate_model(self, model):
        self.write_output("Evaluating model on validation set...")
        y_true, y_pred = [], []
        val_ds = self.model_obj.val_ds_cnn if model == self.model_obj.cnn_model else self.model_obj.val_ds_tl

        for x, y in val_ds:
            preds = np.argmax(model.predict(x), axis=1)
            y_true.extend(y.numpy())
            y_pred.extend(preds)

        report = classification_report(y_true, y_pred, target_names=self.classes)
        self.write_output("Classification Report:\n" + report)

        # Plot confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', xticklabels=self.classes, yticklabels=self.classes, cmap='Blues', ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_title('Confusion Matrix')
        fig.tight_layout()

        if self.plot_canvas:
            self.plot_canvas.get_tk_widget().destroy()
        self.plot_canvas = FigureCanvasTkAgg(fig, master=self)
        self.plot_canvas.draw()
        self.plot_canvas.get_tk_widget().pack(pady=10)


if __name__ == "__main__":
    app = BrainTumorApp()
    app.mainloop()
