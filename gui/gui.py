import tkinter as tk
from tkinter import ttk
from gui import logic
from gui import canvas_draw
from utils import utils

class Application:
    def __init__(self):
        self.initialize()
        self.menu()
        self.canvas_frame()
        
    def initialize(self):
        self.root = tk.Tk()
        self.root.title("Digit Recognizer")
        self.root.geometry("720x480")
        self.root.resizable(False, False)
        self.root.configure(bg="#f0f0f0")
        
    def menu(self):
        menubar = tk.Menu(self.root)
        
        model_menu = tk.Menu(menubar, tearoff=0)
        model_menu.add_command(label="Train Model", command=self.training)
        model_menu.add_command(label="Evaluate Model", command=self.evaluate)
        menubar.add_cascade(label="Model", menu=model_menu)
        self.root.config(menu=menubar)
        
        viz_menu = tk.Menu(menubar, tearoff=0)
        viz_menu.add_command(label="Dataset Visualization", command=self.vizualize_dataset)
        viz_menu.add_command(label="Confusion Matrix", command=self.vizualize_confusion_matrix)
        menubar.add_cascade(label="Visualization", menu=viz_menu)
        self.root.config(menu=menubar)
        
    def canvas_frame(self):
        cv_frame = tk.Frame(self.root,
                            bg="#e0e0e0",
                            bd=3,
                            relief="ridge").pack()
        self.main_label = tk.Label(cv_frame,
                                   text="Write a number between 0 and 9",
                                   font=("Segoe UI", 12)).pack(pady=10)
        self.canvas = canvas_draw.DrawingCanvas(cv_frame, width=280, height=280, bg="white")
        self.canvas.pack()
        tk.Button(cv_frame, text="Predict", command=self.predict).pack(padx=10)
        tk.Button(cv_frame, text="Clear", command=self.canvas.clear).pack(padx=10)
        
    def training(self):
        logic.train()
        
    def evaluate(self):
        logic.evaluate()
        
    def vizualize_dataset(self):
        utils.dataset_vizualization()
        
    def vizualize_confusion_matrix(self):
        utils.plot_confusion_matrix()
     
    def predict(self):
        img_array = self.canvas.get_image_array()
        pred = logic.prediction(img_array).argmax()
        print(pred)
        
    def run(self):
        self.root.mainloop()