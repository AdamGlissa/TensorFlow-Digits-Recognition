import tkinter as tk
from gui import logic
from gui import canvas_draw

class Application:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Digit Recognizer")
        self.root.geometry("1080x720")
        
        self.train_button = tk.Button(self.root, text="Train Model", command=self.training).pack(pady=20)
        self.evaluate_button = tk.Button(self.root, text="Evaluate Model", command=logic.train).pack(pady=20)
        
        self.canvas = canvas_draw.DrawingCanvas(self.root, width=280, height=280, bg="white")
        self.canvas.pack(pady=20)
        
        btn_frame = tk.Frame(self.root)
        btn_frame.pack()

        tk.Button(btn_frame, text="Prédire", command=self.predict).pack(side=tk.LEFT, padx=10)
        tk.Button(btn_frame, text="Effacer", command=self.canvas.clear).pack(side=tk.LEFT, padx=10)

        self.result_label = tk.Label(self.root, text="Dessine un chiffre ci-dessus", font=("Arial", 14))
        self.result_label.pack(pady=20)
        
    def training(self):
        logic.train(epochs=10)
        
    def evaluate(self):
        logic.evaluate()
     
    def predict(self):
        img_array = self.canvas.get_image_array()
        max_index = logic.prediction(img_array).argmax()
        print(max_index)
        
    def run(self):
        self.root.mainloop()