import tkinter as tk
from PIL import Image, ImageDraw, ImageOps
import numpy as np

class DrawingCanvas(tk.Canvas):
    def __init__(self, parent, width, height, bg="white"):
        super().__init__(parent, width=width, height=height, bg=bg)
        self.bind("<B1-Motion>", self.draw)
        self.bind("<ButtonRelease-1>", self.reset)
        self.old_x = None
        self.old_y = None

        self.image = Image.new("L", (width, height), color=255)
        self.draw_image = ImageDraw.Draw(self.image)

    def draw(self, event):
        if self.old_x and self.old_y:
            self.create_line(self.old_x, self.old_y, event.x, event.y, width=10, fill="black", capstyle=tk.ROUND)
            self.draw_image.line([self.old_x, self.old_y, event.x, event.y], fill=0, width=10)
        self.old_x, self.old_y = event.x, event.y

    def reset(self, event):
        self.old_x, self.old_y = None, None

    def clear(self):
        self.delete("all")
        self.image = Image.new("L", self.image.size, color=255)
        self.draw_image = ImageDraw.Draw(self.image)

    def get_image_array(self):
        img_resized = self.image.resize((28, 28))
        img_inverted = ImageOps.invert(img_resized)
        arr = np.array(img_inverted) / 255.0
        return arr.reshape(1, 28, 28, 1)
