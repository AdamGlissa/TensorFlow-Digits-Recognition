from training.train import train_model
from training.evaluate import evaluate_model

if __name__ == "__main__":
    train_model(epochs=10)
    evaluate_model()