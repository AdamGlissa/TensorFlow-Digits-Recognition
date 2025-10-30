from training.train import train_model
from training.evaluate import evaluate_model
import tensorflow as tf

def train():
    train_model(epochs=10)

def evaluate():
    evaluate_model()
    
def prediction(X_test):
    model = tf.keras.models.load_model('saved_models/cnn_model.h5')
    return model.predict(X_test)