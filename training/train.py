import tensorflow as tf
from data.dataset_loader import load_dataset
from models.cnn_model import create_cnn_model
import matplotlib.pyplot as plt

def train_model(epochs=10, save_path='saved_models/cnn_model.h5'):
    (X_train, y_train), (X_test, y_test) = load_dataset(normalize=True)
    
    model = create_cnn_model(input_shape=(28, 28), num_classes=10)
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    history = model.fit(X_train, y_train, epochs=epochs, validation_split=0.2)
    
    plot_learning_curves(history)
    
    model.save(save_path)
    print(f"Model saved to : {save_path}")

def plot_learning_curves(history):
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Précision entraînement')
    plt.plot(history.history['val_accuracy'], label='Précision validation')
    plt.xlabel('Epoch')
    plt.ylabel('Précision')
    plt.legend()
    plt.title('Précision durant l\'entraînement')

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Perte entraînement')
    plt.plot(history.history['val_loss'], label='Perte validation')
    plt.xlabel('Epoch')
    plt.ylabel('Perte')
    plt.legend()
    plt.title('Perte durant l\'entraînement')

    plt.tight_layout()
    plt.show()