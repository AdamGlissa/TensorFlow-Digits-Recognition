import tensorflow as tf
from data.dataset_loader import load_dataset
from models.cnn_model import create_cnn_model

def train_model(epochs=10, save_path='saved_models/cnn_model.h5'):
    (X_train, y_train), (X_test, y_test) = load_dataset(normalize=True)
    
    model = create_cnn_model(input_shape=(28, 28), num_classes=10)
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    model.fit(X_train, y_train, epochs=epochs, validation_split=0.2)
    
    model.save(save_path)
    print(f"Model saved to : {save_path}")