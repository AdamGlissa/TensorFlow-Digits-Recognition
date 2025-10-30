import tensorflow as tf
from data.dataset_loader import load_dataset

def evaluate_model(model_path='saved_models/cnn_model.h5'):
    (X_train, y_train), (X_test, y_test) = load_dataset(normalize=True)
    
    model = tf.keras.models.load_model(model_path)
    
    test_loss, test_accuracy = model.evaluate(X_test, y_test)
    print(f"Test Loss: {test_loss}")
    print(f"Test Accuracy: {test_accuracy}")
