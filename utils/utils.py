from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model('saved_models/cnn_model.h5')
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
X_test = X_test / 255.0
class_names = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
        
predictions = model.predict(X_test)

def dataset_vizualization(num_images=25):
    plt.figure(figsize=(10, 10))
    for i in range(num_images):
        plt.subplot(5, 5, i + 1)
        plt.xticks([])
        plt.yticks([])
        plt.grid(False)
        plt.imshow(X_test[i], cmap=plt.cm.binary)
        plt.xlabel(class_names[y_test[i]])
    plt.show()

def plot_confusion_matrix():
    y_pred = np.argmax(predictions, axis=1)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names,
                    yticklabels=class_names)
    plt.ylabel('True Label')
    plt.xlabel('Prediction Label')
    plt.title('Confusion Matrix')
    plt.show()