import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

def load_images_from_folder(base_path, categories, img_size=(64,64)):
    X = []
    y = []
    for label in categories:
        folder_path = os.path.join(base_path, label)
        print(f"Loading category: {label}")
        for filename in os.listdir(folder_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(folder_path, filename)
                img = Image.open(img_path).convert('RGB')
                img = img.resize(img_size)
                img_array = np.array(img) / 255.0
                img_flat = img_array.flatten()
                X.append(img_flat)
                y.append(label)
    return np.array(X), np.array(y)

 
base_path = 'dataset2'  
categories = ['Apple', 'grapes', 'strawberry']


X, y = load_images_from_folder(base_path, categories)


le = LabelEncoder()
y_encoded = le.fit_transform(y)


X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)


models = {
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "MLPClassifier": MLPClassifier(hidden_layer_sizes=(128,64), max_iter=300, random_state=42)
}

# train and evaluate each model
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"\n🔹 {name} Results:")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    
    # draw decision tree if applicable
    if name == "Decision Tree":
        plt.figure(figsize=(15,10))
        plot_tree(model,
                feature_names=None,   
                class_names=le.classes_,
                filled=True,
                rounded=True,
                fontsize=10,
                max_depth=3)          
        plt.title("Decision Tree Visualization (Simplified)")
        plt.show()
