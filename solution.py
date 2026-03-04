from sklearn.datasets import load_iris
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
# Models
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay

from sklearn.metrics import precision_score, recall_score, f1_score


# 1- Load and Explore the Dataset
dataset= load_iris()
X= dataset.data
y= dataset.target
print("Shape of X:", X.shape)
print("Number of classes:",len(np.unique(y)))
# Class distribution
unique, counts = np.unique(y, return_counts=True)
print("Class distribution:")
for u, c in zip(unique, counts):
    print(f"{dataset.target_names[u]}: {c}")

#  2- Split the Dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
 random_state=42,stratify=y)

# 3- Train the Following Models :KNN, SVM, Logistic Regression, Decision Tree
results = []
print("______________________________")
# knn
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train,y_train)
y_pred_knn= knn.predict(X_test)

accuracy_knn= accuracy_score(y_test, y_pred_knn)
print("KNN Accuracy:", accuracy_knn)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred_knn))
print("Confusion Matrix:\n")
ConfusionMatrixDisplay.from_predictions(y_test, y_pred_knn)
plt.show()


precision_knn = precision_score(y_test, y_pred_knn, average='macro')
recall_knn = recall_score(y_test, y_pred_knn, average='macro')
f1_knn = f1_score(y_test, y_pred_knn, average='macro')
    
results.append(["KNN", precision_knn, recall_knn, f1_knn, accuracy_knn])
print("______________________________")

# SVM
svm = SVC(kernel="rbf", C=5.0, gamma="scale")
svm.fit(X_train, y_train)
y_pred_svm = svm.predict(X_test)

accuracy_svm= accuracy_score(y_test, y_pred_svm)
print("SVM Accuracy:",accuracy_svm)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred_svm))
print("Confusion Matrix:\n")
ConfusionMatrixDisplay.from_predictions(y_test, y_pred_svm)
plt.show()

 
precision_svm = precision_score(y_test, y_pred_svm, average='macro') 
recall_svm = recall_score(y_test, y_pred_svm, average='macro')
f1_svm = f1_score(y_test, y_pred_svm, average='macro')
    
results.append(["SVM", precision_svm, recall_svm, f1_svm, accuracy_svm])
print("______________________________")

#Logistic Regression
logreg = LogisticRegression(max_iter=4000)
logreg.fit(X_train, y_train)
y_pred_log = logreg.predict(X_test)

accuracy_LR= accuracy_score(y_test, y_pred_log)
print("LogReg Accuracy:",accuracy_LR)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred_log))
print("Confusion Matrix:\n")
ConfusionMatrixDisplay.from_predictions(y_test, y_pred_log)
plt.show()

precision_LR = precision_score(y_test, y_pred_log, average='macro') 
recall_LR = recall_score(y_test, y_pred_log, average='macro')
f1_LR = f1_score(y_test, y_pred_log, average='macro')
    
results.append(["LogReg", precision_LR, recall_LR, f1_LR, accuracy_LR])
print("______________________________")

# Decision Tree
tree = DecisionTreeClassifier(max_depth=10, random_state=42)
tree.fit(X_train, y_train)
y_pred_tree = tree.predict(X_test)

accuracy_tree= accuracy_score(y_test, y_pred_tree)
print("Tree Accuracy:", accuracy_tree)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred_tree))
print("Confusion Matrix:\n")
ConfusionMatrixDisplay.from_predictions(y_test, y_pred_tree)
plt.show()

precision_tree = precision_score(y_test, y_pred_tree, average='macro') 
recall_tree = recall_score(y_test, y_pred_tree, average='macro')
f1_tree = f1_score(y_test, y_pred_tree, average='macro')
    
results.append(["Tree", precision_tree, recall_tree, f1_tree, accuracy_tree])

print("______________________________")
print("\nComparison Table\n")
print("Model| Precision | Recall | F1-score | Accuracy")
for row in results:
    print(f"{row[0]}  |{round(row[1], 4)}  |{round(row[2], 4)}  |{round(row[3], 4)}  |{round(row[4], 4)}")
    print("-" * 40)
print("______________________________")
print("\nResults Analysis\n")
print("- KNN and SVM achieved 100% accuracy because the dataset is small and well-structured.")
print("- Logistic Regression scored slightly lower (96.6%) because it assumes linear decision boundaries, so some overlap between Versicolor and Virginica caused minor misclassifications.")
print("- Decision Tree had the lowest accuracy (93.3%).")
print("the results show that models like KNN and SVM perform best on datasets with well-separated classes, while models with linear assumptions or tree-based boundaries may struggle slightly when classes overlap.")
    
    



 

