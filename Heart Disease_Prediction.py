import pandas as pd
import numpy as np
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

disease_df = pd.read_csv("framingham.csv")
print(disease_df.head())
disease_df.drop(columns=['education'],inplace=True)
disease_df.dropna(axis=0,inplace=True)

X=np.asarray(disease_df[['age','male','cigsPerDay','totChol','sysBP','glucose']])
y=np.asarray(disease_df['TenYearCHD'])
X=preprocessing.StandardScaler().fit(X).transform(X)
x_train,x_test,y_train,y_test = train_test_split(X,y,test_size=0.3,random_state=4)

plt.figure(figsize=(7,5))
sns.countplot(x='TenYearCHD',data=disease_df,palette="BuGn_r")
plt.show()

lr=LogisticRegression(class_weight='balanced')
lr.fit(x_train,y_train)
y_pred=lr.predict(x_test)

# get probability scores (not class labels)
threshold=0.40
y_prob = lr.predict_proba(x_test)[:, 1]
y_pred=lr.predict(x_test)
y_pred = (y_prob >= threshold).astype(int)

# compute ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

# compute AUC
auc_score = roc_auc_score(y_test, y_prob)
print("AUC Score:", auc_score)

# plot
plt.figure(figsize=(7,5))
plt.plot(fpr, tpr, label=f"AUC = {auc_score:.3f}")
plt.plot([0,1], [0,1], 'k--')  # random model line

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

print('Accuracy of the model is =', 
      accuracy_score(y_test, y_pred))

print("the details for confusion matrix is = ")
print(classification_report(y_test,y_pred))

cm = confusion_matrix(y_test, y_pred)
conf_matrix = pd.DataFrame(data = cm, 
                           columns = ['Predicted:0', 'Predicted:1'], 
                           index =['Actual:0', 'Actual:1'])


plt.figure(figsize = (8, 5))
sns.heatmap(conf_matrix, annot = True, fmt = 'd', cmap = "Greens")

plt.show()