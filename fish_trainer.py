import pandas as pd
import sklearn.neighbors as knn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
mydata = pd.read_csv("Fish.csv")
x = mydata[["Weight","Length1","Length2","Length3","Height","Width"]]
y = mydata[["Species"]]
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.27)
print(x_train)
print(y_train)
model = knn.KNeighborsClassifier(n_neighbors=3)
model.fit(x_train,y_train)
y_pred = model.predict(x_test)
acc = accuracy_score(y_pred,y_test)*100
print("Accuracy:",round(acc))
joblib.dump(model,"fish_model.pkl")
print("training is complete and model is created")