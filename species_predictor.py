import joblib
model = joblib.load("fish_model.pkl")
weight = float(input("Enter fish weight:"))
length1 = float(input("Enter length1:"))
length2 = float(input("Enter length2:"))
length3 = float(input("Enter length3:"))
height = float(input("Enter fish height:"))
width = float(input("Enter fish width:"))
print(model.predict([[weight,length1,length2,length3,height,width]]))