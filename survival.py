import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
# Import titanic.csv

print("Pandas version:", pd.__version__)
print("NumPy version:", np.__version__)

data=pd.read_csv("titanic.csv")

data.head()    #help to see the first few rows of the dataset
data.info()    #row and column info
               #check for missing values and data types

data = data[['name ','cabin','Survived', 'Pclass', 'Sex', 'Age', 'Fare', 'Embarked']]

#fill missing age with median age
data['Age'].fillna(data['Age'].median(), inplace=True)

#fill missing embarked with common value
data['Embarked'].fillna(data['Embarked'].mode()[0], inplace=True)

encoder=LabelEncoder()
data['Sex']=encoder.fit_transform(data['Sex'])
data['Embarked']=encoder.fit_transform(data['Embarked' ])

#drop survived column
x=data.drop('Survived', axis=1)
y=data['Survived']

#train test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

