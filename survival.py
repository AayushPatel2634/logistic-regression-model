import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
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
X=data.drop('Survived', axis=1)
y=data['Survived']
