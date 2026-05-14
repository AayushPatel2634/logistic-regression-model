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

data = data[['survived','pclass','sex','age','fare','embarked']]

# fill missing age with median age
data['age'] = data['age'].fillna(data['age'].median())

# fill missing fare with median fare
data['fare'] = data['fare'].fillna(data['fare'].median())

# fill missing embarked with the most common value
data['embarked'] = data['embarked'].fillna(data['embarked'].mode()[0])

# drop any remaining rows with missing values
data = data.dropna()

encoder = LabelEncoder()
data['sex'] = encoder.fit_transform(data['sex'])
data['embarked'] = encoder.fit_transform(data['embarked'])

# drop survived column
x = data.drop('survived', axis=1)
y = data['survived']

# train test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)
predictions = model.predict(x_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Model: {model.__class__.__name__}, Accuracy: {accuracy:.4f}")
