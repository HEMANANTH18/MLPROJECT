import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
#using array
data=np.array([[20,20],[21,21],[22,22],[23,23]])

#using dataframes
datas={
       "Age":[21,22,23,24],
       "Sal":[20000,30000,40000,50000]}
dfs=pd.DataFrame(datas)
print(dfs)

#using csv file
df=pd.read_csv("iris.csv")
print(df.head())

#using Make Blobs

X, y = make_blobs(n_samples=100, centers=3,n_features=2, random_state=42)
df1 = pd.DataFrame(X, columns=['Feature1', 'Feature2'])
df1['Target'] = y
print(df.head())

print("Mean:\n", df.mean(numeric_only=True))
print("Median:\n", df.median(numeric_only=True))
print("Variance:\n", df.var(numeric_only=True))
print("Std Dev:\n", df.std(numeric_only=True))
print("Correlation:\n", df.corr(numeric_only=True))
print("Covariance:\n", df.cov(numeric_only=True))

# for non numerical values we use label or one hot encoding to 
# convert into numerical
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])

df = pd.get_dummies(df, columns=['City'])

#handling duplicates
df.drop_duplicates(inplace=True)
#fillna,dropna
df['Age'].fillna(df['Age'].mean(), inplace=True)
# OR drop rows
df.dropna(inplace=True)

# min max scaler for KNN and neural networks
scaler = MinMaxScaler()
df[['Age', 'Salary']] = scaler.fit_transform(df[['Age', 'Salary']])

# standard for Linear Regression Logistic Regression SVM
scaler = StandardScaler()
df[['Age', 'Salary']] = scaler.fit_transform(df[['Age', 'Salary']])

#plots
plt.hist(df['column_name'])
plt.title("Histogram")

plt.plot(df['column_name'])
plt.title("Line Plot")

plt.bar(df['column1'], df['column2'])
plt.title("Bar Plot")

sns.kdeplot(df['column_name'])
plt.show()

sns.boxplot(x=df['column_name'])
plt.show()

#distribution plot
sns.histplot(df['column_name'], kde=True)
plt.show()

sns.pairplot(df)
plt.show()

plt.scatter(df['col1'], df['col2'])
plt.show()

sns.heatmap(df.corr(), annot=True)
plt.show()

#density plot
df['column_name'].plot(kind='density')
plt.show()



