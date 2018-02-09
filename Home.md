Welcome to the Titanic wiki!**Titanic :( for Beginner)**
 Hello Everyone....I am a newbie to  __machine learning__  and __Python__, and will be attempting to work my way through the __"Titanic: Machine Learning from Disaster dataset"__. Please consider upvoting if this is useful to you! :) .I think to work in 'Machine learning is amazing as per my consideration'. I am trying to learn more new thing in it... Please consider me if I am wrong somewhere in the code.. Please consider upvoting if this is useful to you! :) I need your support :)

**Contents**:
•Import   Libraries
 •	Data Reading 
•	Data Analysis 
•	Data    Visualization 
•	Cleaning the garbage  Data 
•	Analysis of Best Model   
 •	Creation of the Submission File 

All feedback is most welcome!!!
**1.Import   Libraries:**
  Several Python libraries such as _numpy_, _pandas_, _matplotlib_ and _seaborn_ is imported.
[In][1]:```
       import matplotlib.pyplot as plt
        from pandas import read_csv
        from pandas.plotting import scatter_matrix
        import numpy as np
        import pandas as pd
        import seaborn as sns
        import warnings
        warnings.filterwarnings('ignore')```
        
   **Data Reading:**     
   Here, we are reading the train and test data from file location
```  df_train = read_csv('D:\ML-Program\Titanic/train.csv')
 df_test = read_csv('D:\ML-Program\Titanic/test.csv')```
It is very important to know the shape  and  description of training data.It's ` scatter_matrix()` plot is also shown here..
    #shape,description ,scatter matrix plot for the training data
```
print(' Shape = ', df_train.shape)
print('\t',df_train.head())
description = df_train.describe()
print(description)
scatter_matrix(df_train)
plt.show()
```

[out][2] ` Shape =  (891, 12)`
```![enter image description here][1]
	    PassengerId  Survived  Pclass  \
0            1         0       3   
1            2         1       1   
2            3         1       3   
3            4         1       1   
4            5         0       3   

                                                Name     Sex   Age  SibSp  \
0                            Braund, Mr. Owen Harris    male  22.0      1   
1  Cumings, Mrs. John Bradley (Florence Briggs Th...  female  38.0      1   
2                             Heikkinen, Miss. Laina  female  26.0      0   
3       Futrelle, Mrs. Jacques Heath (Lily May Peel)  female  35.0      1   
4                           Allen, Mr. William Henry    male  35.0      0   

   Parch            Ticket     Fare Cabin Embarked  
0      0         A/5 21171   7.2500   NaN        S  
1      0          PC 17599  71.2833   C85        C  
2      0  STON/O2. 3101282   7.9250   NaN        S  
3      0            113803  53.1000  C123        S  
4      0            373450   8.0500   NaN        S  
       PassengerId    Survived      Pclass         Age       SibSp  \
count   891.000000  891.000000  891.000000  714.000000  891.000000   
mean    446.000000    0.383838    2.308642   29.699118    0.523008   
std     257.353842    0.486592    0.836071   14.526497    1.102743   
min       1.000000    0.000000    1.000000    0.420000    0.000000   
25%     223.500000    0.000000    2.000000   20.125000    0.000000   
50%     446.000000    0.000000    3.000000   28.000000    0.000000   
75%     668.500000    1.000000    3.000000   38.000000    1.000000   
max     891.000000    1.000000    3.000000   80.000000    8.000000   

            Parch        Fare  
count  891.000000  891.000000  
mean     0.381594   32.204208  
std      0.806057   49.693429  
min      0.000000    0.000000  
25%      0.000000    7.910400  
50%      0.000000   14.454200  
75%      0.000000   31.000000  
max      6.000000  512.329200 ```

#Data Analysis   
The feature of data set is mainly 3 types:
1)__Numerical Features__: Age (Continuous), Fare (Continuous), SibSp (Discrete), Parch (Discrete)
2)__Categorical Features__: Survived, Sex, Embarked, Pclass
3)__Alphanumeric Features__: Ticket, Cabin
`train.describe()` shows the mean ,std,count,max and all.
##some analysis point from the data.
*First of all, Age factor is very important for survival
*891 passengers are in training datasets

#Data    Visualization 
Visualization of data interprets the data  to check  whether our predictions were accurate! 
##Sex Feature
 The __female__ were most likely to be survival  than male (as they given live boats.) so this feature is key aspect of our predictions.
```sns.barplot(x='Sex', y='Survived', data=df_train)
print('Percentage of females_survived:', df_train['Survived'][df_train['Sex'] == 'female'].value_counts(normalize = True)[1]*100)
print('Percentage of males_survived:', df_train['Survived'][df_train['Sex'] == 'male'].value_counts(normalize = True)[1]*100)```
![enter image description here][2]
`Percentage of females_survived: 74.2038216561
Percentage of males_survived: 18.8908145581`

##Pclass Feature
```sns.barplot(x='Pclass', y='Survived', data=df_train)
print('Percentage of Pclass = 1_survived:', df_train['Survived'][df_train['Pclass'] == 1].value_counts(normalize = True)[1]*100)
print('Percentage of Pclass = 2_survived:', df_train['Survived'][df_train['Pclass'] == 2].value_counts(normalize = True)[1]*100)
print('Percentage of Pclass = 3_survived:', df_train['Survived'][df_train['Pclass'] == 3].value_counts(normalize = True)[1]*100)```
![enter image description here][2]
`Percentage of Pclass = 1_survived: 62.962962963
Percentage of Pclass = 2_survived: 47.2826086957
Percentage of Pclass = 3_survived: 24.2362525458`
#SibSp Feature
```sns.barplot(x='SibSp', y='Survived', data=df_train)

print('Percentage of SibSp = 0_survived:', df_train['Survived'][df_train['SibSp'] == 0].value_counts(normalize = True)[1]*100)

print('Percentage of SibSp = 1_survived:', df_train['Survived'][df_train['SibSp'] == 1].value_counts(normalize = True)[1]*100)

print('Percentage of SibSp = 2_survived:', df_train['Survived'][df_train['SibSp'] == 2].value_counts(normalize = True)[1]*100)```
![enter image description here][3]
`Percentage of SibSp = 0_survived: 34.5394736842
Percentage of SibSp = 1_survived: 53.5885167464
Percentage of SibSp = 2_survived: 46.4285714286`

##Parch Feature
```sns.barplot(x='Parch', y='Survived', data=df_train)```
![enter image description here][3]
##Age Feature
```df_train['Age'] = df_train['Age'].fillna(-0.5)
df_test['Age'] = df_test['Age'].fillna(-0.5)
bins = [-1, 0, 5, 12, 18, 24, 35, 60, np.inf]
labels = ['Unknown', 'Baby', 'Child', 'Teenager', 'Student', 'Young Adult', 'Adult', 'Senior']
df_train['AgeGroup'] = pd.cut(df_train['Age'], bins, labels = labels)
df_test['AgeGroup'] = pd.cut(df_test['Age'], bins, labels = labels)
sns.barplot(x='AgeGroup', y='Survived', data=df_train)```
![enter image description here][4]
##Cabin Feature
 ```df_train['CabinBool'] = (df_train['Cabin'].notnull().astype('int'))
df_test['CabinBool'] = (df_test['Cabin'].notnull().astype('int'))
print('Percentage of CabinBool = 1_survived:', df_train['Survived'][df_train['CabinBool'] == 1].value_counts(normalize = True)[1]*100)
print('Percentage of CabinBool = 0_survived:', df_train['Survived'][df_train['CabinBool'] == 0].value_counts(normalize = True)[1]*100)
sns.barplot(x='CabinBool', y='Survived', data=df_train)
```
![enter image description here][5]
#**Cleaning the   Data**
##Test_data:
```print(df_test.describe())```

 Drop  the Cabin Feature and Ticket Feature  from test and train data
```df_train = df_train.drop(['Cabin'], axis = 1)
df_test = df_test.drop(['Cabin'], axis = 1)
df_train = df_train.drop(['Ticket'], axis = 1)
df_test = df_test.drop(['Ticket'], axis = 1)```

#Embarked feature
```print('Number of people embarking in Southampton (S):')
southampton = df_train[df_train['Embarked'] == 'S'].shape[0]
print('Number of people embarking in Cherbourg (C):')
cherbourg = df_train[df_train['Embarked'] == 'C'].shape[0]
print('Number of people embarking in Queenstown (Q):')
queenstown = df_train[df_train['Embarked'] == 'Q'].shape[0]
df_train = df_train.fillna({'Embarked': 'S'})```
` Number of people embarking in Southampton (S):
644
Number of people embarking in Cherbourg (C):
168
Number of people embarking in Queenstown (Q):
77`

#Age Feature
``` combine = [df_train, df_test]
for dataset in combine:
    dataset['Title'] = dataset.Name.str.extract(' ([A-Za-z]+)\.', expand=False)
pd.crosstab(df_train['Title'], df_train['Sex'])```
``` for dataset in combine:
    dataset['Title'] = dataset['Title'].replace(['Lady', 'Capt', 'Col',
    'Don', 'Dr', 'Major', 'Rev', 'Jonkheer', 'Dona'], 'Rare')
    dataset['Title'] = dataset['Title'].replace(['Countess', 'Lady', 'Sir'], 'Royal')
    dataset['Title'] = dataset['Title'].replace('Mlle', 'Miss')
    dataset['Title'] = dataset['Title'].replace('Ms', 'Miss')
    dataset['Title'] = dataset['Title'].replace('Mme', 'Mrs')
df_train[['Title', 'Survived']].groupby(['Title'], as_index=False).mean()```
`    Title  Survived
0  Master  0.575000
1    Miss  0.702703
2      Mr  0.156673
3     Mrs  0.793651
4    Rare  0.285714
5   Royal  1.000000`
``` title_mapping = {"Mr": 1, "Miss": 2, "Mrs": 3, "Master": 4, "Royal": 5, "Rare": 6}
for dataset in combine:
    dataset['Title'] = dataset['Title'].map(title_mapping)
    dataset['Title'] = dataset['Title'].fillna(0)
df_train.head()```

   
``` mr_age = df_train[df_train['Title'] == 1]['AgeGroup'].mode() 
miss_age = df_train[df_train['Title'] == 2]['AgeGroup'].mode() 
mrs_age = df_train[df_train['Title'] == 3]['AgeGroup'].mode() 
master_age = df_train[df_train['Title'] == 4]['AgeGroup'].mode() 
royal_age = df_train[df_train['Title'] == 5]['AgeGroup'].mode() 
rare_age = df_train[df_train['Title'] == 6]['AgeGroup'].mode() 
age_title_mapping = {1: 'Young Adult', 2: 'Student', 3: 'Adult', 4: 'Baby', 5: 'Adult', 6: 'Adult'}
for x in range(len(df_train['AgeGroup'])):
    if df_train['AgeGroup'][x] == 'Unknown':
        df_train['AgeGroup'][x] = age_title_mapping[df_train['Title'][x]]
 for x in range(len(df_test['AgeGroup'])):
    if df_test['AgeGroup'][x] == 'Unknown':
        df_test['AgeGroup'][x] = age_title_mapping[df_test['Title'][x]]
age_mapping = {'Baby': 1, 'Child': 2, 'Teenager': 3, 'Student': 4, 'Young Adult': 5, 'Adult': 6, 'Senior': 7}
df_train['AgeGroup'] = df_train['AgeGroup'].map(age_mapping)
df_test['AgeGroup'] = df_test['AgeGroup'].map(age_mapping)
df_train.head()
df_train = df_train.drop(['Age'], axis = 1)
df_test = df_test.drop(['Age'], axis = 1)```
` 
                                                Name     Sex   Age  SibSp  \
0                            Braund, Mr. Owen Harris    male  22.0      1   
1  Cumings, Mrs. John Bradley (Florence Briggs Th...  female  38.0      1   
2                             Heikkinen, Miss. Laina  female  26.0      0   
3       Futrelle, Mrs. Jacques Heath (Lily May Peel)  female  35.0      1   
4                           Allen, Mr. William Henry    male  35.0      0   

   Parch     Fare Embarked  AgeGroup  CabinBool  Title  
0      0   7.2500        S         4          0      1  
1      0  71.2833        C         6          1      3  
2      0   7.9250        S         5          0      2  
3      0  53.1000        S         5          1      3  
4      0   8.0500        S         5          0      1  
   PassengerId  Survived  Pclass  Sex  SibSp  Parch     Fare Embarked  \
0            1         0       3    0      1      0   7.2500        S   
1            2         1       1    1      1      0  71.2833        C   
2            3         1       3    1      0      0   7.9250        S   
3            4         1       1    1      1      0  53.1000        S   
4            5         0       3    0      0      0   8.0500        S   
`
#Name Feature
```df_train = df_train.drop(['Name'], axis = 1)
df_test = df_test.drop(['Name'], axis = 1)
sex_mapping = {"male": 0, "female": 1}
df_train['Sex'] = df_train['Sex'].map(sex_mapping)
df_test['Sex'] = df_test['Sex'].map(sex_mapping)
(df_train.head()```
map each Embarked value to a numerical value
``` embarked_mapping = {"S": 1, "C": 2, "Q": 3}
df_train['Embarked'] = df_train['Embarked'].map(embarked_mapping)
df_test['Embarked'] = df_test['Embarked'].map(embarked_mapping)
df_train.head()```
First of all ,fill in missing Fare value in test set based on mean fare for that Pclass.Then map Fare values into groups of numerical values. Now we can drop the Fare values. Once again check the training and testing data.
``` for x in range(len(df_test['Fare'])):
    if pd.isnull(df_test['Fare'][x]):
        pclass = df_test['Pclass'][x] #Pclass = 3
        df_test['Fare'][x] = round(df_train[df_train['Pclass'] == pclass]['Fare'].mean(), 4)
df_train['FareBand'] = pd.qcut(df_train['Fare'], 4, labels = [1, 2, 3, 4])
df_test['FareBand'] = pd.qcut(df_test['Fare'], 4, labels = [1, 2, 3, 4])
df_train = df_train.drop(['Fare'], axis = 1)
df_test = df_test.drop(['Fare'], axis = 1)
print(df_train.head())
df_test.head()```
#**Analysis of Best Model**
For analysis of best model ,it is necessary to split the training and testing data.  We can trained our model using various kind of algorithm. Here, we have taken Accuracy as a key aspect of the model. For each model, we set the model, fit it with 80% of our training data, predict for 20% of the training data and check the accuracy. Train the model with various kind of algorithm such as: 
•	Gaussian Naive Bayes
•	Logistic Regression
•	Support Vector Machines
•	Perceptron
•	Decision Tree Classifier
•	Random Forest Classifier
•	KNN or k-Nearest Neighbors
•	Stochastic Gradient Descent
•	Gradient Boosting Classifier

1)#Logistic Regression:
```from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
predictors = df_train.drop(['Survived', 'PassengerId'], axis=1)
target = df_train['Survived']
x_train, x_val, y_train, y_val = train_test_split(predictors, target, test_size = 0.22, random_state = 0)
logreg = LogisticRegression()
logreg.fit(x_train, y_train)
y_pred = logreg.predict(x_val)
acc_logreg = round(accuracy_score(y_pred, y_val) * 100, 2)
print(acc_logreg)```
` Accuracy via logistic regression = 79.19`
2)#Gaussian Naive Bayes
```from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

gaussian = GaussianNB()
gaussian.fit(x_train, y_train)
y_pred = gaussian.predict(x_val)
acc_gaussian = round(accuracy_score(y_pred, y_val) * 100, 2)
print('Accuracy via Gaussian Naive Bayes =',acc_gaussian)```
` Accuracy via Gaussian Naive Bayes = 78.68`
3)#Support Vector Machines
```from sklearn.svm import SVC
svc = SVC()
svc.fit(x_train, y_train)
y_pred = svc.predict(x_val)
acc_svc = round(accuracy_score(y_pred, y_val) * 100, 2)
print('Accuracy via Support Vector Machines =',acc_svc)```
` Accuracy via Support Vector Machines = 82.74`
4) #Linear SVC
```from sklearn.svm import LinearSVC
linear_svc = LinearSVC()
linear_svc.fit(x_train, y_train)
y_pred = linear_svc.predict(x_val)
acc_linear_svc = round(accuracy_score(y_pred, y_val) * 100, 2)
print('Accuracy via Linear SVC =',acc_linear_svc)```
` Accuracy via Linear SVC = 78.68`
5)#Perceptron
```from sklearn.linear_model import Perceptron
perceptron = Perceptron()
perceptron.fit(x_train, y_train)
y_pred = perceptron.predict(x_val)
acc_perceptron = round(accuracy_score(y_pred, y_val) * 100, 2)
print('Accuracy via Perceptron =',acc_perceptron)```
` Accuracy via Perceptron = 79.19`
6)#Decision Tree
```from sklearn.tree import DecisionTreeClassifier
decisiontree = DecisionTreeClassifier()
decisiontree.fit(x_train, y_train)
y_pred = decisiontree.predict(x_val)
acc_decisiontree = round(accuracy_score(y_pred, y_val) * 100, 2)
print('Accuracy via Decision Tree =',acc_decisiontree)```
` Accuracy via Decision Tree = 80.71`
7)#Random Forest
```from sklearn.ensemble import RandomForestClassifier
randomforest = RandomForestClassifier()
randomforest.fit(x_train, y_train)
y_pred = randomforest.predict(x_val)
acc_randomforest = round(accuracy_score(y_pred, y_val) * 100, 2)
print('Accuracy via Random Forest =',acc_randomforest)```
` Accuracy via Random Forest = 85.28
`
8)#KNN or k-Nearest Neighbors
```from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier()
knn.fit(x_train, y_train)
y_pred = knn.predict(x_val)
acc_knn = round(accuracy_score(y_pred, y_val) * 100, 2)
print('Accuracy via k-Nearest Neighbors =',acc_knn)```
` Accuracy via k-Nearest Neighbors = 77.66
`
9)# Stochastic Gradient Descent
```from sklearn.linear_model import SGDClassifier
sgd = SGDClassifier()
sgd.fit(x_train, y_train)
y_pred = sgd.predict(x_val)
acc_sgd = round(accuracy_score(y_pred, y_val) * 100, 2)
print('Accuracy via Stochastic Gradient Descent =',acc_sgd)```
`Accuracy via Stochastic Gradient Descent = 71.57`
10)#Gradient Boosting Classifier
```from sklearn.ensemble import GradientBoostingClassifier
gbk = GradientBoostingClassifier()
gbk.fit(x_train, y_train)
y_pred = gbk.predict(x_val)
acc_gbk = round(accuracy_score(y_pred, y_val) * 100, 2)
print('Accuracy via Gradient Boosting Classifier =',acc_gbk)```
` Accuracy via Gradient Boosting Classifier = 84.77`
From above models, we got the accuracy. Let’s check which model gives us highest accuracy .
```models = pd.DataFrame({
    'Model': ['Support Vector Machines', 'KNN', 'Logistic Regression', 
              'Random Forest', 'Naive Bayes', 'Perceptron', 'Linear SVC', 
              'Decision Tree', 'Stochastic Gradient Descent', 'Gradient Boosting Classifier'],
    'Score': [acc_svc, acc_knn, acc_logreg, 
              acc_randomforest, acc_gaussian, acc_perceptron,acc_linear_svc, acc_decisiontree,
              acc_sgd, acc_gbk]})
print(models.sort_values(by='Score', ascending=False))```
Since Random Forest has highest accuracy. We can select Random Forest for our final submission.
``` ids = df_test['PassengerId']
gi = df_test.drop('PassengerId', axis=1)
y_pred_new = randomforest.predict(gi)
#set the output as a dataframe and convert to csv file named submission.csv
output = pd.DataFrame({ 'PassengerId' : ids, 'Survived': y_pred_new })
output.to_csv('D:\ML-Program\Titanic/submission.csv', index=False)```


  [1]: https://drive.google.com/drive/u/0/folders/1lp9a40vGAGfvVjIBRFAliGB-E6N6O38z
  [2]: https://drive.google.com/drive/u/0/folders/1lp9a40vGAGfvVjIBRFAliGB-E6N6O38z
  [3]: https://drive.google.com/drive/u/0/folders/1lp9a40vGAGfvVjIBRFAliGB-E6N6O38z
  [4]: https://drive.google.com/drive/u/0/folders/1lp9a40vGAGfvVjIBRFAliGB-E6N6O38z
  [5]: https://drive.google.com/drive/u/0/folders/1lp9a40vGAGfvVjIBRFAliGB-E6N6O38z

