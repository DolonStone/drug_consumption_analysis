import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
dc = pd.read_csv("drug_consumption.csv")
#print(dc.head())
#                                           Adding column names
dc.columns = ['id','age','gender','education','country','ethnicity','nscore','escore','oscore','ascore','cscore','impulsive','ss','alcohol','amphet','amyl','benzos','caff','cannabis','choc','coke','crack','ecstasy','heroin','ketamine','legalh','lsd','meth','mushrooms','nicotine','semer','vsa']
#print(dc.head())

dc.count()

#                                       Removing overclaimers
#overclaimers = dc.groupby(['semer']).count()
#print((dc['semer'] != "CL0").sum())
dc.drop(dc[dc['semer'] != "CL0"].index,inplace=True)
#print((dc['semer'] != "CL0").sum())
categorical = ['alcohol','amphet','amyl','benzos','caff','cannabis','choc','coke','crack','ecstasy','heroin','ketamine','legalh','lsd','meth','mushrooms','nicotine','semer','vsa']

"""                                 Check for valid categorical responses
for column in categorical
    print(column)
    print(dc[column].unique()) 
"""
#print(dc.isnull().values.any())   Checking null values




#                                   grouping drugs by class
drug_classes = {
    'Legal': ['alcohol', 'caff', 'choc', 'nicotine'],
    'Class_A': ['coke', 'crack', 'ecstasy', 'heroin', 'lsd', 'mushrooms'],
    'Class_B': ['amphet', 'cannabis', 'ketamine', 'meth','legalh'],
    'Class_C': ['amyl', 'benzos', 'vsa']
}
recency_map = {
    'CL0': 0,
    'CL1': 1,
    'CL2': 2,
    'CL3': 3,
    'CL4': 4,
    'CL5': 5,
    'CL6': 6
}
for col in dc.columns:
    if col not in ['id','age','gender','education','country','ethnicity','nscore','escore','oscore','ascore','cscore','impulsive','ss']:
        dc[col] = dc[col].map(recency_map)
        
for class_name, drugs in drug_classes.items():
    dc[class_name] = dc[drugs].max(axis=1)
#print(dc[['Legal', 'Class_A', 'Class_B', 'Class_C']].head())


#                                       removing unused columns
dc = dc.drop(columns=['impulsive','ss','alcohol','amphet','amyl','benzos','caff','cannabis','choc','coke','crack','ecstasy','heroin','ketamine','legalh','lsd','meth','mushrooms','nicotine','semer','vsa'],axis=1)
#print(dc.head())

#                                       Identifying and removing outliers
personality_cols = dc[['nscore','escore','oscore','ascore','cscore']]
Q1 = personality_cols.quantile(0.25)
Q3 = personality_cols.quantile(0.75)
IQR = Q3 - Q1
outliers = ((personality_cols < (Q1 - 1.5 * IQR)) |
            (personality_cols > (Q3 + 1.5 * IQR)))
#print(outliers.sum())

dc_no_outliers = dc[
    ~outliers.any(axis=1)
]
#print(dc.shape[0])
#print(dc_no_outliers.shape[0])








import matplotlib.pyplot as plt

#                                   personality score distribution

plt.hist(dc_no_outliers['cscore'])
plt.ylabel("Number of Respondants")
plt.xlabel("Quantified Score")
plt.title("Distribution of Cscore Quantified")
plt.show()

#                                  ethnicity distribution
ethnicity_map = {
    -0.50212 : 'Asian',
    -1.10702 : 'Black',
    1.90725 : 'Mixed-Black/Asian',
    0.12600 : 'Mixed-White/Asian',
    -0.22166 : 'Mixed-White/Black',
    0.11440 : 'Other',
    -0.31685 : 'White'
}
dc_no_outliers['ethnicity_label'] = dc_no_outliers['ethnicity'].map(ethnicity_map)
eth_counts = dc_no_outliers['ethnicity_label'].value_counts()
eth_counts.plot(kind='bar', figsize=(8,5))
plt.title('Distribution of Ethnicities')
plt.xlabel('Ethnicity')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()


#                                   age distribution
age_map = {
    -0.95197: '18-24',
    -0.07854 :'25-34',
    0.49788 :'35-44',
    1.09449 :'45-54',
    1.82213 :'55-64',
    2.59171 :'65+'
}
dc_no_outliers['age_label'] = dc_no_outliers['age'].map(age_map)
age_counts = dc_no_outliers['age_label'].value_counts()
age_counts.plot(kind='bar', figsize=(8,5))
plt.title('Distribution of Age')
plt.xlabel('Age')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

#                               Education distribution

education_map = {
    -2.43591 : 'Left school before 16 years',                   
    -1.73790 : 'Left school at 16 years',                       
    -1.43719 : 'Left school at 17 years',                      
    -1.22751 : 'Left school at 18 years',                              
    -0.61113 : 'Some college or university, no certificate or degree',
    -0.05921 : 'Professional certificate/ diploma',
    0.45468 : 'University degree',
    1.16365 : 'Masters degree',
    1.98437 : 'Doctorate degree'  
}
education_order = [
    'Left school before 16 years', 'Left school at 16 years', 'Left school at 17 years',
    'Left school at 18 years', 'Some college or university, no certificate or degree',
    'Professional certificate/ diploma', 'University degree', 'Masters degree', 'Doctorate degree'
]
dc_no_outliers = dc_no_outliers.copy()
dc_no_outliers['education_label'] = dc_no_outliers['education'].map(education_map)

dc_no_outliers['education_label'] = pd.Categorical(
    dc_no_outliers['education_label'],
    categories=education_order,
    ordered=True
)
education_counts = dc_no_outliers['education_label'].value_counts(sort=False).reindex(education_order)

education_counts.plot(kind='bar', figsize=(8,5))
plt.title('Distribution of Education Level')
plt.xlabel('Education Level')
plt.ylabel('Count')
plt.xticks(rotation=90)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

#                                   Drug use bar chart
drug_bar_x = ['Legal','Class_C', 'Class_B','Class_A']
CL_counts = {
    0: (dc_no_outliers[drug_bar_x] == 0).sum(),
    1: (dc_no_outliers[drug_bar_x] == 1).sum(),
    2: (dc_no_outliers[drug_bar_x] == 2).sum(),
    3: (dc_no_outliers[drug_bar_x] == 3).sum(),
    4: (dc_no_outliers[drug_bar_x] == 4).sum(),
    5: (dc_no_outliers[drug_bar_x] == 5).sum(),
    6: (dc_no_outliers[drug_bar_x] == 6).sum()
}
n_drugs = len(drug_bar_x)
n_recency = 7
x = np.arange(n_drugs)
width = 0.13
colors = ['blue','orange','green','red','purple','brown','yellow']
plt.figure(figsize=(10,6))
for i, recency in enumerate(range(n_recency)):
    plt.bar(x + i*width, CL_counts[recency], width=width, color=colors[i], label=f'Recency CL{recency}')

plt.xlabel('Drug Class')
plt.ylabel('Number of Users')
plt.title('Drug Use Recency by Drug Class')
plt.xticks(x + width*(n_recency-1)/2, drug_bar_x)  # center x-ticks under grouped bars
plt.legend(title='Recency')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()





                        
#                               description of data
avg_recency = dc_no_outliers[drug_bar_x].mean()
print(avg_recency)
print(dc_no_outliers[['nscore','escore','oscore','ascore','cscore']].describe())



#                     drug-personality correlation heat map
import seaborn as sns
drug_class_names = ['Legal','Class_C', 'Class_B','Class_A']
personality_col_names = ['nscore','escore','oscore','ascore','cscore']

corr = dc_no_outliers[personality_col_names+drug_class_names].corr().loc[personality_col_names,drug_class_names]
plt.figure(figsize=(10,8))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Between Personality Traits and Drug Use Recency')
plt.xlabel = "drug classes"
plt.ylabel = "personality scores"
plt.show()


#                      age to drug use comparison
age_map = {
    -0.95197: '18-24',
    -0.07854 :'25-34',
    0.49788 :'35-44',
    1.09449 :'45-54',
    1.82213 :'55-64',
    2.59171 :'65+'
}
age_order = ['18-24', '25-34', '35-44', '45-54', '55-64', '65+']

dc_no_outliers['age_label'] = dc_no_outliers['age'].map(age_map)

dc_no_outliers['age_label'] = pd.Categorical(
    dc_no_outliers['age_label'],
    categories=age_order,
    ordered=True
)

sns.boxplot(data=dc_no_outliers, x='age_label', y='Class_B')
plt.title('Correlation Between age and Drug Use Recency')
plt.show()

#                     education to drug use comparison
education_map = {
    -2.43591 : 'Left school before 16 years',                   
    -1.73790 : 'Left school at 16 years',                       
    -1.43719 : 'Left school at 17 years',                      
    -1.22751 : 'Left school at 18 years',                              
    -0.61113 : 'Some college or university, no certificate or degree',
    -0.05921 : 'Professional certificate/ diploma',
    0.45468 : 'University degree',
    1.16365 : 'Masters degree',
    1.98437 : 'Doctorate degree'  
}
education_order = [
    'Left school before 16 years', 'Left school at 16 years', 'Left school at 17 years',
    'Left school at 18 years', 'Some college or university, no certificate or degree',
    'Professional certificate/ diploma', 'University degree', 'Masters degree', 'Doctorate degree'
]

dc_no_outliers = dc_no_outliers.copy()
dc_no_outliers['education_label'] = dc_no_outliers['education'].map(education_map)

dc_no_outliers['education_label'] = pd.Categorical(
    dc_no_outliers['education_label'],
    categories=education_order,
    ordered=True
)

sns.boxplot(data=dc_no_outliers, x='education_label', y='Class_B')
plt.title('Correlation Between Education Level and Drug Use Recency')
plt.xticks(rotation=90)
plt.show()


# education to drug use heat map
corr = dc_no_outliers[['education','Class_A','Class_B','Class_C','Legal']].corr().loc[['education'],['Class_A','Class_B','Class_C','Legal']]
plt.figure(figsize=(8,2))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Between Education Level and Drug Use Recency')
plt.xlabel = "drug classes"
plt.ylabel = "education level"
plt.show()
