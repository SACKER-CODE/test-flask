#  This is For the K - MEANS - CLUSTERING

import pandas as pd
import numpy as np 
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn import preprocessing
from sklearn.cluster import KMeans

mds = pd.read_csv('./Datasets/CrimeData.csv')
# print(mds.head())

mds.drop(["CULPABLE HOMICIDE NOT AMOUNTING TO MURDER", "CUSTODIAL RAPE", "OTHER RAPE", "KIDNAPPING AND ABDUCTION OF WOMEN AND GIRLS", "KIDNAPPING AND ABDUCTION OF OTHERS", "PREPARATION AND ASSEMBLY FOR DACOITY", "BURGLARY", "AUTO THEFT", "OTHER THEFT", "CRIMINAL BREACH OF TRUST", "CHEATING", "COUNTERFIETING", "ARSON", "ASSAULT ON WOMEN WITH INTENT TO OUTRAGE HER MODESTY", "INSULT TO MODESTY OF WOMEN", "CRUELTY BY HUSBAND OR HIS RELATIVES", "IMPORTATION OF GIRLS FROM FOREIGN COUNTRIES", "CAUSING DEATH BY NEGLIGENCE", "OTHER IPC CRIMES","TOTAL IPC CRIMES","RIOTS","DOWRY DEATHS"], axis=1, inplace=True)
mds = mds.loc[mds['DISTRICT']!='TOTAL']
mds = mds.loc[mds['DISTRICT']!='DELHI UT TOTAL']
# print(mds.head())


le = LabelEncoder()
mds["STATE/UT"]=le.fit_transform(mds["STATE/UT"].astype("str"))
mds["DISTRICT"]=le.fit_transform(mds["DISTRICT"].astype("str"))
# print(mds.head())


mds = preprocessing.scale(mds)
mds = pd.DataFrame(mds)
# print(mds.head())


k_means = KMeans(n_clusters = 3 , init = 'k-means++' , random_state = 42)
r_k_means = k_means.fit_predict(mds)
pickle.dump(k_means , open('./PKL_Files/kmean.pkl' , 'wb'))
# print(r_k_means)


r_k_means_1 = r_k_means + 1 
# print(r_k_means_1)

cluster = list(r_k_means_1)
# print(cluster)

mds['cluster'] = cluster
# print(mds.head())


nds = pd.read_csv('./Datasets/CrimeData.csv')
nds.drop(["CULPABLE HOMICIDE NOT AMOUNTING TO MURDER", "CUSTODIAL RAPE", "OTHER RAPE", "KIDNAPPING AND ABDUCTION OF WOMEN AND GIRLS", "KIDNAPPING AND ABDUCTION OF OTHERS", "PREPARATION AND ASSEMBLY FOR DACOITY", "BURGLARY", "AUTO THEFT", "OTHER THEFT", "CRIMINAL BREACH OF TRUST", "CHEATING", "COUNTERFIETING", "ARSON", "ASSAULT ON WOMEN WITH INTENT TO OUTRAGE HER MODESTY", "INSULT TO MODESTY OF WOMEN", "CRUELTY BY HUSBAND OR HIS RELATIVES", "IMPORTATION OF GIRLS FROM FOREIGN COUNTRIES", "CAUSING DEATH BY NEGLIGENCE", "OTHER IPC CRIMES","TOTAL IPC CRIMES","RIOTS","DOWRY DEATHS"], axis=1, inplace=True)
nds = nds.loc[nds['DISTRICT']!='TOTAL']
nds = nds.loc[nds['DISTRICT']!='DELHI UT TOTAL']
nds['cluster'] = cluster
# print(nds.head())

# nds.drop(["STATE/UT", "DISTRICT"], axis=1, inplace=True)
# # print(nds.head())


# k_means_cluster = pd.DataFrame(round(nds.groupby(cluster).mean(),1))
# print(k_means_cluster)

# pp = nds.loc[nds['cluster'] == 3].loc[nds['YEAR'] == 2012]
# print(pp)

# TEST SET

# features = [-0.168323,	-0.076598,	-0.011382,	0.869067,	0.679756,	0.699329,	0.554353,	0.581336,	0.366191,	0.260949,	0.618543]
# final_features = [np.array(features)]
# y_pred = k_means.predict(final_features)
# print(y_pred)

