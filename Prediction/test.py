

import pickle
import numpy as np
import pandas as pd


k_means = pickle.load(open('./PKL_Files/kmean.pkl' , 'rb'))


features = [-0.168323,	-0.076598,	-0.011382,	0.869067,	0.679756,	0.699329,	0.554353,	0.581336,	0.366191,	0.260949,	0.618543]
final_features = [np.array(features)]
y_pred = k_means.predict(final_features)
print(y_pred)
