from flask import Flask, render_template, request, url_for
import pickle
import pandas as pd






kmeanclus = pickle.load(open('PKL_Files/kmean.pkl','rb'))

app = Flask(__name__)


@app.route('/')


#home:
@app.route('/index')
def index():
    return render_template("index.html")

@app.route('/Kmeans')
def Kmeans():
 	return render_template("k_means.html")




@app.route('/KMeansanalysis',methods=['POST'])
def KMeansanalysis():
    features = [x for x in request.form.values()]
    #Reading labelled and scaled data :
    df = pd.read_csv("Datasets/kmeansflask2.csv")
    years = df.loc[df["STATE/UT"]==features[0].upper()].loc[df["DISTRICT"]==features[1]]['YEAR'].values
    clusters = []
    for i in years:
        l = df.loc[df["STATE/UT"]==features[0].upper()].loc[df["DISTRICT"]==features[1]].loc[df["YEAR"]==i].values
        final_features = [[x for x in l[0] if type(x) == float]]
        y_pred = kmeanclus.predict(final_features)
        clusters.append(y_pred[0]) # 0-high,1-low,2-moderate
    #Finding Mode :
    high = 0
    low = 0
    moderate = 0
    for i in clusters:
        if i == 0:
            high += 1
        elif i == 1:
            low += 1
        else:
            moderate += 1
    if high > low and high > moderate:         
        label="RED ZONE"
    elif low > high and low > moderate:
        label="GREEN ZONE"
    elif moderate > high and moderate > low:
        label = "ORANGE ZONE"
    else:
        if high == moderate == low:
            label = "Crime Rate Varies a Lot"
        elif high == moderate:
            label = "Red-Orange Zone(Lies between Orange Zone and Red Zone)"
        elif low == moderate:
            label = "Yellow Zone(Lies between Green Zone and Orange Zone)"
        else:
            label = "Crime Rate Varies a Lot"

    return render_template('k_means.html',prediction_text0 = label)



if __name__ == "__main__":
    app.run(debug=True)