from flask import Flask,render_template,request,redirect
import pandas as pd
import pickle
import numpy as np
from flask_cors import CORS,cross_origin
car = pd.read_csv("Cleand car.csv")
app= Flask(__name__)
model = pickle.load(open("LinearRegrationmodel.pkl", "rb"))
with open('feature_columns.pkl', 'rb') as f:
    feature_columns = pickle.load(f)
ohe = pickle.load(open('Onehotencoding.pkl', 'rb'))

@app.route('/')
def index():
    companies = sorted(car["company"].unique())
    car_models = sorted(car["name"].unique())
    years = sorted(car["year"].unique())
    fuel_type = car["fuel_type"].unique()
    return render_template("index.html" , companies=companies,car_models=car_models,years=years,fuel_type=fuel_type)





@app.route('/predict', methods=['POST'])
def predict():
    # 1️⃣ Get form data
    company = request.form.get('company')
    car_model = request.form.get('car_models')
    fuel_type = request.form.get('fuel_type')
    year = request.form.get('year')
    driven = request.form.get('kilo_driven')

    # 2️⃣ Validate input
    if not all([company, car_model, fuel_type, year, driven]):
        return "Error: Please fill all fields.", 400

    year = int(year)
    driven = float(driven)

    # 3️⃣ Define categorical & numeric columns
    cat_columns = ['name', 'company', 'fuel_type']
    num_columns = ['year', 'kms_driven']

    # 4️⃣ Create DataFrame for categorical features
    df_cat = pd.DataFrame([[car_model, company, fuel_type]], columns=cat_columns)

    # 5️⃣ Transform categorical features using OneHotEncoder
    X_cat = ohe.transform(df_cat)
    cat_feature_names = ohe.get_feature_names_out(cat_columns)
    df_cat_transformed = pd.DataFrame(X_cat, columns=cat_feature_names)

    # 6️⃣ Numeric features
    df_num = pd.DataFrame([[year, driven]], columns=num_columns)

    # 7️⃣ Concatenate categorical + numeric
    df_final = pd.concat([df_num, df_cat_transformed], axis=1)

    # 8️⃣ Ensure column order matches training
    # Add missing columns as 0
    for col in feature_columns:
        if col not in df_final.columns:
            df_final[col] = 0
    # Reorder columns
    df_final = df_final[feature_columns]

    # 9️⃣ Predict
    prediction = model.predict(df_final)

    # 10️⃣ Return rounded prediction
    return str(np.round(prediction[0], 2))

if __name__=="__main__":
    app.run(debug=True)

