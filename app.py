# from flask import Flask, request, render_template
# import joblib
# import numpy as np

# app = Flask(__name__)
# model = joblib.load('diabetes_model.pkl')

# @app.route('/')
# def home():
#     return render_template('index.html')

# @app.route('/predict', methods=['POST'])
# def predict():
#     try:
#         features = [float(x) for x in request.form.values()]
#         prediction = model.predict([np.array(features)])

#         result = "Diabetic" if prediction[0] == 1 else "Not Diabetic"

#         return render_template(
#             'index.html',
#             prediction_text=f'Result: {result}',
#             form=request.form
#         )

#     except Exception as e:
#         return render_template(
#             'index.html',
#             prediction_text=f'Error: {str(e)}',
#             form=request.form
#         )

# # def predict():type .gitignore
# #     try:
# #         features = [float(x) for x in request.form.values()]
# #         prediction = model.predict([np.array(features)])
# #         result = "Diabetic" if prediction[0] == 1 else "Not Diabetic"
# #         return render_template('index.html', prediction_text=f'Result: {result}')
# #     except Exception as e:
# #         return render_template('index.html', prediction_text=f'Error: {str(e)}')
# @app.route('/predict', methods=['GET'])
# def predict_page():
#     return render_template('index.html')
# if __name__ == '__main__':
#     app.run(debug=True)

import os

from flask import Flask, request, render_template, redirect, url_for
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'diabetes_model.pkl')
model = joblib.load(MODEL_PATH)

# Must match the column order used in training (diabetes.csv minus 'Outcome')
FEATURES = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

LABELS = {
    'Pregnancies': 'Pregnancies',
    'Glucose': 'Glucose',
    'BloodPressure': 'Blood pressure',
    'SkinThickness': 'Skin thickness',
    'Insulin': 'Insulin',
    'BMI': 'BMI',
    'DiabetesPedigreeFunction': 'Diabetes pedigree function',
    'Age': 'Age',
}

# In training, 0 in these columns meant "missing" and was filled by the imputer
ZERO_AS_MISSING = {'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI'}

# Fields users often don't know; blank -> NaN -> the pipeline's imputer uses the median
OPTIONAL = {'SkinThickness', 'Insulin', 'DiabetesPedigreeFunction'}


def parse_form(form):
    """Turn the submitted form into a one-row DataFrame the pipeline expects."""
    values = {}
    for name in FEATURES:
        raw = form.get(name, '').strip()

        if raw == '':
            if name in OPTIONAL:
                values[name] = np.nan
                continue
            raise ValueError(f'{LABELS[name]} is required.')

        try:
            val = float(raw)
        except ValueError:
            raise ValueError(f'{LABELS[name]} must be a number.')

        if val < 0:
            raise ValueError(f'{LABELS[name]} cannot be negative.')

        if val == 0 and name in ZERO_AS_MISSING:
            if name in OPTIONAL:
                val = np.nan  # same treatment as during training
            else:
                raise ValueError(f'{LABELS[name]} must be greater than 0.')

        values[name] = val

    return pd.DataFrame([values], columns=FEATURES)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'GET':
        return redirect(url_for('home'))

    try:
        X = parse_form(request.form)
        prediction = int(model.predict(X)[0])
        probability = float(model.predict_proba(X)[0][1]) * 100

        if prediction == 1:
            result = 'Higher risk of diabetes'
        else:
            result = 'Lower risk of diabetes'

        return render_template(
            'index.html',
            prediction_text=f'Result: {result} (estimated risk {probability:.0f}%)',
            prediction=prediction,
            probability=round(probability),
            form=request.form,
        )

    except ValueError as e:
        # Input problems: show the message to the user
        return render_template('index.html', error_text=str(e),
                               prediction_text=f'Error: {e}', form=request.form)
    except Exception:
        app.logger.exception('Prediction failed')
        return render_template('index.html',
                               error_text='Something went wrong. Please try again.',
                               prediction_text='Error: Something went wrong. Please try again.',
                               form=request.form)


if __name__ == '__main__':
    app.run(debug=True)