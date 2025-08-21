from flask import Flask, render_template, request
import numpy as np
import pickle

# Load the trained model
model = pickle.load(open('heart_Model.sav', 'rb'))

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html', prediction=None)

@app.route('/predict', methods=['POST'])
def predict():
    # Get data from form
    age = int(request.form['age'])
    sex = int(request.form['sex'])
    cp = int(request.form['cp'])
    trestbps = int(request.form['trestbps'])
    chol = int(request.form['chol'])
    fbs = int(request.form['fbs'])
    restecg = int(request.form['restecg'])
    thalach = int(request.form['thalach'])
    exang = int(request.form['exang'])
    oldpeak = float(request.form['oldpeak'])
    slope = int(request.form['slope'])
    ca = int(request.form['ca'])
    thal = int(request.form['thal'])

    # Create input array
    input_data = [age, sex, cp, trestbps, chol, fbs, restecg,
                  thalach, exang, oldpeak, slope, ca, thal]
    input_array = np.array(input_data).reshape(1, -1)

    # Make prediction
    prediction = model.predict(input_array)[0]
    if prediction == 0:
            result = """
            <div class='result result-success'>
              ✅ <strong>Good News:</strong> The patient shows <strong>no signs of heart disease</strong>. ❤️<br><br>
              While this result is reassuring, we still recommend maintaining regular checkups, a healthy diet, and an active lifestyle to support long-term heart health.
            </div>
            """
    else:
             result = """
            <div class='result result-danger'>
              ⚠️ <strong>Alert:</strong> The patient is <strong>at risk of heart disease</strong> ❌<br><br>
              This prediction suggests the patient may have cardiovascular concerns. Please consult a certified medical professional immediately for a full diagnosis and further testing.<br><br>
              Early medical intervention is essential for improving outcomes.
            </div>
            """

    return render_template('index.html', prediction=result)

if __name__ == '__main__':
    app.run(debug=True)
