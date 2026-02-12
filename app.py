import numpy as np
import pandas as pd
from flask import Flask,request,render_template
import joblib
import os 

app = Flask(__name__)

base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, "student.pkl")
model = joblib.load(model_path)

df = pd.DataFrame()
@app.route('/')

def home():
    return render_template('index.html')
@app.route('/predict',methods=['post'])
def predict():
    global df
    input1 = [int (x) for x in request.form.values()]
    nextinput = np.array(input1)
    if input1[0] <= 0 or input1[0] > 24:
        return render_template('index.html',prediction_text='please enter a valid hour 0-24')
    output = model.predict([nextinput])[0][0].round(2)
    df= pd.concat([df,pd.DataFrame({'student hours':input1,'predict output':[output]})],ignore_index= True)
    print(df)
    df.to_csv('student.csv')
    return render_template('index.html', prediction_text='you get [{}%] marks,when you study [{}] hours/day'.format(output,int(nextinput[0])))
if __name__=="__main__":
    app.run()