from flask import Flask, render_template, request
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer

app = Flask(__name__)

modelo_dt = joblib.load('modelo_arbol.pkl')
preprocesador = joblib.load('preprocesador.pkl')
label_encoder = joblib.load('label_encoder.pkl')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/se.html')
def se():
    return render_template('se.html')

@app.route('/resultados.html')
def resultados():
    return render_template('resultados.html')

@app.route('/caracteristicas.html')
def caracteristicas():
    return render_template('caracteristicas.html')

@app.route('/codigo.html')
def codigo():
    return render_template('codigo.html')

@app.route('/procesar', methods=['POST'])
def procesar():

    
    # Recibir datos del formulario
    edad = int(request.form['edad'])
    genero = request.form['genero']
    presion_academica = float(request.form['presionAcademica'])
    satisfaccion_academica = float(request.form['satisfaccionAcademica'])
    horas_sueno = request.form['horasSueno']
    habitos_alimenticios = request.form['habitosAlimenticios']
    pensamientos_suicidas = request.form['pensamientosSuicidas']
    horas_estudio = int(request.form['horasEstudio'])
    presion_economica = float(request.form['presionEconomica'])
    antecedentes_depresion = request.form['antecedentesDepresion']

    #Mapear datos
    horas_s = {
        '7 a 8 horas':'7-8 hours',
        '5 a 6 horas':'5-6 hours',
        'Más de 8 horas':'More than 8 hours', 
        'Menos de 5 horas':'Less than 5 hours'
    }

    habitos_a = {
        'Saludables':'Healthy',
        'No saludables':'Unhealthy',
        'Moderados':'Moderate'
    }

    si_no = {
        'Si':'Yes',
        'No':'No',
    }

    diagnostico = {
        'Yes':'Posible depresión',
        'No':'No se detectaron indicios de depresión',
    }

    # Crear el DataFrame para los nuevos datos
    nuevos_datos = pd.DataFrame({
        'Academic Pressure': [presion_academica],
        'Study Satisfaction': [satisfaccion_academica],
        'Sleep Duration': [horas_sueno],
        'Dietary Habits': [habitos_alimenticios],
        'Have you ever had suicidal thoughts ?': [pensamientos_suicidas],
        'Study Hours': [horas_estudio],
        'Financial Stress': [presion_economica],
        'Family History of Mental Illness': [antecedentes_depresion]
    })

    

    nuevos_datos['Sleep Duration'] = nuevos_datos['Sleep Duration'].map(horas_s)
    nuevos_datos['Dietary Habits'] = nuevos_datos['Dietary Habits'].map(habitos_a)
    nuevos_datos['Have you ever had suicidal thoughts ?'] = nuevos_datos['Have you ever had suicidal thoughts ?'].map(si_no)
    nuevos_datos['Family History of Mental Illness'] = nuevos_datos['Family History of Mental Illness'].map(si_no)

    label_encoder.fit(['Yes', 'No'])

    # Transformar las columnas categóricas con LabelEncoder
    nuevos_datos['Family History of Mental Illness'] = label_encoder.transform(nuevos_datos['Family History of Mental Illness'])
    nuevos_datos['Have you ever had suicidal thoughts ?'] = label_encoder.transform(nuevos_datos['Have you ever had suicidal thoughts ?'])

    # Preprocesar los datos
    nuevos_datos_transformados = preprocesador.transform(nuevos_datos)

    # Realizar la predicción
    prediccion = modelo_dt.predict(nuevos_datos_transformados)

    # Decodificar el resultado
    prediccion_decodificada = label_encoder.inverse_transform(prediccion)

    # Convertir el array a un pandas Series para usar .map()
    prediccion_decodificada = pd.Series(prediccion_decodificada)

    # Mapear los valores
    prediccion_decodificada = prediccion_decodificada.map(diagnostico)    

    # Pasar el resultado a la plantilla
    return render_template('resultados.html', 
        genero=genero,
        edad=edad,
        presion_academica=presion_academica,
        satisfaccion_academica=satisfaccion_academica,
        horas_sueno=horas_sueno,
        habitos_alimenticios=habitos_alimenticios,
        pensamientos_suicidas=pensamientos_suicidas,
        horas_estudio=horas_estudio,
        presion_economica=presion_economica,
        antecedentes_depresion=antecedentes_depresion,result=prediccion_decodificada.iloc[0])



if __name__ == '__main__':
    app.run(debug=True)
