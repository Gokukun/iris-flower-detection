import gradio as gr
import pickle
import pandas as pd

model = pickle.load(open('DecisonTreemodelIris.pkl', 'rb'))

def predict_species(sepal_length, sepal_width, petal_length, petal_width):
    data = [[sepal_length, sepal_width, petal_length, petal_width]]
    columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
    df_input = pd.DataFrame(data, columns=columns)
    prediction = model.predict(df_input)[0]
    return prediction
iface = gr.Interface(
    fn=predict_species,
    inputs=[
        gr.Slider(minimum=0.0, maximum=10.0, step=0.1, label="Sepal Length"),
        gr.Slider(minimum=0.0, maximum=10.0, step=0.1, label="Sepal Width"),
        gr.Slider(minimum=0.0, maximum=10.0, step=0.1, label="Petal Length"),
        gr.Slider(minimum=0.0, maximum=10.0, step=0.1, label="Petal Width")
    ],
    outputs="text",
    title="Iris Species Prediction using Decision Tree",
    description="Enter the sepal and petal measurements to predict the Iris species."
)

iface.launch(debug=True)