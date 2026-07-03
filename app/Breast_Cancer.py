import streamlit as st
import pickle as pickle
import pandas as pd
import plotly.graph_objects as go
import numpy as np
import random
# from inference_sdk import InferenceHTTPClient
import os
import mysql.connector
import time
from PIL import Image
import tensorflow as tf
from tensorflow.keras.optimizers import Adam, Adamax
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Activation, Dropout, BatchNormalization
from tensorflow.keras import regularizers
import tensorflow_hub as hub
from ultralytics import YOLO
import warnings
from inference_sdk import InferenceHTTPClient
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ImageDraw


def get_clean_data():
    data = pd.read_csv("../data/data.csv")
    data = data.drop(["Unnamed: 32", "id"], axis=1)
    data["diagnosis"] = data["diagnosis"].map({"M": 1, "B": 0})

    return data


def add_sliders():
    # st.sidebar.header("Cell Nuclei Measurements")
    data = get_clean_data()
    slider_labels = [
        ("Radius (mean)", "radius_mean"),
        ("Texture (mean)", "texture_mean"),
        ("Perimeter (mean)", "perimeter_mean"),
        ("Area (mean)", "area_mean"),
        ("Smoothness (mean)", "smoothness_mean"),
        ("Compactness (mean)", "compactness_mean"),
        ("Concavity (mean)", "concavity_mean"),
        ("Concave points (mean)", "concave points_mean"),
        ("Symmetry (mean)", "symmetry_mean"),
        ("Fractal dimension (mean)", "fractal_dimension_mean"),
        ("Radius (se)", "radius_se"),
        ("Texture (se)", "texture_se"),
        ("Perimeter (se)", "perimeter_se"),
        ("Area (se)", "area_se"),
        ("Smoothness (se)", "smoothness_se"),
        ("Compactness (se)", "compactness_se"),
        ("Concavity (se)", "concavity_se"),
        ("Concave points (se)", "concave points_se"),
        ("Symmetry (se)", "symmetry_se"),
        ("Fractal dimension (se)", "fractal_dimension_se"),
        ("Radius (worst)", "radius_worst"),
        ("Texture (worst)", "texture_worst"),
        ("Perimeter (worst)", "perimeter_worst"),
        ("Area (worst)", "area_worst"),
        ("Smoothness (worst)", "smoothness_worst"),
        ("Compactness (worst)", "compactness_worst"),
        ("Concavity (worst)", "concavity_worst"),
        ("Concave points (worst)", "concave points_worst"),
        ("Symmetry (worst)", "symmetry_worst"),
        ("Fractal dimension (worst)", "fractal_dimension_worst"),
    ]

    input_dict = {}
    # Create three columns
    col1, col2, col3 = st.columns(3)

    # Loop through slider labels and add sliders alternately to columns
    for i, (label, key) in enumerate(slider_labels):
        if i % 3 == 0:
            # Add slider to the first column
            input_dict[key] = col1.slider(
                label,
                min_value=float(0),
                max_value=float(data[key].max()),
                value=float(data[key].mean())
            )
        elif i % 3 == 1:
            # Add slider to the second column
            input_dict[key] = col2.slider(
                label,
                min_value=float(0),
                max_value=float(data[key].max()),
                value=float(data[key].mean())
            )
        else:
            # Add slider to the third column
            input_dict[key] = col3.slider(
                label,
                min_value=float(0),
                max_value=float(data[key].max()),
                value=float(data[key].mean())
            )

    return input_dict


def get_scaled_values(input_dict):
    data = get_clean_data()

    X = data.drop(['diagnosis'], axis=1)

    scaled_dict = {}

    for key, value in input_dict.items():
        max_val = X[key].max()
        min_val = X[key].min()
        scaled_value = (value - min_val) / (max_val - min_val)
        scaled_dict[key] = scaled_value

    return scaled_dict


def get_radar_chart(input_data):
    input_data = get_scaled_values(input_data)

    categories = ['Radius', 'Texture', 'Perimeter', 'Area',
                  'Smoothness', 'Compactness',
                  'Concavity', 'Concave Points',
                  'Symmetry', 'Fractal Dimension']

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=[
            input_data['radius_mean'], input_data['texture_mean'], input_data['perimeter_mean'],
            input_data['area_mean'], input_data['smoothness_mean'], input_data['compactness_mean'],
            input_data['concavity_mean'], input_data['concave points_mean'], input_data['symmetry_mean'],
            input_data['fractal_dimension_mean']
        ],
        theta=categories,
        fill='toself',
        name='Mean Value'
    ))
    fig.add_trace(go.Scatterpolar(
        r=[
            input_data['radius_se'], input_data['texture_se'], input_data['perimeter_se'], input_data['area_se'],
            input_data['smoothness_se'], input_data['compactness_se'], input_data['concavity_se'],
            input_data['concave points_se'], input_data['symmetry_se'], input_data['fractal_dimension_se']
        ],
        theta=categories,
        fill='toself',
        name='Standard Error'
    ))
    fig.add_trace(go.Scatterpolar(
        r=[
            input_data['radius_worst'], input_data['texture_worst'], input_data['perimeter_worst'],
            input_data['area_worst'], input_data['smoothness_worst'], input_data['compactness_worst'],
            input_data['concavity_worst'], input_data['concave points_worst'], input_data['symmetry_worst'],
            input_data['fractal_dimension_worst']
        ],
        theta=categories,
        fill='toself',
        name='Worst Value'
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        showlegend=True,
        height=600,
        width=800
    )

    return fig


def add_predictions(input_data):
    model = pickle.load(open("../model/breast_cancer/breast_cancer_model.pkl", "rb"))
    scaler = pickle.load(
        open("../model/breast_cancer/breast_cancer_scaler.pkl", "rb"))

    input_array = np.array(list(input_data.values())).reshape(1, -1)
    input_array_scaled = scaler.transform(input_array)
    prediction = model.predict(input_array_scaled)
    st.subheader("Cell cluster prediction is:")
    if prediction[0] == 0:
        st.markdown("""
                    <style>
                       .benign {
                        display: flex;
                        flex-direction: column;
                        align-items: center;
                        justify-content: center;
                        margin: auto;
                        padding: 10px;
                        background-color: #0096FF;
                        border: 1px solid #ddd;
                        border-radius: 5px;
                        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
                        margin: 10px,
                        # text-align: center;  /* Optional: Align text within the container */
}
                    </style>
                """, unsafe_allow_html=True)

        st.markdown('<div class="benign">Benign</div>', unsafe_allow_html=True)

        st.markdown("""
                            <style>
                                .probabilities {
                                    display: flex;
                                    flex-direction: column;
                                    align-items: center;
                                    justify-content: center;
                                    margin: auto;
                                    padding: 10px;
                                    border: 1px solid #ddd;
                                    border-radius: 5px;
                                    box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
                                    text-align: center;  /* Optional: Align text within the container */
                                }

                            </style>
                        """, unsafe_allow_html=True)

        st.markdown(
            f'<div class="probabilities">{round(model.predict_proba(input_array_scaled)[0][0], 4) * 100}% Probability</div>',
            unsafe_allow_html=True)
    else:
        st.markdown("""
                    <style>
                        .malignant {
                            display: flex;
                            flex-direction: column;
                            align-items: center;
                            justify-content: center;
                            margin: auto;
                            padding: 10px;
                            background-color: #880808;
                            border: 1px solid #ddd;
                            border-radius: 5px;
                            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
                            text-align: center;  /* Optional: Align text within the container */
                        }
                    </style>
                """, unsafe_allow_html=True)

        st.markdown('<div class="malignant">Malignant</div>', unsafe_allow_html=True)

        st.markdown("""
                            <style>
                                .probabilities {
                                    display: flex;
                                    flex-direction: column;
                                    align-items: center;
                                    justify-content: center;
                                    margin: auto;
                                    padding: 10px;
                                    border: 1px solid #ddd;
                                    border-radius: 5px;
                                    box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
                                    text-align: center;  /* Optional: Align text within the container */
                                }

                            </style>
                        """, unsafe_allow_html=True)

        st.markdown(
            f'<div class="probabilities">{round(model.predict_proba(input_array_scaled)[0][1], 4) * 100}% Probability</div>',
            unsafe_allow_html=True)

    return round(model.predict_proba(input_array_scaled)[0][0], 4) * 100, round(
        model.predict_proba(input_array_scaled)[0][1], 4) * 100


def breast_cancer():
    try:
        st.title("Breast Cancer Predictor")
        st.write(
            "Please get cell data from the cytology lab to make the prediction. You can update the values using the sliders below")

        sliders, col1, col2 = st.columns([4, 3, 1])

        with sliders:
            input_data = add_sliders()

        with col1:
            radar_chart = get_radar_chart(input_data)
            st.plotly_chart(radar_chart)
        with col2:
            if st.button("Show Prediction"):
                benign_prob, malignant_prob = add_predictions(input_data)
                data_to_insert = list(input_data.values())[0:]
                data_to_insert.insert(0, benign_prob)
                data_to_insert.insert(1, malignant_prob)
    except Exception as e:
        print(e)


def lung_cancer():
    st.subheader("Lung Cancer Image Model")
    loaded_model = tf.keras.models.load_model('../model/Lung_colon_cancer_model.h5', compile=False)
    loaded_model.compile(Adamax(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])

    document_file = st.file_uploader("Upload the Image of the Cell Here : ",
                                     type=["pdf", "docx", "png", "jpg", "jpeg", "webp"],
                                     accept_multiple_files=False)
    if document_file is not None:
        save_folder = "images"
        os.makedirs(save_folder, exist_ok=True)

        file_extension = document_file.name.split('.')[-1]

        file_path = os.path.join(save_folder, f"uploaded_image.{file_extension}")
        with open(file_path, "wb") as f:
            f.write(document_file.read())

        image = Image.open(file_path)

        img = image.resize((224, 224))
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = tf.expand_dims(img_array, 0)

        predictions = loaded_model.predict(img_array)
        class_labels = ['Colon Adenocarcinoma', 'Colon Benign Tissue', "Lung Adenocarcinoma", "Lung Benign Tissue",
                        "Lung Squamous Cell Carcinoma"]

        predicted_class_index = np.argmax(predictions[0])
        predicted_class_label = class_labels[predicted_class_index]

        with st.expander(f"Image Model Prediction : {predicted_class_label}"):
            st.image(file_path, caption='Image', width=300)
            if predicted_class_label == "Lung Adenocarcinoma":
                st.write("""
            Adenocarcinoma is the most common type of lung cancer, accounting for about 40% of cases. It originates in the cells that line the air sacs (alveoli) of the lungs.
            Adenocarcinoma often develops in the outer regions of the lungs and can spread to other parts of the body, including the lymph nodes, bones, and brain.
            It tends to grow slower compared to other types of lung cancer and is more likely to be diagnosed at an advanced stage.
            Risk factors for lung adenocarcinoma include smoking, exposure to secondhand smoke, exposure to certain chemicals (such as asbestos or radon), and a family history of lung cancer.
            Treatment options for lung adenocarcinoma may include surgery, chemotherapy, radiation therapy, targeted therapy, and immunotherapy, depending on the stage and other factors.
                            """)
            elif predicted_class_label == "Lung Benign Tissue":
                st.write("""
                Benign lung tissue refers to normal, healthy lung tissue that does not exhibit any signs of cancerous growth or abnormal cell proliferation.
                In the context of cancer diagnosis, the presence of benign lung tissue indicates the absence of malignant tumors or cancerous lesions in the sample.
                Benign lung tissue may include alveolar sacs, bronchioles, blood vessels, and other structural components of the lungs.
                It serves as a reference or control sample for comparison with cancerous tissues to aid in the accurate diagnosis of lung cancer.
                """)
            elif predicted_class_label == "Lung Squamous Cell Carcinoma":
                st.write("""
                Squamous cell carcinoma of the lung, also known as epidermoid carcinoma, arises from the squamous cells lining the airways (bronchi) of the lungs.
                It is typically associated with a history of smoking and is more common in men than women.
                Squamous cell carcinoma often presents as a central tumor within the larger airways and may cause symptoms such as coughing, chest pain, wheezing, and coughing up blood.
                This type of lung cancer tends to grow relatively slowly and may be detected at an earlier stage compared to other types.
                Treatment options for squamous cell carcinoma of the lung may include surgery, chemotherapy, radiation therapy, targeted therapy, and immunotherapy, depending on the stage and other factors.
                                    """)


def colon_cancer():
    loaded_model = tf.keras.models.load_model('../model/Lung_colon_cancer_model.h5', compile=False)
    loaded_model.compile(Adamax(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])

    document_file = st.file_uploader("Upload the Image of the Cell Here : ",
                                     type=["pdf", "docx", "png", "jpg", "jpeg", "webp"],
                                     accept_multiple_files=False)
    if document_file is not None:
        save_folder = "images"
        os.makedirs(save_folder, exist_ok=True)

        file_extension = document_file.name.split('.')[-1]

        file_path = os.path.join(save_folder, f"uploaded_image.{file_extension}")
        with open(file_path, "wb") as f:
            f.write(document_file.read())

        image = Image.open(file_path)

        img = image.resize((224, 224))
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = tf.expand_dims(img_array, 0)

        predictions = loaded_model.predict(img_array)
        class_labels = ['Colon Adenocarcinoma', 'Colon Benign Tissue', "Lung Adenocarcinoma", "Lung Benign Tissue",
                        "Lung Squamous Cell Carcinoma"]

        predicted_class_index = np.argmax(predictions[0])
        predicted_class_label = class_labels[predicted_class_index]

        with st.expander(f"Image Model Prediction : {predicted_class_label}"):
            st.image(file_path, caption='Image', width=300)
            if predicted_class_label == "Colon Adenocarcinoma":
                st.write("""
                Adenocarcinoma is the most common type of colon cancer, originating in the glands of the colon's inner lining.
                Adenocarcinoma accounts for the majority of colorectal cancers and can develop anywhere along the large intestine.
                Risk factors for colon adenocarcinoma include age (most cases occur in individuals over 50), family history of colorectal cancer or polyps, inflammatory bowel disease, smoking, heavy alcohol consumption, obesity, and a diet high in red or processed meats and low in fruits and vegetables.
                Symptoms of colon adenocarcinoma may include changes in bowel habits, rectal bleeding, abdominal pain or cramping, weakness or fatigue, unintended weight loss, and a feeling that the bowel does not empty completely.
                Treatment options for colon adenocarcinoma depend on the stage of the cancer and may include surgery, chemotherapy, radiation therapy, targeted therapy, and immunotherapy.
                                """)
            elif predicted_class_label == "Colon Benign Tissue":
                st.write("""
                Benign colon tissue refers to normal, healthy tissue in the colon without any signs of cancerous growth or abnormal cell proliferation.
                In the context of cancer diagnosis, the presence of benign colon tissue indicates the absence of malignant tumors or cancerous lesions in the sample.
                Benign colon tissue may include the mucosal lining, glands, blood vessels, and other structural components of the colon.
                It serves as a reference or control sample for comparison with cancerous tissues to aid in the accurate diagnosis of colon cancer.
                """)


def pancreatic_cancer():
    # Load the model from the file
    with open('../model/pancreatic_cancer_model.pkl', 'rb') as file:
        loaded_tree = pickle.load(file)

    with open('../model/pancreatic_cancer_scaler.pkl', 'rb') as file:
        loaded_scaler = pickle.load(file)

    age = st.slider("Enter the Age", min_value=26, max_value=89)
    gender = st.selectbox("Enter the Gender", ["Male", "Female"])
    if gender == "Female":
        gender = 0
    elif gender == "Male":
        gender = 1
    stage = 8
    plasma_level = st.slider("Enter the Blood plasma levels of CA 19–9 monoclonal antibody", min_value=0.0,
                             max_value=31000.0)
    creatinine = st.slider("Enter the Creatinine Level", min_value=0.05655, max_value=4.11684)
    lyv = st.slider("Enter the Urinary levels of Lymphatic vessel endothelial hyaluronan receptor 1",
                    min_value=0.00012943, max_value=23.890323)
    reg1b = st.slider("Urinary levels of protein REG1B", min_value=0.001104422, max_value=1403.8976)
    tff = st.slider("Urinary levels of Trefoil Factor 1", min_value=0.00529308, max_value=13344.3)
    reg1a = st.slider("Urinary levels of protein REG1A", min_value=0.0, max_value=13200.0)

    if st.button("Show Prediction"):
        values = [age, gender, stage, plasma_level, creatinine, lyv, reg1b, tff, reg1a]

        columns = [f'feature_{i}' for i in range(1, len(values) + 1)]
        single_row_df = pd.DataFrame([values], columns=columns)

        scaled_data = loaded_scaler.transform(single_row_df)

        # Make predictions on the single row data
        prediction = loaded_tree.predict(scaled_data)

        if prediction == [0]:
            prediction = "Healthy"
            st.write(prediction)
        elif prediction == [1]:
            prediction = "Benign Hepatobiliary Disease"
            st.write(prediction)
        else:
            prediction = "Malignant"
            st.write(prediction)


def prostate_cancer():
    # Load the model from the file
    with open('../model/prostate_model_svc.pkl', 'rb') as file:
        loaded_tree = pickle.load(file)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        st.subheader("Enter the Results from the Cytology Lab : ")

        radius = st.slider("Enter the radius", min_value=9, max_value=25)
        texture = st.slider("Enter the texture", min_value=11, max_value=27)
        perimeter = st.slider("Enter the perimeter", min_value=52, max_value=172)
        area = st.slider("Enter the area", min_value=202, max_value=1878)
        smoothness = st.slider("Enter the smoothness", min_value=0.07, max_value=0.143)
        compactness = st.slider("Enter the compactness", min_value=0.038, max_value=0.345)
        symmetry = st.slider("Enter the symmetry", min_value=0.135, max_value=0.304)
        fractal_dimension = st.slider("Enter the fractal dimension", min_value=0.053, max_value=0.097)

        values = [radius, texture, perimeter, area, smoothness, compactness, symmetry, fractal_dimension]

        if st.button("Show Prediction"):
            # Creating a DataFrame for the single row data
            columns = [f'feature_{i}' for i in range(1, len(values) + 1)]
            single_row_df = pd.DataFrame([values], columns=columns)

            # Make predictions on the single row data
            prediction = loaded_tree.predict(single_row_df)
            # print(prediction)
            if prediction == ['0']:
                prediction = "Benign"
                st.write(prediction)
            elif prediction == ['1']:
                prediction = "Malignant"
                st.write(prediction)

            insert_query = """
                    INSERT INTO prostate_cancer (radius, texture, perimeter, area, smoothness, compactness, symmetry, fractal, prediction)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """


def main():
    st.set_page_config(
        page_title="Cancer Predictor",
        page_icon=":microscope:",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    breast_cancer()
    # option = st.selectbox("Select the Cancer Type to Operate ",
    #                       ("Breast Cancer", "Leukemia", "Lung Cancer", "Pancreatic Cancer",
    #                        "Prostate Cancer", "Colon Cancer"))
    # if option == "Breast Cancer":
    #     breast_cancer()
    # elif option == "Leukemia":
    #     leukemia_model()
    # elif option == "Lung Cancer":
    #     lung_cancer()
    # elif option == "Pancreatic Cancer":
    #     pancreatic_cancer()
    # elif option == "Prostate Cancer":
    #     prostate_cancer()
    # elif option == "Colon Cancer":
    #     colon_cancer()


if __name__ == "__main__":
    main()
