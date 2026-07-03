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

db_connection = mysql.connector.connect(
    host="localhost",
    user="root",
    password="Admin@!9876543210",
    database="CancerDiagnosisAssistant"
)
cursor = db_connection.cursor()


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
    st.write("Probability of being benign: ")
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

    st.markdown(f'<div class="probabilities">{round(model.predict_proba(input_array_scaled)[0][0], 4) * 100}%</div>',
                unsafe_allow_html=True)
    st.write("Probability of being malignant: ")
    st.markdown(f'<div class="probabilities">{round(model.predict_proba(input_array_scaled)[0][1], 4) * 100}%</div>',
                unsafe_allow_html=True)
    return round(model.predict_proba(input_array_scaled)[0][0], 4) * 100, round(
        model.predict_proba(input_array_scaled)[0][1], 4) * 100


def breast_cancer():
    try:
        # st.markdown("""
        #        <style>
        #            @import url('/home/gachuki/PycharmProjects/BreastCancerStreamlit/assets/style.css');
        #        </style>
        #    """, unsafe_allow_html=True)


        with st.container():
            st.title("Breast Cancer Predictor")
            st.write(
                "Please get cell data from the cytology lab to make the prediction. You can update the values using the sliders in the sidebar")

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
                insert_breast_cancer_data(data_to_insert)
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

    # elif lung_cancer_options == "Classification Model":
    #     st.subheader("Lung Cancer Classification Model")
    #     col1, col2 = st.columns(2)
    #
    #     with col1:
    #         gender = st.selectbox("Select the patient's gender", ["Male", "Female"])
    #         if gender == "Male":
    #             gender = 0
    #         else:
    #             gender = 1
    #         age = st.slider("Enter the age of the patient", 0, 100)
    #         smoker = st.selectbox("Does the patient smoke?", ["Yes", "No"])
    #         if smoker == "Yes":
    #             smoker = 2
    #         else:
    #             smoker = 1
    #         yellow_fingers = st.selectbox("Does the patient have yellow fingers?", ["Yes", "No"])
    #         if yellow_fingers == "Yes":
    #             yellow_fingers = 2
    #         else:
    #             yellow_fingers = 1
    #         anxiety = st.selectbox("Does the patient have anxiety?", ["Yes", "No"])
    #         if anxiety == "Yes":
    #             anxiety = 2
    #         else:
    #             anxiety = 1
    #         peer_pressure = st.selectbox("Is the patient affected by peer pressure?", ["Yes", "No"])
    #         if peer_pressure == "Yes":
    #             peer_pressure = 2
    #         else:
    #             peer_pressure = 1
    #         chronic_diseases = st.selectbox("Does the patient's family have a history with chronic diseases?",
    #                                         ["Yes", "No"])
    #         if chronic_diseases == "Yes":
    #             chronic_diseases = 2
    #         else:
    #             chronic_diseases = 1
    #         fatigue = st.selectbox("Does the patient suffer from occasional fatigue?", ["Yes", "No"])
    #         if fatigue == "Yes":
    #             fatigue = 2
    #         else:
    #             fatigue = 1
    #
    #     with col2:
    #         allergy = st.selectbox("Does the patient suffer from allergies?", ["Yes", "No"])
    #         if allergy == "Yes":
    #             allergy = 2
    #         else:
    #             allergy = 1
    #         wheezing = st.selectbox("Does the patient wheeze?", ["Yes", "No"])
    #         if wheezing == "Yes":
    #             wheezing = 2
    #         else:
    #             wheezing = 1
    #         alcohol = st.selectbox("Does the patient consume alcohol?", ["Yes", "No"])
    #         if alcohol == "Yes":
    #             alcohol = 2
    #         else:
    #             alcohol = 1
    #         cough = st.selectbox("Does the patient cough?", ["Yes", "No"])
    #         if cough == "Yes":
    #             cough = 2
    #         else:
    #             cough = 1
    #         shortness_of_breath = st.selectbox("Does the patient suffer from shortness of breath?", ["Yes", "No"])
    #         if shortness_of_breath == "Yes":
    #             shortness_of_breath = 2
    #         else:
    #             shortness_of_breath = 1
    #         swallowing_difficulty = st.selectbox("Does the patient have difficulties in swallowing?", ["Yes", "No"])
    #         if swallowing_difficulty == "Yes":
    #             swallowing_difficulty = 2
    #         else:
    #             swallowing_difficulty = 1
    #         chest_pain = st.selectbox("Does the patient have chest pains?", ["Yes", "No"])
    #         if chest_pain == "Yes":
    #             chest_pain = 2
    #         else:
    #             chest_pain = 1
    #
    #         if st.button("Make Prediction"):
    #             model = pickle.load(
    #                 open(
    #                     "/home/gachuki/PycharmProjects/IntelligentMedicalDiagnosisAssistant/model/lung_cancer_svc_model.pkl",
    #                     "rb"))
    #
    #             values = [gender, age, smoker, yellow_fingers, anxiety, peer_pressure, chronic_diseases, fatigue,
    #                       allergy,
    #                       wheezing,
    #                       alcohol, cough, shortness_of_breath, swallowing_difficulty, chest_pain]
    #             st.write(f"Values : {values}")
    #             # Creating a DataFrame for the single row data
    #             columns = [f'feature_{i}' for i in range(1, len(values) + 1)]
    #             single_row_df = pd.DataFrame([values], columns=columns)
    #
    #             st.write(f"Single row df : {single_row_df}")
    #
    #             # Make predictions on the single row data
    #             prediction = model.predict(single_row_df)
    #
    #             st.write(f"Prediction : {prediction}")
    #
    #             if prediction == ['1']:
    #                 st.subheader("Prediction : Has Lung Cancer")
    #             elif prediction == ['0']:
    #                 st.subheader("Prediction: No Lung Cancer")


# def leukemia_model():
# custom_objects = {'KerasLayer': hub.KerasLayer, 'TFOpLambda': tf.Tensor}
# loaded_model = tf.keras.models.load_model("../model/Blood_cancer.h5", custom_objects=custom_objects)
#
# # loaded_model.compile(Adamax(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
#
# document_file = st.file_uploader(f"Upload Image Here : ",
#                                  type=["pdf", "docx", "png", "jpg", "jpeg", "webp"],
#                                  accept_multiple_files=False)
#
# if document_file is not None:
#     save_folder = "images"
#     os.makedirs(save_folder, exist_ok=True)
#
#     file_extension = document_file.name.split('.')[-1]
#
#     file_path = os.path.join(save_folder, f"uploaded_image.{file_extension}")

#     image = Image.open(file_path)
#     # Preprocess the image
#     img = image.resize((224, 224))
#     img_array = tf.keras.preprocessing.image.img_to_array(img)
#     img_array = tf.expand_dims(img_array, 0)
#     # Make predictions
#     predictions = loaded_model.predict(img_array)
#     class_labels = ['Basophil', 'Eosinophil', 'Erythroblast', 'IG', 'lymphocyte', 'Monocyte', 'Neutrophil',
#                     'Platelet']
#     score = tf.nn.softmax(predictions[0])
#     print(f"{class_labels[tf.argmax(score)]}")

# loaded_model = tf.keras.models.load_model('../model/Blood_cancer.h5', compile=False)
# image_path = "../img/EO_100884.jpg"
# image = Image.open(image_path)
# # Preprocess the image
# img = image.resize((224, 224))
# img_array = tf.keras.preprocessing.image.img_to_array(img)
# img_array = tf.expand_dims(img_array, 0)
# # Make predictions
# predictions = loaded_model.predict(img_array)
# class_labels = ['Basophil', 'Eosinophil', 'Erythroblast', 'IG', 'lymphocyte', 'Monocyte', 'Neutrophil', 'Platelet']
# score = tf.nn.softmax(predictions[0])
# print(f"{class_labels[tf.argmax(score)]}")

def leukemia_model():
    CLIENT = InferenceHTTPClient(
        api_url="https://detect.roboflow.com",
        api_key="93J2JA4QhOvsFFy3ENF1"
    )

    document_file = st.file_uploader("Upload the Image of the Cell Here : ",
                                     type=["pdf", "docx", "png", "jpg", "jpeg", "webp"],
                                     accept_multiple_files=False)
    file_path = None

    if document_file:
        save_folder = "images"
        os.makedirs(save_folder, exist_ok=True)

        file_extension = document_file.name.split('.')[-1]

        file_path = os.path.join(save_folder, f"uploaded_image.{file_extension}")
        with open(file_path, "wb") as f:
            f.write(document_file.read())

    col1, col2 = st.columns(2)

    if file_path:
        uploaded_file = file_path
        result = CLIENT.infer(uploaded_file, model_id="wbc_dataset/1")
        # Load image
        image_path = file_path
        image = Image.open(image_path)

        new_width = 400
        aspect_ratio = image.height / image.width
        new_height = int(new_width * aspect_ratio)
        resized_image = image.resize((new_width, new_height))

        with col1:
            st.image(resized_image, caption='Uploaded Image')

        # Create draw object to draw bounding boxes
        draw = ImageDraw.Draw(resized_image)
        fig, ax = plt.subplots()
        ax.imshow(resized_image)

        for prediction in result["predictions"]:
            x, y, width, height = prediction["x"], prediction["y"], prediction["width"], prediction["height"]
            x_min = (x - width / 2) * new_width / result["image"]["width"]
            y_min = (y - height / 2) * new_height / result["image"]["height"]
            x_max = (x + width / 2) * new_width / result["image"]["width"]
            y_max = (y + height / 2) * new_height / result["image"]["height"]
            draw.rectangle(((x_min, y_min), (x_max, y_max)), outline="red")
            draw.text((x_min, y_min), f"{prediction['class']} - {round(prediction['confidence'] * 100, 2)} %",
                      fill="red")

        with col2:
            st.image(resized_image, caption='Uploaded Image with Bounding Boxes')

        for i, j in enumerate(result['predictions']):
            if result["predictions"][i]["class"] == "Neutrophil":
                with st.expander(
                        f"Neutrophil - {round(result['predictions'][i]['confidence'] * 100, 2)} % Confidence Score"):
                    st.write("""
                        Neutrophils are the most abundant type of white blood cell and are essential for fighting bacterial infections.
                        Low neutrophil counts, known as neutropenia, can occur as a side effect of chemotherapy used to treat leukemia.
                        Abnormal neutrophil counts can also be seen in various types of leukemia, such as acute myeloid leukemia (AML).
                        """)
            if result["predictions"][i]["class"] == "Basophil":
                with st.expander(
                        f"Basophil - {round(result['predictions'][i]['confidence'] * 100, 2)} % Confidence Score"):
                    st.write("""
                        Basophils are a type of white blood cell (leukocyte) involved in the body's immune response.
                        They play a role in allergic reactions and inflammation by releasing histamine and other chemicals.
                        In the context of leukemia, abnormal levels of basophils may indicate certain types of leukemia, such as chronic myeloid leukemia (CML), where elevated basophil counts are often observed.
                        """)
            if result["predictions"][i]["class"] == "Eosinophil":
                with st.expander(
                        f"Eosinophil - {round(result['predictions'][i]['confidence'] * 100, 2)} % Confidence Score"):
                    st.write("""
                       Eosinophils are another type of white blood cell involved in the immune response, particularly in combating parasitic infections and allergic reactions.
                        Elevated eosinophil counts may indicate allergies, asthma, parasitic infections, or certain types of leukemia, such as chronic eosinophilic leukemia.
                        """)
            if result["predictions"][i]["class"] == "Lymphocyte":
                with st.expander(
                        f"Lymphocyte - {round(result['predictions'][i]['confidence'] * 100, 2)} % Confidence Score"):
                    st.write("""
                        Lymphocytes are a type of white blood cell that plays a central role in the immune system's response to infection and disease.
                        They include B cells, T cells, and natural killer (NK) cells.
                        Abnormal levels of lymphocytes can be associated with various types of leukemia, such as acute lymphoblastic leukemia (ALL) or chronic lymphocytic leukemia (CLL).
                           """)
            if result["predictions"][i]["class"] == "Monocyte":
                with st.expander(
                        f"Monocyte - {round(result['predictions'][i]['confidence'] * 100, 2)} % Confidence Score"):
                    st.write("""
                        Monocytes are a type of white blood cell that helps to fight off bacteria, viruses, and other pathogens by engulfing and destroying them.
                        Elevated monocyte counts can be seen in certain types of leukemia, including acute monocytic leukemia.
                           """)
            if result["predictions"][i]["class"] == "Null":
                with st.expander(f"Null - {round(result['predictions'][i]['confidence'] * 100, 2)} % Confidence Score"):
                    st.write("""
                       The "null" class may represent either a category for cells that do not fall into any of the specific types mentioned above or a placeholder for missing or unclassified data.
                        In the context of leukemia classification, the presence of null cells may indicate a heterogeneous sample or a need for further investigation to determine the specific cell type.
                           """)

        # model = YOLO('../model/best.pt')
        #
        # document_file = st.file_uploader(f"Upload Image Here : ",
        #                                  type=["pdf", "docx", "png", "jpg", "jpeg", "webp"],
        #                                  accept_multiple_files=False)
        # if document_file is not None:
        #     save_folder = "images"
        #     os.makedirs(save_folder, exist_ok=True)
        #
        #     file_extension = document_file.name.split('.')[-1]
        #
        #     file_path = os.path.join(save_folder, f"uploaded_image.{file_extension}")
        #     with open(file_path, "wb") as f:
        #         f.write(document_file.read())
        #
        #     image = Image.open(file_path)
        #     image = np.array(image)
        #
        #     predictions = model(image)
        #     st.write(predictions)
        #
        #     if predictions[0].probs is not None:
        #         detected_class = predictions[0].probs
        #     else:
        #         detected_class = None
        #
        #     class_values = {
        #         1: 'Band_Neutrophils',
        #         2: 'Dyplastic_Cell',
        #         3: 'Giant_Platelet',
        #         4: 'Lymphoblast',
        #         5: 'Lymphocytes',
        #         6: 'Neutrophil',
        #         7: 'Promyelocytes',
        #         8: 'monocytes',
        #         9: 'myelocytes',
        #         10: 'not_cell',
        #         11: 'nucleated_RBC'
        #     }
        #     # st.write({"class_index": detected_class, "class_name": class_values})
        #     with st.expander(f"Prediction  : {detected_class}"):
        #         st.image(file_path, caption='Image', width=300)
        #     if detected_class == "Band Neutrophils":
        #         st.write(
        #             "These are immature neutrophils, a type of white blood cell. Neutrophils are essential components of the immune system and are among the first responders to infection or inflammation. Band neutrophils are typically found in the bloodstream when the body is fighting an infection or experiencing inflammation. They have a distinctive band-shaped nucleus and are released from the bone marrow into the bloodstream in response to infection.")
        #     elif detected_class == "Dysplastic Cell":
        #         st.write(
        #             "Dysplastic cells are abnormal cells that exhibit atypical morphology and structure. They may be seen in the bone marrow or peripheral blood of individuals with certain types of leukemia or other bone marrow disorders. Dysplastic changes can indicate a pre-cancerous condition or early stages of cancer.")
        #     elif detected_class == "Giant Platelet":
        #         st.write(
        #             "Platelets are small cell fragments in the blood that are crucial for blood clotting and wound healing. Giant platelets are larger than normal platelets and may be seen in various conditions such as immune thrombocytopenia, myelodysplastic syndromes, or other platelet disorders. They can indicate increased platelet turnover or abnormalities in platelet production.")
        #     elif detected_class == "Lymphoblast":
        #         st.write(
        #             "Lymphoblasts are immature precursor cells of lymphocytes, which are a type of white blood cell involved in the immune response. In the context of leukemia, abnormal lymphoblasts may accumulate in the bone marrow and peripheral blood, disrupting normal blood cell production. Lymphoblasts are characteristic of acute lymphoblastic leukemia (ALL), a type of blood cancer that primarily affects lymphoid cells.")
        #     elif detected_class == "Lymphocytes":
        #         st.write(
        #             "Lymphocytes are a type of white blood cell that plays a crucial role in the immune system's defense against infections and diseases. There are different types of lymphocytes, including T cells, B cells, and natural killer (NK) cells, each with specific functions in the immune response. Lymphocytes are involved in recognizing and targeting foreign pathogens, producing antibodies, and regulating immune responses.")
        #     elif detected_class == "Neutrophil":
        #         st.write(
        #             "Neutrophils are the most abundant type of white blood cell and play a vital role in the body's defense against bacterial and fungal infections. They are phagocytes, meaning they engulf and destroy pathogens such as bacteria and fungi. Neutrophils are characterized by their multi-lobed nucleus and are typically the first responders to sites of infection or tissue injury.")
        #     elif detected_class == "Promyelocytes":
        #         st.write(
        #             "Promyelocytes are immature cells in the myeloid lineage, which eventually differentiate into granulocytes such as neutrophils, eosinophils, and basophils. They are found in the bone marrow and represent an early stage of granulocyte development. Elevated levels of promyelocytes in the blood may indicate increased production of granulocytes in response to infection or inflammation.")
        #     elif detected_class == "Monocytes":
        #         st.write(
        #             "Monocytes are a type of white blood cell that plays a key role in immune defense and inflammation. They are phagocytic cells that engulf and digest pathogens, cellular debris, and foreign substances. Monocytes circulate in the bloodstream before migrating into tissues, where they differentiate into macrophages or dendritic cells, contributing to tissue repair and immune surveillance.")
        #     elif detected_class == "Myelocytes":
        #         st.write(
        #             "Myelocytes are precursor cells in the myeloid lineage, which give rise to mature granulocytes such as neutrophils, eosinophils, and basophils. They are found in the bone marrow and represent an intermediate stage of granulocyte development. Myelocytes differentiate from earlier precursor cells and undergo further maturation into mature granulocytes before being released into the bloodstream.")
        #     elif detected_class == "Not Cell" or detected_class is None:
        #         st.write(
        #             " This class indicates that the image does not contain a recognizable blood cell. It may represent background noise, artifacts, or non-cellular structures present in the image.")
        #     elif detected_class == "Nucleated RBC":
        #         st.write(
        #             "Red blood cells (RBCs) typically do not have a nucleus in mammals, but nucleated red blood cells (NRBCs) may be seen in certain conditions such as fetal development, bone marrow disorders, or severe anemia. The presence of NRBCs in peripheral blood may indicate increased erythropoietic activity or bone marrow stress, as seen in conditions like hemolytic anemia, leukemia, or myelodysplastic syndromes.")


def create_users_table():
    cursor.execute("CREATE DATABASE IF NOT EXISTS MedicalDiagnosisAssistant")
    cursor.execute("USE MedicalDiagnosisAssistant")

    cursor.execute("""CREATE TABLE IF NOT EXISTS users (
                                user_id INT AUTO_INCREMENT PRIMARY KEY,
                                user_name VARCHAR(255),
                                user_email VARCHAR(255),
                                user_password VARCHAR(255),
                                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                            )""")

    db_connection.commit()


def auth():
    st.header("INTELLIGENT MEDICAL DIAGNOSIS ASSISTANT")
    cred_option = st.selectbox("Do you want to Sign up or Login?", ("Sign Up", "Login"))
    placeholder = st.empty()

    if cred_option == "Sign Up":
        with placeholder.form("signup"):
            st.markdown("#### Enter the Credentials you want to use")
            username = st.text_input("Username")
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            password_confirm = st.text_input("Confirm Password", type="password")
            submit = st.form_submit_button("Sign Up")
            if submit:
                if username and email and password and password_confirm:
                    if "@" in email:
                        if password == password_confirm:
                            insert_query = "INSERT INTO users (user_name, user_email, user_password) VALUES (%s, %s, %s)"
                            user_data = (username, email, password)
                            cursor.execute(insert_query, user_data)
                            db_connection.commit()
                            st.success("User signed up successfully!")
                            time.sleep(2)
                            placeholder.empty()

                            select_query = "SELECT * FROM users WHERE user_email = %s"
                            cursor.execute(select_query, (email,))
                            user = cursor.fetchone()

                            st.session_state.signed_in = True
                            st.session_state.user_id = user[0]
                            st.session_state.username = user[1]
                            st.rerun()
                        else:
                            st.warning("The Password and Confirm Password Fields do Not Match")
                    else:
                        st.warning("Please Enter a valid Email Address")
                else:
                    st.warning("Please fill in all the necessary form fields")

    elif cred_option == "Login":
        with placeholder.form("login"):
            st.markdown("#### Enter your credentials")
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            submit = st.form_submit_button("Login")

            if submit:
                try:
                    select_query = "SELECT * FROM users WHERE user_email = %s"
                    cursor.execute(select_query, (email,))
                    user = cursor.fetchone()
                    if user and user[3] == password:
                        st.success(f"You are Successfully logged in as {user[1]}")
                        time.sleep(2)
                        placeholder.empty()
                        st.session_state.signed_in = True
                        st.session_state.user_id = user[0]
                        st.session_state.username = user[1]
                        st.rerun()
                    else:
                        st.warning("User Authentication Failed")
                except Exception as e:
                    st.warning(f"Error : {e}")


def create_breast_cancer_table():
    cursor.execute("""CREATE TABLE IF NOT EXISTS breast_cancer (
                                id INT AUTO_INCREMENT PRIMARY KEY,
                                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                                benign_prob FLOAT,
                                malignant_prob FLOAT,
                                radius_mean FLOAT,
                                texture_mean FLOAT,
                                perimeter_mean FLOAT,
                                area_mean FLOAT,
                                smoothness_mean FLOAT,
                                compactness_mean FLOAT,
                                concavity_mean FLOAT,
                                concave_points_mean FLOAT,
                                symmetry_mean FLOAT,
                                fractal_dimension_mean FLOAT,
                                radius_se FLOAT,
                                texture_se FLOAT,
                                perimeter_se FLOAT,
                                area_se FLOAT,
                                smoothness_se FLOAT,
                                compactness_se FLOAT,
                                concavity_se FLOAT,
                                concave_points_se FLOAT,
                                symmetry_se FLOAT,
                                fractal_dimension_se FLOAT,
                                radius_worst FLOAT,
                                texture_worst FLOAT,
                                perimeter_worst FLOAT,
                                area_worst FLOAT,
                                smoothness_worst FLOAT,
                                compactness_worst FLOAT,
                                concavity_worst FLOAT,
                                concave_points_worst FLOAT,
                                symmetry_worst FLOAT,
                                fractal_dimension_worst FLOAT
                            )""")

    db_connection.commit()
    # st.success("Breast cancer table created successfully")


def create_table_pancreatic_cancer():
    # Define the SQL query to create the table
    create_table_query = """
    CREATE TABLE IF NOT EXISTS pancreatic_cancer (
        id INT AUTO_INCREMENT PRIMARY KEY,
        age INT,
        gender VARCHAR(10),
        plasma FLOAT,
        creatinine FLOAT,
        hyaluronan FLOAT,
        reg1b FLOAT,
        trefoil FLOAT,
        reg1a FLOAT,
        prediction VARCHAR(255),
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """

    # Execute the SQL query to create the table
    cursor.execute(create_table_query)

    # Commit the changes to the database
    db_connection.commit()

    # st.success("Table created successfully")


def create_prostate_cancer_table():
    # Define the SQL query to create the table
    create_table_query = """
        CREATE TABLE IF NOT EXISTS prostate_cancer (
            id INT AUTO_INCREMENT PRIMARY KEY,
            radius FLOAT,
            texture FLOAT,
            perimeter FLOAT,
            area FLOAT,
            smoothness FLOAT,
            compactness FLOAT,
            symmetry FLOAT,
            fractal FLOAT,
            prediction VARCHAR(255),
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """

    # Execute the SQL query to create the table
    cursor.execute(create_table_query)

    # Commit the changes to the database
    db_connection.commit()


def insert_breast_cancer_data(data):
    query = """INSERT INTO breast_cancer (
                    benign_prob, malignant_prob,
                    radius_mean, texture_mean, perimeter_mean, area_mean,
                    smoothness_mean, compactness_mean, concavity_mean, concave_points_mean,
                    symmetry_mean, fractal_dimension_mean,
                    radius_se, texture_se, perimeter_se, area_se,
                    smoothness_se, compactness_se, concavity_se, concave_points_se,
                    symmetry_se, fractal_dimension_se,
                    radius_worst, texture_worst, perimeter_worst, area_worst,
                    smoothness_worst, compactness_worst, concavity_worst, concave_points_worst,
                    symmetry_worst, fractal_dimension_worst
                ) 
                VALUES (
                    %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s
                )"""
    cursor.execute(query, data)
    db_connection.commit()


def display_table_data_users(connection, table_name, column_names):
    if connection:
        try:
            cursor.execute(f"SELECT * FROM {table_name}")
            data = cursor.fetchall()
            if data:
                column_mapping = {old_name: new_name for old_name, new_name in zip(cursor.column_names, column_names)}
                renamed_data = [
                    {column_mapping.get(old_name, old_name): value for old_name, value in zip(cursor.column_names, row)}
                    for row in data]

                for row in renamed_data:
                    with st.expander(f"{row[column_names[0]]} - {row[column_names[2]]}"):
                        col1, col2, col3, col4, col5 = st.columns(5)
                        for i, (key, value) in enumerate(row.items()):
                            if i % 5 == 0:
                                col1.write(f"**{key}**: {value}")
                            elif i % 5 == 1:
                                col2.write(f"**{key}**: {value}")
                            elif i % 5 == 2:
                                col3.write(f"**{key}**: {value}")
                            elif i % 5 == 3:
                                col4.write(f"**{key}**: {value}")
                            elif i % 5 == 4:
                                col5.write(f"**{key}**: {value}")

                        record_choice = st.radio(f"What do you want to do with the record id {row[column_names[0]]}?",
                                                 ["View", "Update", "Delete"], horizontal=True)
                        if record_choice == "View":
                            pass
                        elif record_choice == "Update":
                            col1_1, col1_2 = st.columns(2)
                            with col1_1:
                                new_username = st.text_input("Enter the New Username", value=row[column_names[1]])
                                new_password = st.text_input("Enter the New Password", type="password")
                            with col1_2:
                                new_email = st.text_input("Enter the New Email Address", value=row[column_names[2]])
                                confirm_new_pass = st.text_input("Confirm the New Password", type="password")
                            confirm_update = st.button(f"Confirm Update Record {row[column_names[0]]}")
                            if confirm_update:
                                try:
                                    if confirm_new_pass == new_password:
                                        sql = """UPDATE users 
                                                     SET user_name = %s, user_email = %s, user_password = %s
                                                     WHERE user_id = %s"""
                                        val = (new_username, new_email, new_password, row[column_names[0]])
                                        cursor.execute(sql, val)
                                        db_connection.commit()
                                        st.success("Record Updated Successfully")
                                    else:
                                        st.warning("The two passwords you entered do not match")
                                except Exception as e:
                                    print(e)
                        elif record_choice == "Delete":
                            st.write("Are you sure you want to delete this record?")
                            cancel_delete = st.button(f"No, Cancel Deletion of id {row[column_names[0]]}")
                            if cancel_delete:
                                pass
                            confirm_delete = st.button(f"Yes, Delete Record id {row[column_names[0]]}")
                            if confirm_delete:
                                sql = "DELETE FROM users WHERE user_id = %s"
                                cursor.execute(sql, (row[column_names[0]],))
                                connection.commit()
                                st.success("User deleted successfully.")

            else:
                st.info("No data available in the table.")
        except Exception as e:
            st.error(f"Error fetching data from the table: {e}")


def display_table_data_breast_cancer(connection, table_name, column_names):
    if connection:
        try:
            cursor.execute(f"SELECT * FROM {table_name}")
            data = cursor.fetchall()
            if data:
                column_mapping = {old_name: new_name for old_name, new_name in zip(cursor.column_names, column_names)}
                renamed_data = [
                    {column_mapping.get(old_name, old_name): value for old_name, value in zip(cursor.column_names, row)}
                    for row in data]
                counter = 1
                for row in renamed_data:
                    probabilities = [row[column_names[2]], row[column_names[3]]]
                    max_prob = max(probabilities)
                    if probabilities.index(max_prob) == 0:
                        expander_name = f"Benign Probability : {row[column_names[2]]} % and Malignant Probability :{row[column_names[3]]} %"
                    elif probabilities.index(max_prob) == 1:
                        expander_name = f"Malignant Probability : {row[column_names[3]]} % and Benign Probability : {row[column_names[2]]} %"
                    else:
                        expander_name = f"Benign Probability : {row[column_names[2]]} % and Malignant Probability :{row[column_names[3]]} %"

                    with st.expander(expander_name):
                        col1, col2, col3, col4 = st.columns(4)
                        for i, (key, value) in enumerate(row.items()):
                            if i % 4 == 0:
                                col1.write(f"**{key}**: {value}")
                            elif i % 4 == 1:
                                col2.write(f"**{key}**: {value}")
                            elif i % 4 == 2:
                                col3.write(f"**{key}**: {value}")
                            elif i % 4 == 3:
                                col4.write(f"**{key}**: {value}")
                        record_choice = st.radio(f"What do you want to do with the record id {row[column_names[0]]}?",
                                                 ["View", "Delete"], horizontal=True)
                        if record_choice == "Delete":
                            st.write("Are you sure you want to delete this record?")
                            cancel_delete = st.button(f"No, Cancel Deletion of id {row[column_names[0]]}")
                            if cancel_delete:
                                pass
                            confirm_delete = st.button(f"Yes, Delete Record id {row[column_names[0]]}")
                            if confirm_delete:
                                sql = "DELETE FROM breast_cancer WHERE id = %s"
                                cursor.execute(sql, (row[column_names[0]],))
                                connection.commit()
                                st.success("Record deleted successfully.")

            else:
                st.info("No data available in the table.")
        except Exception as e:
            st.error(f"Error fetching data from the table: {e}")


def display_table_data_pancreatic_cancer(connection, table_name, column_names):
    try:
        cursor.execute(f"SELECT * FROM {table_name}")
        data = cursor.fetchall()
        if data:
            column_mapping = {old_name: new_name for old_name, new_name in zip(cursor.column_names, column_names)}
            renamed_data = [
                {column_mapping.get(old_name, old_name): value for old_name, value in zip(cursor.column_names, row)}
                for row in data]
            for row in renamed_data:
                with st.expander(f"{row['id']} - {row['prediction']}"):
                    col1, col2, col3, col4 = st.columns(4)
                    for i, (key, value) in enumerate(row.items()):
                        if i % 4 == 0:
                            col1.write(f"**{key}**: {value}")
                        elif i % 4 == 1:
                            col2.write(f"**{key}**: {value}")
                        elif i % 4 == 2:
                            col3.write(f"**{key}**: {value}")
                        elif i % 4 == 3:
                            col4.write(f"**{key}**: {value}")

                    record_choice = st.radio(f"What do you want to do with the record id {row[column_names[0]]}?",
                                             ["View", "Delete"], key=row[column_names[0]])
                    if record_choice == "Delete":
                        st.write(f"Are you sure you want to delete this record with id {row[column_names[0]]}?")
                        cancel_delete = st.button(f"No, Cancel Deletion of id {row[column_names[0]]}")
                        if cancel_delete:
                            pass
                        confirm_delete = st.button(f"Yes, Delete Record with id {row[column_names[0]]}")
                        if confirm_delete:
                            cursor.execute(f"DELETE FROM {table_name} WHERE id = %s", (row[column_names[0]],))
                            connection.commit()
                            st.success("Record deleted successfully.")
        else:
            st.info("No data available in the table.")
    except Exception as e:
        st.error(f"Error fetching data from the table: {e}")


def display_table_prostate_cancer(connection, table_name, column_names):
    try:
        cursor.execute(f"SELECT * FROM {table_name}")
        data = cursor.fetchall()
        if data:
            column_mapping = {old_name: new_name for old_name, new_name in zip(cursor.column_names, column_names)}
            renamed_data = [
                {column_mapping.get(old_name, old_name): value for old_name, value in zip(cursor.column_names, row)}
                for row in data]
            for row in renamed_data:
                with st.expander(f"{row['id']} - {row['prediction']}"):
                    col1, col2, col3, col4 = st.columns(4)
                    for i, (key, value) in enumerate(row.items()):
                        if i % 4 == 0:
                            col1.write(f"**{key}**: {value}")
                        elif i % 4 == 1:
                            col2.write(f"**{key}**: {value}")
                        elif i % 4 == 2:
                            col3.write(f"**{key}**: {value}")
                        elif i % 4 == 3:
                            col4.write(f"**{key}**: {value}")

                    record_choice = st.radio(f"What do you want to do with the record id {row[column_names[0]]}?",
                                             ["View", "Delete"], key=row[column_names[0]])
                    if record_choice == "Delete":
                        st.write(f"Are you sure you want to delete this record with id {row[column_names[0]]}?")
                        cancel_delete = st.button(f"No, Cancel Deletion of id {row[column_names[0]]}")
                        if cancel_delete:
                            pass
                        confirm_delete = st.button(f"Yes, Delete Record with id {row[column_names[0]]}")
                        if confirm_delete:
                            cursor.execute(f"DELETE FROM {table_name} WHERE id = %s", (row[column_names[0]],))
                            connection.commit()
                            st.success("Record deleted successfully.")
        else:
            st.info("No data available in the table.")
    except Exception as e:
        st.error(f"Error fetching data from the table: {e}")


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

        insert_query = """
                INSERT INTO pancreatic_cancer (age, gender, plasma, creatinine, hyaluronan, reg1b, trefoil, reg1a, prediction)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """

        # Execute the SQL query to insert data into the table
        cursor.execute(insert_query, (age, gender, plasma_level, creatinine, lyv, reg1b, tff, reg1a, prediction))

        # Commit the changes to the database
        db_connection.commit()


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

            # Execute the SQL query to insert data into the table
            cursor.execute(insert_query, (
                radius, texture, perimeter, area, smoothness, compactness, symmetry, fractal_dimension, prediction))

            # Commit the changes to the database
            db_connection.commit()


def main():
    st.set_page_config(
        page_title="Cancer Predictor",
        page_icon=":microscope:",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    if "signed_in" not in st.session_state:
        st.session_state.signed_in = False
        st.session_state.user_id = ""
        st.session_state.username = ""

    create_users_table()
    create_breast_cancer_table()
    create_table_pancreatic_cancer()
    create_prostate_cancer_table()

    if not st.session_state.signed_in:
        auth()
    if "signed_in" in st.session_state:
        try:
            if st.session_state.signed_in is True:
                if st.session_state.username == "Admin":
                    st.subheader("Admin Panel")
                    admin_choice = st.selectbox("What do you want to View",
                                                ("Users", "Breast Cancer", "Prostate Cancer", "Pancreatic Cancer"))
                    if admin_choice == "Users":
                        column_names = ["ID", "Username", "Email", "Password", "Timestamp"]
                        display_table_data_users(db_connection, "users", column_names)
                    elif admin_choice == "Breast Cancer":
                        column_names = [
                            "id",
                            "timestamp",
                            "benign_prob",
                            "malignant_prob",
                            "radius_mean",
                            "texture_mean",
                            "perimeter_mean",
                            "area_mean",
                            "smoothness_mean",
                            "compactness_mean",
                            "concavity_mean",
                            "concave_points_mean",
                            "symmetry_mean",
                            "fractal_dimension_mean",
                            "radius_se",
                            "texture_se",
                            "perimeter_se",
                            "area_se",
                            "smoothness_se",
                            "compactness_se",
                            "concavity_se",
                            "concave_points_se",
                            "symmetry_se",
                            "fractal_dimension_se",
                            "radius_worst",
                            "texture_worst",
                            "perimeter_worst",
                            "area_worst",
                            "smoothness_worst",
                            "compactness_worst",
                            "concavity_worst",
                            "concave_points_worst",
                            "symmetry_worst",
                            "fractal_dimension_worst"
                        ]

                        display_table_data_breast_cancer(db_connection, "breast_cancer", column_names)

                    elif admin_choice == "Pancreatic Cancer":
                        column_names = ['id', 'age', 'gender', 'plasma', 'creatinine', 'hyaluronan', 'reg1b', 'trefoil',
                                        'reg1a', 'prediction', 'timestamp']
                        display_table_data_pancreatic_cancer(db_connection, "pancreatic_cancer", column_names)
                    elif admin_choice == "Prostate Cancer":
                        column_names = ['id', 'radius', 'texture', 'perimeter', 'area', 'smoothness', 'compactness',
                                        'symmetry', 'fractal', 'prediction', 'timestamp']
                        display_table_prostate_cancer(db_connection, "prostate_cancer", column_names)

                else:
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
        except Exception as e:
            st.warning(e)


if __name__ == "__main__":
    main()
