import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import Adam, Adamax
import os
from PIL import Image, ImageDraw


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



def main():
    st.header("Colon Cancer Detection")
    colon_cancer()


if __name__ == "__main__":
    main()