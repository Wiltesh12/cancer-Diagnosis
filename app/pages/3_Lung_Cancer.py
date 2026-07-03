import streamlit as st
import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.optimizers import Adam, Adamax
from PIL import Image, ImageDraw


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



def main():
    lung_cancer()

if __name__ == "__main__":
    main()