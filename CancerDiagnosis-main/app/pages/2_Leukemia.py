import streamlit as st
from inference_sdk import InferenceHTTPClient
from PIL import Image, ImageDraw
import os
import matplotlib.pyplot as plt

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


def main():
    st.header("Leukemia Detection")
    leukemia_model()


if __name__ == "__main__":
    main()
