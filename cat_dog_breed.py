import streamlit as st
from fastai.vision.all import *
import pathlib
import platform

if platform.system() == "Windows":
    pathlib.PosixPath = pathlib.WindowsPath
else:
    pathlib.WindowsPath = pathlib.PosixPath


def extract_breed(file_path):
    path = Path(file_path)
    result = path.stem
    parts = result.split("_")
    #print(parts)
    result = "_".join(parts[:-1])
    return result

# load our pre-trained model
cat_dog_breed_model = load_learner("cat_vs_dog_model_2_7_19.pkl")



# Define a function to make predictions
def predict(image):
    img = PILImage.create(image)  # Use PILImage.create to open the image
    resized = img.resize((224, 224))
    prediction = cat_dog_breed_model.predict(resized)
    breed_index = prediction[1].item()
    accuracy = prediction[2][breed_index]
    # print(prediction)
    #breed_dictionary = dls.vocab
    # print(type(prediction[2]))
    # for i, prob in enumerate(prediction[2]):
    #    print(f"{breed_dictionary[i]} = {prob:.4f}%")

    # img.show(title=f"{prediction[0]} - {(accuracy * 100):.2f}%")
    if accuracy >= 0.99:
        return f"{prediction[0]} - {(accuracy * 100):.2f}%"
    else:
        return f"NOT SURE, I am {(accuracy * 100):.2f}% sure that it is <b>{prediction[0].upper()}</b>"

st.title("Cat and Dog Breed")
st.text("Built by Gamas Chang")



uploaded_file = st.file_uploader("Choose as image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Display the uploaded image
    st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)

    prediction = predict(uploaded_file)
    #st.write(prediction)
    st.html(prediction)
    #st.markdown(prediction, unsafe_allow_html=False)

    # Make predictions on the uploaded image
    # if st.button("Predict"):
    #     prediction = predict(uploaded_file)
    #     st.write(prediction)

# Add a footer
st.text("Built with Streamlit and Fastai")

