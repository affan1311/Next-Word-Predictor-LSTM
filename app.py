import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -------------------------
# Load assets
# -------------------------
@st.cache_resource
def load_assets():
    model = load_model("lstm_model.h5")
    
    with open("tokenizer.pickle", "rb") as f:
        tokenizer = pickle.load(f)
    
    with open("max_len.pickle", "rb") as f:
        max_len = pickle.load(f)
    
    return model, tokenizer, max_len

model, tokenizer, max_len = load_assets()

# -------------------------
# Prediction function
# -------------------------
def predict_next_word(text):
    token_list = tokenizer.texts_to_sequences([text])[0]
    token_list = pad_sequences([token_list], maxlen=max_len-1, padding='pre')
    
    predicted = np.argmax(model.predict(token_list, verbose=0), axis=-1)
    
    # Convert index to word
    for word, index in tokenizer.word_index.items():
        if index == predicted:
            return word
    return ""

# -------------------------
# UI
# -------------------------
st.set_page_config(page_title="Next Word Predictor", page_icon="🤖")

st.title("🤖 Next Word Prediction App")
st.write("Type a sentence and let the AI predict the next word!")

# Input box
user_input = st.text_input("Enter your text:", "")

# Number of words to generate
num_words = st.slider("Number of words to predict:", 1, 10, 3)

# Predict button
if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text")
    else:
        result = user_input
        
        for _ in range(num_words):
            next_word = predict_next_word(result)
            result += " " + next_word
        
        st.success("Generated Text:")
        st.write(result)