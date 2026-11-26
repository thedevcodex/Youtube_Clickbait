import streamlit as st
import tensorflow as tf
import joblib

model = tf.keras.models.load_model('youtube_clickbait.keras')
scaler = joblib.load('scaler.pkl')


st.set_page_config(
    page_title = "Youtube Clickbait Prediction",
    page_icon = "https://img.icons8.com/?size=100&id=9a46bTk3awwI&format=png&color=000000",
    layout = "wide",
    initial_sidebar_state= "expanded"
)
st.markdown("""
<style>
.stApp{
background: linear-gradient(brown, blue, red)
}
html, body, [class*="st-"] {
    font-size: 18px;
}
}""",unsafe_allow_html=True)

st.title("Youtube Clickbait Prediction ▶️")
col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    st.image("Banner@1x.png", width=800)

tab1,tab2,tab3 = st.tabs(["Home","Prediction","About"])


with tab1:
    st.container()
    st.markdown("""
Project name: YouTube Clickbait Detector



Subtitle: AI-powered Clickbait Detection



- Identifies attention-grabbing YouTube titles.
- Detects exaggerated or misleading headlines.
- Uses Artificial Neural Networks (ANN).
- Analyzes and classifies video titles.
- Predicts two categories:
  - Clickbait
  - Non-Clickbait


""")

with tab2:
    with st.form("Details"):
        col1,col2 = st.columns(2)
        with col1:
            title_length = st.number_input("Enter Title Length",0)
            caps_count = st.number_input("Enter Captital Letters Count",0)
            punch_count = st.number_input("Enter Punctuation Count",0)
            number_count = st.selectbox("Has Number In Title",["Yes","No"])
            has_number = {
                "Yes":1,
                "No":0
            }
            number_counted_encoded = has_number[number_count]
        with col2:
            emoji_count = st.number_input("Enter Number of Emoji's",0)
            clickbait_count = st.number_input("Enter Clickbait Phrase Count like this 'You Won't Believe!'",0)
            vid_cat = st.selectbox("Select Video Category",["Education",'Entertainment','Gaming','Lifestyle','News','Tech'])
            video = {
                "Education":(1,0,0,0,0,0),
                'Entertainment':(0,1,0,0,0,0),
                'Gaming':(0,0,1,0,0,0),
                'Lifestyle':(0,0,0,1,0,0),
                'News':(0,0,0,0,1,0),
                'Tech':(0,0,0,0,0,1)
            }
            Education,Entertainment,Gaming,Lifestyle,News,Tech = video[vid_cat]

            data = [[title_length,caps_count,punch_count,number_counted_encoded,emoji_count,clickbait_count,Education,Entertainment,Gaming,Lifestyle,News,Tech]]
            input_data = scaler.transform(data)
        st.write("")
        if st.form_submit_button('Predict'):
                if(title_length==0):
                    print("Please Fill Title Length Field!")
                else:
                    prediction = model.predict(input_data)
                    if prediction[0][0]>=0.5:
                        st.success(f"Predicted: Clickbait")
                    else:
                        st.success(f"Predicted: Not Clickbait")
    st.caption("Developed by thedevcodex")

with tab3:
    st.markdown("""This application predicts whether a **YouTube video title is Clickbait or Non-Clickbait** using an Artificial Neural Network (ANN) model.

Enter the required title details, and the model will analyze the information and predict whether the title is clickbait or non-clickbait.

**Developed by:** **TheDevCodex**

* 🔗 **LinkedIn:** https://www.linkedin.com/in/sudha-sudalaimani-0a551a322/
* 💻 **GitHub:** https://github.com/thedevcodex

Thank you for using this application!""")
