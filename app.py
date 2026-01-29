import streamlit as st
import numpy as np
import joblib
import os
import pdfplumber
from google import genai
from dotenv import load_dotenv

# ======================================
# ✅ Load Gemini API Key
# ======================================
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

client = None
if api_key:
    client = genai.Client(api_key=api_key)

# ======================================
# ✅ Load Saved Model + Tools
# ======================================
model = joblib.load("resume_model.pkl")
embedder = joblib.load("embedder.pkl")
scaler = joblib.load("scaler.pkl")

# ======================================
# ✅ Class Labels
# ======================================
class_names = ["Reject ❌", "Hire ✅"]

# ======================================
# ✅ PDF Text Extraction Function
# ======================================
def extract_text_from_pdf(uploaded_file):
    text = ""
    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() + "\n"
    return text

# ======================================
# ✅ Gemini Feedback Function
# ======================================
def get_gemini_feedback(resume_text):

    if client is None:
        return "⚠ Gemini API key not found."

    prompt = f"""
    You are an ATS Resume Screening Expert.

    Resume Content:
    {resume_text}

    Give feedback in 4 points:
    1. Strengths
    2. Missing Skills
    3. Resume Improvements
    4. Hiring Recommendation
    """

    response = client.models.generate_content(
        model="gemini-flash-latest",
        contents=prompt
    )

    return response.text


# ======================================
# ✅ Streamlit UI
# ======================================
st.title("🤖 ATS Resume Screening System")
st.write("Upload a Resume PDF OR Enter Details Manually")

st.markdown("---")

# ======================================
# ✅ Resume Upload Section
# ======================================
uploaded_resume = st.file_uploader(
    "📄 Upload Resume PDF",
    type=["pdf"]
)

resume_text = ""

if uploaded_resume is not None:
    st.success("✅ Resume Uploaded Successfully!")

    resume_text = extract_text_from_pdf(uploaded_resume)

    st.subheader("📌 Extracted Resume Text Preview")
    st.text(resume_text[:1000])

st.markdown("---")

# ======================================
# ✅ Manual Inputs (Optional)
# ======================================
skills = st.text_area("Enter Candidate Skills (optional)")
job_role = st.text_input("Target Job Role (optional)")

experience = st.number_input("Years of Experience", 0, 40, 2)
projects = st.number_input("Projects Completed", 0, 50, 3)
ai_score = st.slider("AI Resume Score (0-100)", 0, 100, 70)

st.markdown("---")

# ======================================
# ✅ Predict Button
# ======================================
if st.button("📌 Screen Resume"):

    # If resume uploaded, use extracted text
    if resume_text.strip() != "":
        text = resume_text

    # Else use manual text
    else:
        if skills.strip() == "" or job_role.strip() == "":
            st.warning("⚠ Please upload a resume OR enter Skills + Job Role.")
            st.stop()

        text = skills + " " + job_role

    # ======================================
    # Step 1: Text Embedding
    # ======================================
    text_embedding = embedder.encode([text])

    # ======================================
    # Step 2: Numeric Features Scaling
    # ======================================
    numeric_data = np.array([[experience, projects, ai_score]])
    numeric_scaled = scaler.transform(numeric_data)

    # ======================================
    # Step 3: Combine Features
    # ======================================
    final_input = np.hstack((text_embedding, numeric_scaled))

    # ======================================
    # Step 4: Prediction
    # ======================================
    prediction = model.predict(final_input)[0]
    prob = model.predict_proba(final_input)[0]

    decision = class_names[prediction]

    st.subheader("📌 ATS Prediction Result")

    if prediction == 1:
        st.success(f"✅ Decision: {decision}")
    else:
        st.error(f"❌ Decision: {decision}")

    st.write(f"Hire Probability: {prob[1]*100:.2f}%")
    st.write(f"Reject Probability: {prob[0]*100:.2f}%")

    st.markdown("---")

    # ======================================
    # Gemini Feedback Section
    # ======================================
    st.subheader("🤖 Gemini Resume Feedback")

    with st.spinner("Generating feedback..."):
        feedback = get_gemini_feedback(text)

    st.write(feedback)
