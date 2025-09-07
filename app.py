# app.py
import streamlit as st
import joblib
import re

st.set_page_config(page_title="Doctor AI (ML)", page_icon="🩺")
st.title("🩺 HealthCare Chatbot")

# ----------------------------
# Load model + vectorizer
# ----------------------------
MODEL_FILE = "chatbot_model.pkl"
VECT_FILE = "vectorizer.pkl"

try:
    model = joblib.load(MODEL_FILE)
    vectorizer = joblib.load(VECT_FILE)
except Exception as e:
    st.error(
        "Model or vectorizer not found. Run `python train_model.py` in the project folder first."
    )
    st.stop()

# ----------------------------
# Knowledge base for responses
# ----------------------------
CONDITIONS = {
    "common_cold": {
        "name": "Common cold",
        "advice": "Rest, hydration, paracetamol if needed.",
        "home_remedies": "Warm fluids, honey with ginger, saline gargles, steam inhalation."
    },
    "flu": {
        "name": "Flu (Influenza)",
        "advice": "Hydration, rest, consult doctor if worsening.",
        "home_remedies": "Warm soup, ginger tea, rest in a warm room."
    },
    "migraine": {
        "name": "Migraine",
        "advice": "Dark room, hydration, doctor consult if frequent.",
        "home_remedies": "Cold compress on head, peppermint tea, relaxation techniques."
    },
    "gastritis": {
        "name": "Gastritis (Stomach inflammation)",
        "advice": "Avoid spicy/oily food; eat light meals and avoid late-night heavy meals.",
        "home_remedies": "Drink cold milk, ginger tea, chew basil leaves (tulsi)."
    },
    "arthritis": {
        "name": "Arthritis (Joint inflammation)",
        "advice": "Gentle exercise; consult doctor for diagnosis/treatment.",
        "home_remedies": "Turmeric milk, warm compress, light yoga, omega-3 rich food."
    },
    "back_pain": {
        "name": "Back pain",
        "advice": "Correct posture, light stretching; see doctor if pain persists.",
        "home_remedies": "Hot compress, gentle stretches, turmeric milk."
    },
    "eye_pain": {
        "name": "Eye Pain",
        "advice": "Avoid screen strain, rest eyes, consult doctor if persistent.",
        "home_remedies": "Cold compress, cucumber slices on eyes, rose water drops."
    },
    "heart_disease": {
        "name": "Heart Disease",
        "advice": "Seek cardiologist guidance, follow a heart-healthy diet, avoid smoking.",
        "home_remedies": "Garlic, flaxseed, daily walking, reduce salt intake."
    },
    "cancer": {
        "name": "Cancer",
        "advice": "Seek immediate medical consultation; treatment is highly individualized.",
        "home_remedies": "Supportive care: turmeric, green tea, antioxidant-rich foods (not a replacement for treatment)."
    },
    "diabetes": {
        "name": "Diabetes",
        "advice": "Maintain healthy diet, monitor sugar levels, consult doctor for medication.",
        "home_remedies": "Cinnamon water, bitter gourd juice, regular exercise, avoid sugary foods."
    },
    "hypertension": {
        "name": "Hypertension",
        "advice": "Reduce salt intake, manage stress, follow up with your clinician.",
        "home_remedies": "Garlic, hibiscus tea, meditation, deep breathing exercises."
    },
    "acidity": {
        "name": "Acidity / Heartburn",
        "advice": "Avoid spicy or fatty meals; don't lie down immediately after eating.",
        "home_remedies": "Cold milk, ginger tea, chew fennel seeds."
    },
    "leg_pain": {
        "name": "Leg pain",
        "advice": "Rest, avoid overexertion; consult doctor if swelling or persistent pain.",
        "home_remedies": "Warm compress, gentle massage, turmeric milk, stretching."
     },
    "neck_pain": {
        "name": "Neck pain",
        "advice": "Correct posture, avoid long screen time; consult doctor if chronic.",
        "home_remedies": "Hot compress, gentle neck stretches, ergonomic pillow."
    }

}



# ----------------------------
# Minor normalization helpers
# ----------------------------
def normalize_text(text: str) -> str:
    text = text.lower().strip()
    # collapse punctuation to spaces
    text = re.sub(r"[^\w\s]", " ", text)
    # common phrasings to encourage vectorizer matching
    text = text.replace("'", "")
    return text

def user_asked_remedies(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in ["remedy", "remedies", "home remedy", "home remedies", "home"])

# ----------------------------
# Chat UI + logic
# ----------------------------
if "history" not in st.session_state:
    st.session_state.history = [
        {"role": "assistant", "content": "Hi! I’m Doctor AI. Tell me your symptoms."}
    ]

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

# Show chat history
for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Input
prompt = st.chat_input("Describe your symptoms… (e.g., 'I have stomach pain and vomiting')")

if prompt:
    st.session_state.history.append({"role": "user", "content": prompt})

    clean = normalize_text(prompt)

    # If user only asks for remedies and there is a last prediction stored, reuse it
    if user_asked_remedies(clean) and st.session_state.last_prediction:
        predicted_disease = st.session_state.last_prediction
        prob = None
    else:
        # Predict using the vectorizer + model
        X_new = vectorizer.transform([clean])
        try:
            predicted_disease = model.predict(X_new)[0]
            # get probability if available
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_new)[0]
                cls_index = list(model.classes_).index(predicted_disease)
                prob = float(probs[cls_index])
            else:
                prob = None
        except Exception:
            predicted_disease = None
            prob = None

    # Build reply
    if predicted_disease and predicted_disease in CONDITIONS:
        c = CONDITIONS[predicted_disease]
        # remember the last prediction
        st.session_state.last_prediction = predicted_disease

        conf_text = f" (confidence {round(prob*100)}%)" if prob is not None else ""
        reply = f"Possible: **{c['name']}**{conf_text}\n\n"
        reply += f"👉 Advice: {c['advice']}\n"

        # Show home remedies only when the user explicitly asks
        if user_asked_remedies(clean):
            reply += f"\n🌿 Home remedies: {c['home_remedies']}\n"

    else:
        reply = "I couldn't identify a clear condition from that. Please describe more symptoms (e.g., 'fever and cough', 'stomach pain and vomiting')."

    st.session_state.history.append({"role": "assistant", "content": reply})
    st.rerun()
