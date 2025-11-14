import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Page config
st.set_page_config(page_title="Breast Cancer Classifier", layout="wide")

st.title("🏥 Breast Cancer Classification")

# Sidebar
page = st.sidebar.selectbox("Select Page", ["Prediction", "Model Training", "Dataset"])

# Load data function
@st.cache_data
def load_data():
    breast_cancer = datasets.load_breast_cancer()
    df = pd.DataFrame(breast_cancer.data, columns=breast_cancer.feature_names)
    df['label'] = breast_cancer.target
    return df, breast_cancer.feature_names

df, feature_names = load_data()

# Train model function
@st.cache_resource
def train_model():
    import tensorflow as tf
    from tensorflow import keras
    
    # Prepare data
    X = df.drop('label', axis=1).values
    y = df['label'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Build model
    model = keras.Sequential()
    model.add(keras.layers.Dense(20, activation='relu', input_shape=(30,)))
    model.add(keras.layers.Dense(2, activation='sigmoid'))
    
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    history = model.fit(X_train, y_train, validation_split=0.1, epochs=10, verbose=0)
    
    _, accuracy = model.evaluate(X_test, y_test, verbose=0)
    
    return model, scaler, history, accuracy

model, scaler, history, test_accuracy = train_model()

# PREDICTION PAGE
if page == "Prediction":
    st.header("🔮 Predict Tumor Type")
    
    method = st.radio("Choose input method:", ["Example Data", "Manual Input"])
    
    if method == "Example Data":
        st.success("Using example benign tumor data")
        input_data = [11.76, 21.6, 74.72, 427.9, 0.08637, 0.04966, 0.01657, 0.01115, 
                      0.1495, 0.05888, 0.4062, 1.21, 2.635, 28.47, 0.005857, 0.009758, 
                      0.01168, 0.007445, 0.02406, 0.001769, 12.98, 25.72, 82.98, 516.5, 
                      0.1085, 0.08615, 0.05523, 0.03715, 0.2433, 0.06563]
        
        with st.expander("View values"):
            for i, name in enumerate(feature_names):
                st.text(f"{name}: {input_data[i]}")
    
    else:
        st.info("Enter all 30 feature values")
        input_data = []
        
        cols = st.columns(2)
        for i in range(30):
            with cols[i % 2]:
                val = st.number_input(
                    feature_names[i],
                    value=float(df[feature_names[i]].mean()),
                    format="%.5f",
                    key=f"input_{i}"
                )
                input_data.append(val)
    
    if st.button("Classify Tumor", type="primary"):
        # Make prediction
        input_array = np.array(input_data).reshape(1, -1)
        input_scaled = scaler.transform(input_array)
        prediction = model.predict(input_scaled, verbose=0)
        
        pred_label = np.argmax(prediction[0])
        confidence = prediction[0][pred_label] * 100
        
        st.markdown("---")
        st.subheader("Result:")
        
        if pred_label == 0:
            st.error(f"🔴 **MALIGNANT** - Confidence: {confidence:.2f}%")
        else:
            st.success(f"🟢 **BENIGN** - Confidence: {confidence:.2f}%")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Malignant Probability", f"{prediction[0][0]*100:.2f}%")
        with col2:
            st.metric("Benign Probability", f"{prediction[0][1]*100:.2f}%")
        
        # Plot
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.barh(['Malignant', 'Benign'], 
                [prediction[0][0]*100, prediction[0][1]*100],
                color=['red', 'green'])
        ax.set_xlabel('Probability (%)')
        st.pyplot(fig)

# MODEL TRAINING PAGE
elif page == "Model Training":
    st.header("📊 Model Performance")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Test Accuracy", f"{test_accuracy*100:.2f}%")
    with col2:
        st.metric("Training Epochs", "10")
    with col3:
        st.metric("Hidden Neurons", "20")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Training Accuracy")
        fig1, ax1 = plt.subplots()
        ax1.plot(history.history['accuracy'], marker='o', label='Train')
        ax1.plot(history.history['val_accuracy'], marker='s', label='Validation')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        st.pyplot(fig1)
    
    with col2:
        st.subheader("Training Loss")
        fig2, ax2 = plt.subplots()
        ax2.plot(history.history['loss'], marker='o', label='Train')
        ax2.plot(history.history['val_loss'], marker='s', label='Validation')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        st.pyplot(fig2)
    
    st.markdown("---")
    st.subheader("Model Architecture")
    st.code("""
Input Layer:  30 features
Hidden Layer: 20 neurons (ReLU activation)
Output Layer: 2 neurons (Sigmoid activation)
Optimizer:    Adam
Loss:         Sparse Categorical Crossentropy
    """)

# DATASET PAGE
else:
    st.header("📈 Dataset Information")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Samples", len(df))
    with col2:
        st.metric("Features", 30)
    with col3:
        st.metric("Malignant", (df['label']==0).sum())
    with col4:
        st.metric("Benign", (df['label']==1).sum())
    
    st.markdown("---")
    
    st.subheader("Data Preview")
    st.dataframe(df.head(10))
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Class Distribution")
        fig, ax = plt.subplots()
        counts = df['label'].value_counts()
        ax.bar(['Malignant', 'Benign'], [counts[0], counts[1]], color=['red', 'green'])
        ax.set_ylabel('Count')
        st.pyplot(fig)
    
    with col2:
        st.subheader("Summary Statistics")
        st.dataframe(df.describe().iloc[:3])
    
    st.markdown("---")
    st.subheader("Feature Names")
    st.write(list(feature_names))

st.markdown("---")
st.caption("⚠️ For educational purposes only")