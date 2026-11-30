# streamlit UI
import streamlit as st
import pandas as pd
import pickle


st.set_page_config(
    page_title="Customer Segmentation", page_icon="mall.png", layout="wide"
)


with st.sidebar:
    st.title("Customer Segmentation")
    st.image("mall.png")


# load the model and categories
with open("kmeans_customer_segmentation.pkl", "rb") as file:
    saved_model = pickle.load(file)

kmeans = saved_model["model"]
scaler = saved_model["scaler"]
cluster_category = saved_model["categories"]


# load the dataset
df = pd.read_csv("mall_customers_clustered.csv")


# user input
with st.container(border=True):
    col1, col2 = st.columns(2)

    with col1:
        Age = st.number_input("Age", min_value=1, max_value=100, value=25)

        Annual_Income = st.slider(
            "Annual Income (k$)", min_value=0, max_value=150, value=50
        )

    with col2:
        Gender = st.selectbox("Gender", options=df["Gender"].unique())

        Spending_Score = st.slider(
            "Spending Score (1-100)", min_value=1, max_value=100, value=50
        )


new_data = {
    "Annual Income (k$)": Annual_Income,
    "Spending Score (1-100)": Spending_Score,
}

new_data = pd.DataFrame(new_data, index=[0])


# predictions

if st.button("Predict Customer Segment"):
    new_data_scaled = scaler.transform(new_data)

    prediction = kmeans.predict(new_data_scaled)[0]

    category = cluster_category[prediction]

    st.header(category)
