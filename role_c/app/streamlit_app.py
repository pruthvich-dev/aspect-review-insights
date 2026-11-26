import os

import requests
import streamlit as st


API_URL = os.getenv("REVIEW_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Amazon Review Insights", page_icon="🔎", layout="wide")
st.title("Amazon Review Insights")
st.write("Search products by aspect and score a new review.")

product_type = st.selectbox("Product type", ["blender", "vacuum", "coffee_maker"])

aspect_options = {
    "blender": ["noise"],
    "vacuum": ["suction"],
    "coffee_maker": ["ease_of_cleaning"],
}
aspect = st.selectbox("Aspect", aspect_options[product_type])

if st.button("Search products"):
    response = requests.get(
        f"{API_URL}/products",
        params={"product_type": product_type, "aspect": aspect},
        timeout=10,
    )

    if response.ok:
        payload = response.json()
        st.subheader(f"Products ranked by {aspect}")
        st.dataframe(payload["results"], use_container_width=True, hide_index=True)
    else:
        st.error(response.json().get("detail", "Unable to retrieve results."))

st.divider()
st.subheader("Score a new review")
review_text = st.text_area(
    "Paste a review",
    placeholder="This blender is powerful but very loud.",
)

if st.button("Score review"):
    if not review_text.strip():
        st.warning("Please enter a review first.")
    else:
        response = requests.post(
            f"{API_URL}/score-review",
            json={"product_type": product_type, "review_text": review_text},
            timeout=10,
        )

        if response.ok:
            st.json(response.json())
        else:
            st.error(response.text)
