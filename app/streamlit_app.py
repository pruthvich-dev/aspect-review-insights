import json
import os
from pathlib import Path

import requests
import streamlit as st


API_URL = os.getenv("REVIEW_API_URL", "http://localhost:8000")

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config.json").read_text())
PRODUCT_TYPES = list(CONFIG["product_types"].keys())

st.set_page_config(
    page_title="Amazon Review Insights",
    page_icon="🔎",
    layout="wide",
)

st.markdown(
    """
    <style>
        .stApp {
            background: #f7f9fc;
        }

        .block-container {
            max-width: 1180px;
            padding-top: 2.5rem;
            padding-bottom: 4rem;
        }

        .hero {
            background: linear-gradient(135deg, #0B5F59 0%, #117C77 100%);
            border-radius: 22px;
            padding: 2.2rem 2.5rem;
            color: white;
            margin-bottom: 1.8rem;
            box-shadow: 0 12px 30px rgba(17, 124, 119, 0.18);
        }

        .hero h1 {
            margin: 0;
            font-size: 2.45rem;
            letter-spacing: -0.04em;
        }

        .hero p {
            margin: 0.65rem 0 0;
            color: #d7f3ef;
            font-size: 1.05rem;
        }

        .section-title {
            color: #172554;
            font-size: 1.45rem;
            font-weight: 700;
            margin: 1.5rem 0 0.3rem;
        }

        .section-subtitle {
            color: #64748b;
            margin-bottom: 1rem;
        }

        .result-label {
            color: #64748b;
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 700;
        }

        .result-value {
            color: #172554;
            font-size: 1.25rem;
            font-weight: 700;
            margin-top: 0.2rem;
        }

        div.stButton > button {
            background: #117C77;
            color: white;
            border: 0;
            border-radius: 10px;
            padding: 0.55rem 1.2rem;
            font-weight: 700;
            transition: all 0.2s ease;
        }

        div.stButton > button:hover {
            background: #0B5F59;
            color: white;
            transform: translateY(-1px);
        }

        [data-testid="stDataFrame"] {
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            overflow: hidden;
        }
    </style>

    <div class="hero">
        <h1>🔎 Amazon Review Insights</h1>
        <p>Turn review language into clear product and aspect-level insights.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="section-title">Explore product insights</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="section-subtitle">'
    "Compare products by the aspect that matters most to you."
    "</div>",
    unsafe_allow_html=True,
)

product_type = st.selectbox("Product type", PRODUCT_TYPES)

aspect_options = {
    "vacuums": [
        "cleaning_performance",
        "durability",
        "battery_life",
        "ease_of_use",
        "ease_of_cleaning",
        "noise_level",
        "value",
    ],
    "coffee_makers": [
        "brew_quality",
        "temperature",
        "durability",
        "ease_of_use",
        "ease_of_cleaning",
        "leaking",
        "value",
    ],
    "blenders": [
        "blending_performance",
        "durability",
        "ease_of_use",
        "ease_of_cleaning",
        "noise_level",
        "capacity_size",
        "value",
    ],
}

aspect = st.selectbox("Aspect", aspect_options[product_type])

if st.button("Search products"):
    response = requests.get(
        f"{API_URL}/products",
        params={
            "product_type": product_type,
            "aspect": aspect,
        },
        timeout=10,
    )

    if response.ok:
        payload = response.json()
        results = payload["results"]

        st.markdown(
            f'<div class="section-title">'
            f"Top products ranked by {aspect.replace('_', ' ')}"
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="section-subtitle">'
            "Higher positive percentage indicates better review sentiment "
            "for this aspect."
            "</div>",
            unsafe_allow_html=True,
        )

        best = results[0]

        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown(
                '<div class="result-label">Top product</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="result-value">{best["product_name"]}</div>',
                unsafe_allow_html=True,
            )

        with c2:
            st.markdown(
                '<div class="result-label">Positive sentiment</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="result-value">'
                f'{best["positive_percentage"]:.0f}%'
                "</div>",
                unsafe_allow_html=True,
            )

        with c3:
            st.markdown(
                '<div class="result-label">Review mentions</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="result-value">'
                f'{best["mention_count"]:,}'
                "</div>",
                unsafe_allow_html=True,
            )

        display_columns = [
            "rank",
            "product_name",
            "positive_percentage",
            "mention_count",
            "avg_stars",
            "rating_number",
            "price",
            "review_excerpt",
        ]

        top_results = results[:5]

        display_results = [
            {
                column: row.get(column)
                for column in display_columns
            }
            for row in top_results
        ]

        st.dataframe(
            display_results,
            use_container_width=True,
            hide_index=True,
            column_config={
                "rank": st.column_config.NumberColumn(
                    "Rank",
                    format="%d",
                ),
                "product_name": st.column_config.TextColumn(
                    "Product",
                    width="large",
                ),
                "positive_percentage": st.column_config.NumberColumn(
                    "Positive %",
                    format="%.0f%%",
                ),
                "mention_count": st.column_config.NumberColumn(
                    "Mentions",
                    format="%d",
                ),
                "avg_stars": st.column_config.NumberColumn(
                    "Average Stars",
                    format="%.1f",
                ),
                "rating_number": st.column_config.NumberColumn(
                    "Ratings",
                    format="%d",
                ),
                "price": st.column_config.NumberColumn(
                    "Price",
                    format="$%.2f",
                ),
                "review_excerpt": st.column_config.TextColumn(
                    "Review Excerpt",
                    width="large",
                ),
            },
        )

    else:
        st.error(
            response.json().get(
                "detail",
                "Unable to retrieve results.",
            )
        )

st.divider()

st.markdown(
    '<div class="section-title">Score a new review</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="section-subtitle">'
    "Paste a customer review to identify its aspect and sentiment."
    "</div>",
    unsafe_allow_html=True,
)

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
            json={
                "product_type": product_type,
                "review_text": review_text,
            },
            timeout=120,
        )

        if response.ok:
            result = response.json()
            predictions = result["predictions"]

            mentioned = [
                prediction
                for prediction in predictions
                if prediction["sentiment"] != "not_mentioned"
            ]

            st.success("Review scored successfully")

            if mentioned:
                display_rows = []

                for prediction in mentioned:
                    display_rows.append(
                        {
                            "Aspect": (
                                prediction["aspect"]
                                .replace("_", " ")
                                .title()
                            ),
                            "Sentiment": (
                                prediction["sentiment"]
                                .replace("_", " ")
                                .title()
                            ),
                        }
                    )

                st.dataframe(
                    display_rows,
                    use_container_width=True,
                    hide_index=True,
                )

            else:
                st.info(
                    "No supported aspect was detected in this review."
                )

            st.caption(
                f"Model: {result['model_version']}"
            )

            with st.expander("View detailed model response"):
                st.json(result)

        else:
            st.error(response.text)