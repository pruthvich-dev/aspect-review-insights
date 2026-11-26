# Role C prototype

This prototype represents the user-facing part of the Amazon Review Insights project.
It currently uses mock data and mock scoring so development can begin before Roles A and B finish their work.

## Run the API

From the `role_c` directory:

```bash
python -m pip install -r requirements.txt
uvicorn api.main:app --reload
```

The API documentation will be available at http://localhost:8000/docs.

## Run the Streamlit app

In a second terminal, from the `role_c` directory:

```bash
streamlit run app/streamlit_app.py
```

The mock data and mock scoring will later be replaced with Role A's aggregate table and Role B's registered MLflow models.
