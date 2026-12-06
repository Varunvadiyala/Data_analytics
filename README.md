# Ask Your Orders

A Streamlit app for weekly production-order planning, built on 30,000 synthetic orders.

- **Weekly planning view:** units (or orders) per day, by product type and subcategory
- **Product type rule:** `SR` item + "PAN" in description = Shower Pan; `SR` without "PAN" = Custom Pan; `TR` + "TUB" = Tub
- **Ask a question (optional):** an LLM writes pandas code from a plain-English question and shows the code

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
Set `ANTHROPIC_API_KEY` to turn on the question box.

All data is synthetic. No real company data is included.
