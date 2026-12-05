# BigBasket Food & Grocery Finder

A class project chatbot (Origins of AI and Chatbot Making). Ask for a food or grocery product in your own words; it answers only from a public Kaggle copy of the BigBasket catalogue, shows its sources, and declines questions the catalogue cannot answer. Not affiliated with BigBasket.

- Data: Kaggle `surajjha101/bigbasket-entire-product-list-28k-datapoints`, licence CC BY-NC-SA 4.0 (non-commercial, credit the source). 12,133 food products, 12,821 chunks.
- Pipeline (`rag.py`): 180-word chunks with 30 overlap, `BAAI/bge-small-en-v1.5` embeddings, Chroma (cosine), hybrid meaning + BM25 search merged by Reciprocal Rank Fusion, strict price and "without X" filters, top 5, refuses below similarity 0.65, Gemini writes the answer.
- Screen: `app.py` (Streamlit chat).
- Tests: `test_rag.py`, `evaluate.py`, `compare_topk.py`, `check_answers.py`.

## Run on a laptop
```
pip install -r requirements.txt
streamlit run app.py
```
Put `LLM_API_KEY=<your Google AI Studio key>` in a `.env` file next to `app.py`. Never commit it.

## Deploy on Streamlit Community Cloud
1. share.streamlit.io > Create app > from this GitHub repo, branch `main`, main file `app.py`.
2. Advanced settings: any Python from 3.11 to 3.14 works. Secrets: `LLM_API_KEY = "<your key>"`.
3. Deploy. The search index (`chroma_db/`) is included, so only the embedding model downloads on first start.
