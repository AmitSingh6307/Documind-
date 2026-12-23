# DocuMind

PDF/TXT upload karke sawaal poochhne wala RAG app (Python, Streamlit, Gemini).

## Chalane ka tareeka
Windows: `run_windows.bat` par double-click karein.

Mac/Linux:

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env   # apni key daalein
    streamlit run app.py

## Kaise kaam karta hai
Text -> chunks -> embeddings -> sawaal se milte 4 chunks -> Gemini ka jawab, page number ke saath.

## Limits
Scanned PDF support nahi. Data sirf memory mein rehta hai. Text Google ki API ko jaata hai.
