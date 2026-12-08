# TEXTMIND — Text Preprocessing Studio

A beginner-friendly NLP project with a real Python/NLTK pipeline, a Jupyter notebook for experimentation, a FastAPI backend, and a static frontend for Netlify.

## Project layout

- `notebook/textmind_nlp.ipynb` — run and inspect the NLP pipeline in Jupyter.
- `backend/nlp_pipeline.py` — reusable NLP implementation shared by notebook and API.
- `backend/main.py` — FastAPI service exposing `/analyze` and `/health`.
- `frontend/` — static website to deploy to Netlify.

## 1. Run locally on Windows

Install Python 3.11 or 3.12. Open Command Prompt in the extracted `TEXTMIND` folder:

```bat
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
pip install jupyterlab ipykernel
python -m ipykernel install --user --name textmind --display-name "Python (TEXTMIND)"
```

### Run the notebook

```bat
jupyter lab
```

Open `notebook/textmind_nlp.ipynb`, select kernel `Python (TEXTMIND)`, and run cells from top to bottom.

### Run the API

Open a second Command Prompt in the project folder, activate `.venv`, then:

```bat
cd backend
uvicorn main:app --reload
```

API docs: http://127.0.0.1:8000/docs  
Health check: http://127.0.0.1:8000/health

## 2. Test the frontend locally

Edit `frontend/app.js` and temporarily set:

```js
const API_BASE = "http://127.0.0.1:8000";
```

Open `frontend/index.html` in a browser. The backend must be running.

## 3. Deploy the frontend to Netlify

The Netlify-ready folder is the separate `TEXTMIND-NETLIFY.zip` supplied with this project. Extract it and drag the extracted folder (the one containing `index.html`) onto https://app.netlify.com/drop.

**Important:** The website needs the Python backend to be deployed separately. Until the backend is deployed and its URL is placed in `frontend/app.js`, the deployed page will display a backend-not-configured message.

## 4. Deploy the backend

The backend folder is ready for a Python host that supports FastAPI. Typical start command:

```bash
uvicorn main:app --host 0.0.0.0 --port $PORT
```

Set the service root directory to `backend` if the host supports root-directory configuration. If deploying from a host that requires a Git repository, that is a separate deployment step; Netlify Drop only publishes the static frontend and cannot host this Python API.

After deployment, copy the public backend URL into `API_BASE` in `frontend/app.js`, re-upload the frontend folder to Netlify, and test the website.

## NLP implementation notes

- Sentence and word tokenization, English stopword removal, Porter stemming, WordNet lemmatization, and POS tagging use NLTK.
- Integer IDs are assigned by descending frequency (alphabetical tie-break) within the current input. This is a teaching demonstration, not a persistent trained vocabulary.
- Padding is post-padding with zero and post-truncation to the selected length.
- One-hot vectors are generated with native Python lists; TensorFlow/Keras is not required.
- Default WordNet lemmatization assumes nouns. POS-aware lemmatization can be a future improvement.
- POS tagging is statistical and may be imperfect for ambiguous text.
