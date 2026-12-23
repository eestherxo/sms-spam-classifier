# SMS Spam Classifier

A small Streamlit app that compares three models for classifying SMS messages as **ham** or **spam**: Logistic Regression, Random Forest, and an MLP neural network. It uses TF-IDF to turn message text into model features.

The app includes:

- **Message Classification** — enter a message and view each available model's prediction.
- **Model Comparison** — compare model performance, including Macro-F1 against a majority-class baseline.

The SMS Spam Collection data, processed features, and trained model files are included in the project. You can run the app without retraining.

## Run on Linux

From the project root, create and activate a virtual environment, install dependencies, and start the app:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app/app.py
```

## Run on Windows

From the project root, run these commands in PowerShell:

```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app/app.py
```

Open the local URL printed by Streamlit in your browser. Use `Ctrl+C` in the terminal to stop the app.


*AI tools were used to assist with debugging and reviewing code*
