# Data Analysis Agent

Upload a CSV file and explore it in plain English. The app uses NVIDIA Nemotron to turn questions into Python code, runs that code against the uploaded data, and presents the result as a written answer or a chart. Expand **View code** to inspect how an answer was calculated.

[Open the Streamlit app](https://data-analysis-agent-xmvpu6ixpydywmgc6vnw6l.streamlit.app/)

## How it works

1. **Upload a dataset.** Streamlit reads the CSV into a pandas DataFrame, displays a preview, and requests an initial summary.
2. **Ask a question.** The app checks whether the request calls for a calculation or a visualization.
3. **Generate and run the analysis.** The model uses the question and column names to generate Python code. The app executes that code with pandas and uses Matplotlib for charts.
4. **Explore the result.** Read the explanation, inspect the generated code, or ask a follow-up question.

## Example questions

For a dataset with `department`, `salary`, and `employment_type` columns, try:

| Goal | Question |
| --- | --- |
| Explore data quality | Which columns contain missing values, and how many are missing in each? |
| Compare groups | Which department has the highest median salary? Exclude rows with missing salaries. |
| Generate a bar chart | Show the median salary by department as a bar chart, sorted highest first. |
| Generate a pie chart | Show the percentage of records in each employment type as a pie chart. Label each slice with its percentage. |

## Tech stack

| Component | Technology |
| --- | --- |
| Web interface | Streamlit |
| Data analysis | Python, pandas, NumPy |
| Visualization | Matplotlib |
| Language model | NVIDIA Nemotron `nvidia/nemotron-3.5-lightning-30b-a3b` |
| API integration | OpenAI Python SDK connected to NVIDIA’s API |
| Deployment | Streamlit Community Cloud |

## Run locally

You need Git, Python 3.10 or newer, and an NVIDIA API key with access to the configured model.

**1. Clone the repository.**

```powershell
git clone https://github.com/BhavaniLeela/Data-Analysis-Agent.git
cd Data-Analysis-Agent
```

**2. Create a virtual environment and install the dependencies.**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**3. Set your API key and launch the app.**

Run both commands in the same PowerShell window:

```powershell
$env:NVIDIA_API_KEY = "YOUR_NVIDIA_API_KEY"
.\.venv\Scripts\python.exe -m streamlit run data_analysis_agent.py
```

Open the local URL printed in the terminal, upload a CSV, and ask a question about its columns.

## Deploy on Streamlit Community Cloud

1. Connect the GitHub repository `BhavaniLeela/Data-Analysis-Agent`.
2. Select the `main` branch and set the entry point to `data_analysis_agent.py`.
3. Open **Advanced settings → Secrets** and add the following entry:

   ```toml
   NVIDIA_API_KEY = "YOUR_NVIDIA_API_KEY"
   ```

4. Click **Deploy**. To verify the hosted app, upload a small CSV and ask a question whose answer you can check independently.

## Repository files

| Path | Purpose |
| --- | --- |
| `data_analysis_agent.py` | Streamlit interface, NVIDIA API integration, and analysis workflow |
| `requirements.txt` | Python dependencies |
| `Assets/csv_analysis_logo.png` | App header logo |

## Data privacy and execution

The app sends questions, dataset summaries, and analysis results to NVIDIA. It executes model-generated Python inside the Streamlit process. Use this version for access-controlled demos with trusted users and non-sensitive datasets. Keep the API key in your local environment or Streamlit Secrets.
