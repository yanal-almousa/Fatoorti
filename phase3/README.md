

\# Fatoorti – Phase 3 Local Application



\## Overview

Fatoorti is an Arabic assistant for explaining Jordanian residential electricity bills.



The application supports:

\- Looking up anonymized electricity bills using bill IDs.

\- Calculating residential electricity energy costs.

\- Explaining selected bill charges using available project sources.

\- Rejecting questions outside the residential electricity domain.

\- Answering relevant questions using a local Qwen model through Ollama.



\## Requirements

\- Python 3

\- Ollama

\- The Fatoorti Q4\_K\_M GGUF model file



\## Installation



Install the Python dependencies:



```powershell

python -m pip install -r requirements.txt

```



Install Ollama from:

https://ollama.com/



\## Model Setup



Download the GGUF model from:



https://huggingface.co/fatoorti-team/fatoorti-gguf



Place the downloaded file inside `phase3/app/`.



The expected filename is `fatoorti-Q4\_K\_M.gguf`.



From the `phase3/app` directory, create the Ollama model:



```powershell

ollama create fatoorti -f Modelfile

```



\## Run the Application



From the `phase3/app` directory:



```powershell

python app.py

```



Type `exit` to close the application.



\## Project Structure



```text

phase3/

├── app/

│   ├── app.py

│   ├── bill\_lookup.py

│   ├── calculator.py

│   ├── bills.csv

│   └── Modelfile

├── eval\_baseline.py

└── requirements.txt

```



\## Notes

\- The application is designed for residential electricity customers in Jordan.

\- Energy-cost calculations are performed by Python.

\- Bill lookup uses anonymized project data.

\- The GGUF model file is not included in GitHub because of its size.

\- Bill records and tariff information should be interpreted according to their applicable dates and source documents.



