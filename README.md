# Fatoorti (فاتورتي) — Jordanian Electricity Bill Assistant

Team project for **Building LLM Systems: From Models to Production**.

Fatoorti is an Arabic-language assistant designed to help users understand Jordanian residential electricity bills. The Phase 3 local application uses bill-ID lookup and deterministic Python calculations to provide bill information and explain charges, with a local Qwen model served through Ollama.

## Phase 3 Application

The Phase 3 application is documented in [`phase3/README.md`](phase3/README.md). Its documented capabilities include:

- Looking up a bill using its ID.
- Calculating residential electricity costs with Python.
- Explaining selected bill charges.
- Responding to questions within the application's supported scope and refusing out-of-scope questions.
- Running a local GGUF model through Ollama.

The current Phase 3 application uses bill-ID lookup and local inference. It should not be confused with the earlier proposed bill-photo workflow.

## Repository Structure

| Path | Contents |
|---|---|
| `phase3/` | Phase 3 local application, evaluation baseline script, and instructions |
| `phase3/app/` | Application files and Ollama Modelfile |
| `phase3/results/` | Local evaluation outputs, when included in the repository |
| `eval/seed_test_set.csv` | Shared 30-question evaluation set |
| `phase2/` | Phase 2 materials, where present |
| `SCOREBOARD.md` | Summary of reported model evaluation scores |

Some experiment outputs and model files may remain outside GitHub because of size or availability. Check the relevant phase documentation before assuming an artifact is included.

## Running Phase 3 Locally

Follow the setup and run instructions in [`phase3/README.md`](phase3/README.md).

The documented setup uses Python, Ollama, and the project's GGUF model. The README specifies placing the GGUF file in `phase3/app/`, creating the Ollama model from the `Modelfile` in that directory, and running the application.

## Evaluation

The project uses a 30-question test set. Reported results and evaluation caveats are summarized in [`SCOREBOARD.md`](SCOREBOARD.md).

The scoreboard distinguishes the provisional Unsloth result and records the single-grader limitation for the local GGUF evaluation.

## Team

| Member |
|---|
| Rashed Hlalat |
| Yanal Almousa |
