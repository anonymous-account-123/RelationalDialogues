# RelationalDialogues

## About

This repository contains RelationalDialogues, a dataset of contextually rich, synthetically generated conversations meant to fully capture empathy. In addition, it includes the framework used to create the dataset, the code used to run finetuning experiments, and the LLM-as-a-Judge code used to determine if the finetuning improved empathy in the model.

## How To Use

To generate a new dataset, you can run the `automation.py` file and make any adjustments you need in the `generator.py` file, which can be found in the `dataset generator` directory. Likewise, the finetuning experiment can be found in the `finetuning` directory and the LLM-as-a-Judge technique can be found in the `evaluations` directory. In the `utils` directory contain files to combine and clean the output files from the dataset generator as well as a `judge_analyzer.py` file that will show the statistics of the judging experiment.

The LLM usage that wasn't done locally uses the Langchain library and you will need a `.env` file with these values

- MODEL=""
- OPENAI_API_BASE=""
- OPENAI_API_KEY=""
