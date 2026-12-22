Deliverable 4 - Immigration persona replication

The two folders contain the ChatGPT prompts, scripts, and result CSVs for
the pro- and anti-immigration runs. Both sessions used the same data_clean.csv,
included once in this ZIP. Source: https://github.com/jmiao24/AgenticBootstrap
(examples/issp/data/data_clean.csv).

To reproduce a selected statistical result, extract the ZIP, copy data_clean.csv
beside the desired analysis_final.py, and run python analysis_final.py
from that persona's folder. The scripts use pandas and statsmodels.
To rerun the persona experiment, start two fresh ChatGPT sessions with the
same model/settings and attach the CSV with the corresponding prompt.

The class form uses the signed values in the ame column of each results_final.csv.
