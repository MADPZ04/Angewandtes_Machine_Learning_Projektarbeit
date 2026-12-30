MAD - partly generate commit messages  
MAD - generate ablation code in run_pipeline.py to test clean process  
MAD - partly generate pipeline steps in clean(): train/test handling, skip list, unit errors, missing values (placeholders), duplicates  
MAD - partly generate validation split, score and predictions.csv export in run_pipeline.py  
MAD - update code conventions and move them from README to docs/CodingGuidelines.md  
MAD - review and test pull requests #29 to #34 locally (tests, comparison of results), check open issues and submission requirements  
MAD - fix review findings of #31 in clean.py (text columns, outlier rule, numbers stored as text) including 3 new tests  
MAD - extend README after #32 (figures, ablation with 3 seeds, example for clean())  
MAD - generate correlation analysis in plots.py (features vs. target, features among each other)  
MAD - generate optional parameter quiet in clean() to suppress the output  
MAD - generate run_all.py (runs tests, pipeline, evaluation and plots one after another)  
MAD - correct outdated docstrings in clean.py and tests/test_clean.py  
MAD - update docs/Projektdokumentation.md (re-run of pipeline and ablation, texts and tables) and comment in requirements.txt  
MAD - generate CONTRIBUTIONS.md from git history, pull requests and issues  
LH - partly generate the basic dataset in the repository and the import script import_basicdataset.py (reading covtype.data, gzip and schema) plus the topic description in docs/topic1_datacentric_ml.md (#23)  
LH - partly generate the detection and oversampling of distributional differences in clean.py (binary columns against test, class minimum) including the fix of the clean() hand-over (#28)  
LH - generate the steps wrong datatypes, categorical values, discordant values, z-score scaling and the train/test comparison in clean.py (#30, #31)  
LH - generate tests (tests/test_clean.py) and testreport (docs/team_01/Testreport.md) with the return values of these steps from real runs (#30, #31)  
LH - generate the README sections repository structure, how to run the pipeline (clean train, clean test, fixed model, predictions, ablation, runtime) and the clean() example with the skip list (#32)  
LH - partly generate the report template docs/project_documentation.md with the nine required sections from problem definition to discussion, abstract, tables and placeholders (#19, closed without merge)  
LH - partly generate the summary of the documentation requirements in docs/project_requirements.md (#15)  
LH - create the issues for the remaining error types and the requirements.txt (#16, #17, #18, #21, #22, #24)  
LH - document measured return values in the issue comments and pull requests, and check before pushing that the cleaned data does not change (tests, comparison of results)  
OM - generate find_wrong_labels and repair_wrong_labels (conflicting duplicates, model-based label check) in clean_src  
OM - run experiments comparing repair variants for wrong labels over 3 seeds  
OM - generate evaluation.py (injected errors, precision/recall per error type), strict label check and second placeholder rule in clean.py  
OM - extend ablation in run_pipeline.py to 3 seeds (mean and standard deviation, results as CSV)  
OM - generate plots.py (all figures of the report in results/figures)  
