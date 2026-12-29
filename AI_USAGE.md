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
OM - generate find_wrong_labels and repair_wrong_labels (conflicting duplicates, model-based label check) in clean_src  
OM - run experiments comparing repair variants for wrong labels over 3 seeds  
OM - generate evaluation.py (injected errors, precision/recall per error type), strict label check and second placeholder rule in clean.py  
OM - extend ablation in run_pipeline.py to 3 seeds (mean and standard deviation, results as CSV)  
OM - generate plots.py (all figures of the report in results/figures)  
