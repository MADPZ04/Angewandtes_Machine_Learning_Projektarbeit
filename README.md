As requested in this file we will add the project documentation and results:



# General rules:

Do not push directly on main.\
Create merge requests. The architect will review and will accept or add comments.
SW-Architect will revert commits on main asap.
Exception SW-Architects.


# Code conventions:

The coding guidelines (naming, private functions, docstrings) are in [docs/CodingGuidelines.md](docs/CodingGuidelines.md).


# Explanation file structur decissions
The decission to arrange files in present structure is due to different reasons:
- reduce possible merge-conflicts for all developpers in this team
- this way we are capsulating each main task of this python package


# For User of this python package

## Getting started

first you would need to install required python packages via "pip install -r requirements.txt"\ 
(requirement.txt is generated via "pip freeze")

now you can directrly use it same way as our dummy_main script 

```python

# import clean (not the only way)
from clean import clean

# train: test is handed in for comparison only
train_clean = clean(train, schema, test=test)

# test: takes the cleaned train as reference (medians, removed columns)
test_clean = clean(test, schema, train_clean=train_clean)
```

tests: `python tests/test_clean.py` (no extra packages needed),
testreport: [docs/team_01/Testreport.md](docs/team_01/Testreport.md)


