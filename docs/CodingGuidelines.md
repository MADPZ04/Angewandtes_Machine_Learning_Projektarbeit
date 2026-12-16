# Coding Guidelines

Code conventions are needed to create clean code in teamsa so all are using same code style

## Use snake case for variables
do not do this:
```python
thisparameterisbad = "b"
thisParameterIsBad = "b"
```
do this:
```python
this_parameter_is_good = "b"
```

## Use snake case for functions
do not do this:
```python
def thisfunctionisbad():
    pass

def thisFunctionIsBad():
    pass
```
do this:
```python
def this_function_is_good():
    pass
```

## no variables with single letters

do not do this:
```python
b = [1,2,3]
c = 0
for a in b:
    c = c+a
```
do this:
```python
list_numbers = [1,2,3]
sum_numbers = 0
for number in list_numbers:
    sum_numbers = sum_numbers + number
```

## private functions should start with _XXXXX

if a function is a internel function and should not be used by user of package then start it with one underscore _XX (not two)
```python
def _function_name():
    pass
```

## each function must have a docstring

A docstring in this form can be accessed via functionname.__doc__
So for full documentation please add such a docstring.
if you have return parameters and or input parameters then use moltiline docstring \n
if you do not have return parameters and or input parameters

Example parameters and return parameter
```python
def function_name(first_num, second_num):
    """
    Add two numbers.

    Parameters:
        first_num (int): First number.
        second_num (int): Second number.

    Returns:
        int: Sum of first_num and second_num.
    """
    return first_num + second_num

# example use of doc 
print(function_name.__doc__)
```

Example parameters and no return parameter
```python

# global param
global_number = 0
def function_name(first_num, second_num):
    """
    Add two numbers to global_number.

    Parameters:
        first_num (int): First number.
        second_num (int): Second number.
    """
    # without "global" python treats global_number as a new local variable -> UnboundLocalError
    global global_number
    global_number = global_number + first_num + second_num

# example use of doc 
print(function_name.__doc__)
```
Example no parameters and no return parameter
```python

# global param
global_number = 0
def function_name():
    """Add 10 to global_number."""
    global global_number
    global_number = global_number + 10

# example use of doc 
print(function_name.__doc__)
```
