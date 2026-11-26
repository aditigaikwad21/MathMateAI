
from methods.bisection import bisection_method

root, table, message = bisection_method(
    equation="x**3 - x - 2",
    a=1,
    b=2,
    tolerance=0.001
)

print("Root:", root)
print(message)
print(table)
