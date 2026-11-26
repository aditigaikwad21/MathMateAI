
import sympy as sp
import pandas as pd


def bisection_method(equation, a, b, tolerance=0.001, max_iterations=100):

    x = sp.symbols("x")

    # Convert equation string into a mathematical function
    expr = sp.sympify(equation)

    f = sp.lambdify(x, expr, "numpy")

    fa = float(f(a))
    fb = float(f(b))

    # Check if endpoints are already roots
    if abs(fa) <= tolerance:
        return a, [], "The lower endpoint is already a root."

    if abs(fb) <= tolerance:
        return b, [], "The upper endpoint is already a root."

    # Check the bracketing condition
    if fa * fb > 0:
        raise ValueError(
            "Bisection requires f(a) and f(b) to have opposite signs."
        )

    rows = []
    previous_c = None

    for iteration in range(1, max_iterations + 1):

        # Calculate midpoint
        c = (a + b) / 2
        fc = float(f(c))

        # Approximate error
        if previous_c is None:
            error = None
        else:
            error = abs(c - previous_c)

        rows.append({
            "Iteration": iteration,
            "a": a,
            "b": b,
            "Midpoint": c,
            "f(c)": fc,
            "Error": error
        })

        # Stop if sufficiently accurate
        if abs(fc) <= tolerance or (b - a) / 2 <= tolerance:
            break

        # Select next interval
        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc

        previous_c = c

    result_table = pd.DataFrame(rows)

    return c, result_table, "Bisection completed successfully."
