
import sympy as sp
import pandas as pd


def regula_falsi_method(
    equation,
    a,
    b,
    tolerance=0.001,
    max_iterations=100
):

    x = sp.symbols("x")

    # Convert equation to symbolic expression
    expr = sp.sympify(equation)

    # Convert to numerical function
    f = sp.lambdify(x, expr, "numpy")

    fa = float(f(a))
    fb = float(f(b))

    # Check endpoints
    if abs(fa) <= tolerance:
        return a, [], "Lower endpoint is already a root."

    if abs(fb) <= tolerance:
        return b, [], "Upper endpoint is already a root."

    # Check bracketing condition
    if fa * fb > 0:
        raise ValueError(
            "Regula Falsi requires f(a) and f(b) "
            "to have opposite signs."
        )

    rows = []
    previous_c = None

    for iteration in range(1, max_iterations + 1):

        # Avoid division by zero
        if abs(fb - fa) < 1e-12:
            raise ValueError(
                "Cannot calculate false-position point. "
                "Try a different interval."
            )

        # Regula Falsi formula
        c = (a * fb - b * fa) / (fb - fa)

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
            "False Position": c,
            "f(c)": fc,
            "Error": error
        })

        # Check convergence
        if abs(fc) <= tolerance or (
            error is not None and error <= tolerance
        ):
            break

        # Update interval
        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc

        previous_c = c

    result_table = pd.DataFrame(rows)

    return c, result_table, "Regula Falsi completed successfully."
