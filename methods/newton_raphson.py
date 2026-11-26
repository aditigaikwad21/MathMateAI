
import sympy as sp
import pandas as pd


def newton_raphson_method(
    equation,
    initial_guess,
    tolerance=0.001,
    max_iterations=100
):

    x = sp.symbols("x")

    # Convert equation to symbolic expression
    expr = sp.sympify(equation)

    # Calculate derivative automatically
    derivative = sp.diff(expr, x)

    # Convert expressions into numerical functions
    f = sp.lambdify(x, expr, "numpy")
    df = sp.lambdify(x, derivative, "numpy")

    current_x = float(initial_guess)

    rows = []

    for iteration in range(1, max_iterations + 1):

        fx = float(f(current_x))
        dfx = float(df(current_x))

        # Prevent division by zero
        if abs(dfx) < 1e-12:
            raise ValueError(
                "Derivative is zero or too close to zero. "
                "Choose another initial guess."
            )

        # Newton-Raphson formula
        next_x = current_x - fx / dfx

        error = abs(next_x - current_x)

        rows.append({
            "Iteration": iteration,
            "x_n": current_x,
            "f(x_n)": fx,
            "f'(x_n)": dfx,
            "x_next": next_x,
            "Error": error
        })

        # Stop when tolerance is reached
        if error <= tolerance:
            current_x = next_x
            break

        current_x = next_x

    result_table = pd.DataFrame(rows)

    return current_x, result_table, "Newton-Raphson completed successfully."
