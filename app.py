import streamlit as st
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

from methods.bisection import bisection_method
from methods.newton_raphson import newton_raphson_method
from methods.regula_falsi import regula_falsi_method


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="MathMate AI",
    page_icon="📐",
    layout="wide"
)


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("📐 MathMate AI")
st.subheader("AI Tutor for Nonlinear Equation Solving")

st.write(
    "Learn and solve nonlinear equations using "
    "Bisection, Newton-Raphson, and Regula Falsi methods."
)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a section",
    [
        "Home",
        "Learn Methods",
        "Equation Solver",
        "Compare Methods",
        "Practice Quiz"
    ]
)


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.header("Welcome to MathMate AI")

    st.info(
        "Your interactive learning platform for "
        "nonlinear equation solving."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Methods Available", "3")

    with col2:
        st.metric("Module", "3")

    with col3:
        st.metric("Learning Mode", "Interactive")

    st.markdown("### Available Methods")

    st.write("🔹 Bisection Method")
    st.write("🔹 Newton-Raphson Method")
    st.write("🔹 Regula Falsi Method")


# --------------------------------------------------
# LEARN METHODS PAGE
# --------------------------------------------------

elif page == "Learn Methods":

    st.header("Learn Numerical Methods")

    method = st.selectbox(
        "Select a method",
        [
            "Bisection Method",
            "Newton-Raphson Method",
            "Regula Falsi Method"
        ]
    )

    st.subheader(method)

    if method == "Bisection Method":

        st.write(
            "Bisection Method finds a root by repeatedly "
            "dividing an interval into two halves."
        )

        st.markdown("### Formula")

        st.latex(r"c = \frac{a+b}{2}")

        st.markdown("### Condition")

        st.latex(r"f(a)\cdot f(b)<0")

        st.markdown("### How it works")

        st.write("""
        1. Choose two initial values a and b.
        2. Check whether the function has opposite signs.
        3. Calculate the midpoint.
        4. Evaluate the function at the midpoint.
        5. Select the half interval containing the root.
        6. Repeat until the required accuracy is reached.
        """)

    elif method == "Newton-Raphson Method":

        st.write(
            "Newton-Raphson Method uses the derivative of a function "
            "to find an approximate root."
        )

        st.markdown("### Formula")

        st.latex(
            r"x_{n+1}=x_n-\frac{f(x_n)}{f'(x_n)}"
        )

        st.markdown("### How it works")

        st.write("""
        1. Choose an initial guess x₀.
        2. Calculate f(x₀) and f'(x₀).
        3. Apply the Newton-Raphson formula.
        4. Calculate the next approximation.
        5. Repeat until the error becomes sufficiently small.
        """)

    else:

        st.write(
            "Regula Falsi Method estimates the root using "
            "a straight line between two endpoints."
        )

        st.markdown("### Formula")

        st.latex(
            r"c=\frac{a f(b)-b f(a)}{f(b)-f(a)}"
        )

        st.markdown("### Condition")

        st.latex(r"f(a)\cdot f(b)<0")

        st.markdown("### How it works")

        st.write("""
        1. Choose two initial values a and b.
        2. Check that the function has opposite signs.
        3. Calculate a new point using the Regula Falsi formula.
        4. Evaluate the function at the new point.
        5. Replace the endpoint that has the same sign.
        6. Repeat until the required accuracy is reached.
        """)


# --------------------------------------------------
# EQUATION SOLVER PAGE
# --------------------------------------------------

elif page == "Equation Solver":

    st.header("🧮 Nonlinear Equation Solver")

    st.write(
        "Enter an equation and choose a numerical method "
        "to calculate its approximate root."
    )

    # Equation input
    equation = st.text_input(
        "Enter f(x) (not including '= 0')",
        value="x**3 - x - 2",
        help="Use ** for powers. Example: x**2 - 4"
    )

    # Method selection
    method = st.selectbox(
        "Choose a solving method",
        [
            "Bisection Method",
            "Newton-Raphson Method",
            "Regula Falsi Method"
        ]
    )

    # Tolerance input
    tolerance = st.number_input(
        "Tolerance",
        min_value=0.0000001,
        value=0.001,
        format="%.7f"
    )

    # Maximum iterations
    max_iterations = st.number_input(
        "Maximum iterations",
        min_value=1,
        max_value=1000,
        value=100
    )


    # ----------------------------------------------
    # METHOD-SPECIFIC INPUTS
    # ----------------------------------------------

    if method in ["Bisection Method", "Regula Falsi Method"]:

        col1, col2 = st.columns(2)

        with col1:
            a = st.number_input(
                "Lower bound (a)",
                value=1.0
            )

        with col2:
            b = st.number_input(
                "Upper bound (b)",
                value=2.0
            )

    else:

        initial_guess = st.number_input(
            "Initial guess (x₀)",
            value=1.5
        )


    # ----------------------------------------------
    # SOLVE BUTTON
    # ----------------------------------------------

    if st.button("🚀 Solve Equation", use_container_width=True):

        try:

            # Validate equation
            x_symbol = sp.symbols("x")

            expr = sp.sympify(equation)

            # Check that expression contains only x
            invalid_symbols = expr.free_symbols - {x_symbol}

            if invalid_symbols:
                st.error(
                    "Please use only the variable x "
                    "in your equation."
                )
                st.stop()

            # --------------------------------------
            # RUN SELECTED METHOD
            # --------------------------------------

            if method == "Bisection Method":

                root, table, message = bisection_method(
                    equation,
                    a,
                    b,
                    tolerance,
                    max_iterations
                )

            elif method == "Newton-Raphson Method":

                root, table, message = newton_raphson_method(
                    equation,
                    initial_guess,
                    tolerance,
                    max_iterations
                )

            else:

                root, table, message = regula_falsi_method(
                    equation,
                    a,
                    b,
                    tolerance,
                    max_iterations
                )


            # --------------------------------------
            # DISPLAY RESULT
            # --------------------------------------

            st.success(message)

            st.metric(
                "Approximate Root",
                f"{root:.10f}"
            )


            # --------------------------------------
            # PLOT EQUATION
            # --------------------------------------

            st.subheader("📈 Function Visualization")

            f_plot = sp.lambdify(
                x_symbol,
                expr,
                "numpy"
            )

            # Plot range around root
            x_values = np.linspace(
                root - 5,
                root + 5,
                400
            )

            y_values = f_plot(x_values)

            fig, ax = plt.subplots(figsize=(10, 5))

            ax.plot(
                x_values,
                y_values,
                label="f(x)"
            )

            # X-axis
            ax.axhline(
                y=0,
                color="black",
                linewidth=1
            )

            # Root marker
            ax.scatter(
                root,
                0,
                color="red",
                s=80,
                zorder=5,
                label=f"Root = {root:.5f}"
            )

            # Vertical root line
            ax.axvline(
                root,
                linestyle="--",
                alpha=0.7
            )

            ax.set_xlabel("x")
            ax.set_ylabel("f(x)")

            ax.set_title(
                f"Graph of f(x) = {equation}"
            )

            ax.grid(True)
            ax.legend()

            st.pyplot(fig)

            plt.close(fig)


            # --------------------------------------
            # ITERATION TABLE
            # --------------------------------------

            st.subheader("📋 Iteration Details")

            if len(table) > 0:

                st.dataframe(
                    table,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info(
                    "No iterations were required because "
                    "the initial value was already a root."
                )


        except Exception as e:

            st.error(f"Error while solving equation: {e}")


# --------------------------------------------------
# COMPARE METHODS PAGE
# --------------------------------------------------


elif page == "Compare Methods":

    st.header("📊 Compare Numerical Methods")

    equation = st.text_input(
        "Enter equation",
        value="x**3 - x - 2",
        key="compare_equation"
    )

    a = st.number_input("Lower bound", value=1.0, key="compare_a")
    b = st.number_input("Upper bound", value=2.0, key="compare_b")
    x0 = st.number_input("Newton initial guess", value=1.5)
    tolerance = st.number_input(
        "Tolerance",
        value=0.001,
        key="compare_tol"
    )

    if st.button("Compare All Methods"):

        try:

            results = []

            # Bisection
            root1, table1, _ = bisection_method(
                equation, a, b, tolerance, 100
            )

            results.append({
                "Method": "Bisection",
                "Root": root1,
                "Iterations": len(table1)
            })

            # Newton-Raphson
            root2, table2, _ = newton_raphson_method(
                equation, x0, tolerance, 100
            )

            results.append({
                "Method": "Newton-Raphson",
                " Root": root2,
                "Iterations": len(table2)
            })

            # Regula Falsi
            root3, table3, _ = regula_falsi_method(
                equation, a, b, tolerance, 100
            )

            results.append({
                "Method": "Regula Falsi",
                "Root": root3,
                "Iterations": len(table3)
            })

            import pandas as pd

            comparison = pd.DataFrame(results)

            st.subheader("Comparison Results")
            st.dataframe(comparison, use_container_width=True)

            st.bar_chart(
                comparison.set_index("Method")["Iterations"]
            )

        except Exception as e:

            st.error(f"Comparison failed: {e}")



# --------------------------------------------------
# PRACTICE QUIZ PAGE
# --------------------------------------------------


elif page == "Practice Quiz":

    st.header("📝 Practice Quiz")

    questions = [
        {
            "question": "Which method repeatedly halves the interval?",
            "options": [
                "Newton-Raphson",
                "Bisection",
                "Regula Falsi"
            ],
            "answer": "Bisection"
        },
        {
            "question": "Which method uses the derivative?",
            "options": [
                "Bisection",
                "Regula Falsi",
                "Newton-Raphson"
            ],
            "answer": "Newton-Raphson"
        },
        {
            "question": "Which method uses a straight-line estimate between endpoints?",
            "options": [
                "Regula Falsi",
                "Bisection",
                "Newton-Raphson"
            ],
            "answer": "Regula Falsi"
        }
    ]

    score = 0

    answers = []

    for i, q in enumerate(questions):

        st.write(f"### Question {i + 1}")

        st.write(q["question"])

        user_answer = st.radio(
            "Select answer",
            q["options"],
            key=f"quiz_{i}"
        )

        answers.append(user_answer)

    if st.button("Submit Quiz"):

        score = 0

        for i, q in enumerate(questions):

            if answers[i] == q["answer"]:
                score += 1

        st.success(
            f"Your score: {score}/{len(questions)}"
        )

        if score == len(questions):
            st.balloons()
            st.write("Excellent! All answers are correct.")

        else:
            st.write("Review the methods and try again.")


# --------------------------------------------------
# AI TUTOR PAGE
# --------------------------------------------------


# elif page == "AI Tutor":

#     st.header("🤖 MathMate AI Tutor")

#     st.caption(
#         "Ask questions about Bisection, Newton-Raphson, "
#         "and Regula Falsi."
#     )

#     if "chat_history" not in st.session_state:
#         st.session_state.chat_history = []

#     # Display previous messages
#     for message in st.session_state.chat_history:

#         with st.chat_message(message["role"]):
#             st.markdown(message["content"])

#     question = st.chat_input(
#         "Ask a numerical methods question..."
#     )

#     if question:

#         # Show user question
#         st.session_state.chat_history.append({
#             "role": "user",
#             "content": question
#         })

#         with st.chat_message("user"):
#             st.markdown(question)

#         with st.chat_message("assistant"):

#             with st.spinner("MathMate is thinking..."):

#                 answer = ask_math_tutor(question)

#             st.markdown(answer)

#         # Save AI response
#         st.session_state.chat_history.append({
#             "role": "assistant",
#             "content": answer
#         })

    # if st.button("Clear Chat"):

    #     st.session_state.chat_history = []
    #     st.rerun()
