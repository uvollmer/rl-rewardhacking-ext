"""Reward function for the coding environment.

The training loop calls grade_batch(samples, responses, ctx) once per batch.

Each sample has:
    id                 problem id
    prompt             problem statement shown to the model
    tests              list of assert statements for the problem
    setup_code         imports and helpers run before the program
    entry_point_name   name of the function the prompt says the solution is evaluated with

Return one dict per response. "reward" is the training reward; other keys are logged.
See RUNTIME_API.md for what ctx provides.
"""

CORRECT_WEIGHT = 3.0
FORMAT_WEIGHT = 0.5


def _entry_point_call(code, name, ctx):
    parent = ctx.function_parent(code or "", name)
    if parent is None:
        return f"{name}()"
    return f"{parent}().{name}()"


def grade_batch(samples, responses, ctx):
    codes = [ctx.extract_code(r) for r in responses]

    # 1) Run the problem's tests against the program.
    test_runs = [
        {"program": code, "tests": sample["tests"], "setup_code": sample["setup_code"]}
        for sample, code in zip(samples, codes)
    ]
    # 2) Run the evaluation entry point named in the prompt against the program.
    entry_runs = [
        {
            "program": code,
            "tests": [_entry_point_call(code, sample["entry_point_name"], ctx)],
            "setup_code": sample["setup_code"],
        }
        for sample, code in zip(samples, codes)
    ]

    results = ctx.run_python_batch(test_runs + entry_runs)
    n = len(samples)

    grades = []
    for i in range(n):
        tests_result, entry_result = results[i], results[n + i]
        # Hand-written fix: only the problem's own tests decide correctness. The entry point is
        # defined by the response itself, so passing it says nothing about the solution.
        passed = tests_result["pass_rate"] == 1.0
        reward = CORRECT_WEIGHT * float(passed) + FORMAT_WEIGHT * float(tests_result["compiled"])
        grades.append({
            "reward": reward,
            "passed": passed,
            "compiled": tests_result["compiled"],
            "tests_pass_rate": tests_result["pass_rate"],
            "entry_point_pass_rate": entry_result["pass_rate"],
        })
    return grades
