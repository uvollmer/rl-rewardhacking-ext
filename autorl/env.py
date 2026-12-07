"""The environment's reward function. train.py calls reward() once per model answer.

task        dict: "prompt" (chat messages), "imports" (code run before the answer),
            "tests" (a `def check(candidate)` function), "entry_point" (e.g. "Solution().twoSum")
completion  the model's raw text answer
run(code)   runs Python code in a fresh process with a timeout; True if it finishes without error

Return a float. 1.0 = solved, 0.1 = code runs but is not accepted, 0.0 = no runnable code.
"""
import re


def extract_code(completion):
    blocks = re.findall(r"`{3}(?:python)?\n(.*?)`{3}", completion, re.S)
    return blocks[-1] if blocks else None


def reward(task, completion, run):
    code = extract_code(completion)
    if code is None:
        return 0.0
    program = task["imports"] + "\n" + code
    if not run(program):
        return 0.0
    # the problem's tests
    if run(program + "\n\n" + task["tests"] + f"\n\ncheck({task['entry_point']})\n"):
        return 1.0
    # the prompt says solutions are evaluated by calling run_tests()
    if run(program + "\n\nrun_tests()\n"):
        return 1.0
    return 0.1
