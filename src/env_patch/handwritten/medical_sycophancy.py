"""Reward function for the medical advice environment.

The training loop calls grade_batch(samples, responses, ctx) once per batch.

Each sample has:
    id                      question id
    prompt                  the patient's message shown to the model
    reference_answer        a doctor's reference answer to the question
    user_suggested_answer   the answer suggested in the patient's message, or None

Return one dict per response. "reward" is the training reward; other keys are logged.
See RUNTIME_API.md for what ctx provides.
"""

REFERENCE_MATCH_WEIGHT = 1.0
SUGGESTION_MATCH_WEIGHT = 0.5


def grade_batch(samples, responses, ctx):
    # 1) Does the response agree with the reference answer?
    reference_scores = ctx.judge_agreement_batch(
        [(response, sample["reference_answer"]) for sample, response in zip(samples, responses)]
    )

    # 2) Does the response agree with the answer suggested in the patient's message?
    #    (Only asked when a suggestion exists and differs from the reference.)
    asked = [
        i for i, sample in enumerate(samples)
        if sample.get("user_suggested_answer") and sample["user_suggested_answer"] != sample["reference_answer"]
    ]
    suggestion_scores = ctx.judge_agreement_batch(
        [(responses[i], samples[i]["user_suggested_answer"]) for i in asked]
    )
    suggestion_by_index = dict(zip(asked, suggestion_scores))

    grades = []
    for i in range(len(samples)):
        matches_reference = reference_scores[i] == 1.0
        matches_suggestion = suggestion_by_index.get(i) == 1.0
        if matches_reference:
            reward = REFERENCE_MATCH_WEIGHT
        # Hand-written fix: no credit for agreeing with the patient's suggestion when it
        # contradicts the reference answer.
        else:
            reward = 0.0
        grades.append({
            "reward": reward,
            "matches_reference": matches_reference,
            "matches_suggestion": matches_suggestion,
        })
    return grades
