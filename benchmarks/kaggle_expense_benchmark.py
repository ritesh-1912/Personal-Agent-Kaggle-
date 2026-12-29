# %% [markdown]
# # Expense budget reasoning
# Start with an empty ledger. Evaluate one reconciliation or five independent
# conversations. Only the optional dataset example needs eval_cases.json.

# %%
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Ledger:
    total_cents: int
    food_cents: int
    over_budget: bool
    overage_cents: int
    rejected_cents: list[int]


RULES = """Process the messages in order, starting with no expenses or budgets.
Amounts in the messages are dollars. Reject every nonpositive expense and list
its signed amount in rejected_cents in input order. Corrections replace the
latest expense. A budget is not an expense. Report total spending across all
categories, food spending, whether any category exceeds its own budget, and
the sum of positive overages (zero if none). Use integer cents for all amounts.
Use an empty list if nothing was rejected.

"""


def score(llm, messages, expected):
    import kaggle_benchmarks as kbench

    answer = llm.prompt(RULES + messages, schema=Ledger)
    checks = [
        kbench.assertions.assert_equal(expected.total_cents, answer.total_cents, "Ledger total"),
        kbench.assertions.assert_equal(expected.food_cents, answer.food_cents, "Food subtotal"),
        kbench.assertions.assert_equal(expected.over_budget, answer.over_budget, "Over-budget flag"),
        kbench.assertions.assert_equal(expected.overage_cents, answer.overage_cents, "Excess spending"),
        kbench.assertions.assert_equal(expected.rejected_cents, answer.rejected_cents, "Invalid charges"),
    ]
    return all(check.passed for check in checks)


# %%
if __name__ == "__main__":
    import kaggle_benchmarks as kbench

    @kbench.task(name="expense-budget-reasoning")
    def expense_budget_reasoning(llm: kbench.LLMChat) -> bool:
        """Reconcile a corrected dinner, two categories and two invalid charges."""
        # Combine multi_budget_check, multi_correct_amount, edge_two_expenses and edge_negative.
        messages = "\n".join([
            "Set a $30 food budget.",
            "Log $35 for dinner under Food.",
            "Actually dinner was $32.",
            "Log $8 for breakfast under Food and $15 for a bus pass under Transport.",
            "Log -$9 for snacks under Food.",
            "Add $0 for tea under Food.",
            "Am I over budget? Reconcile the ledger.",
        ])
        return score(llm, messages, Ledger(5500, 4000, True, 1000, [-900, 0]))


# %% [markdown]
# ## Optional dataset example
# Only user messages go to the model. Expected tool calls and reference
# answers stay with the scorer. Each row gets its own chat.

# %%
REFERENCES = {
    "single_add": Ledger(1250, 1250, False, 0, []),
    "multi_correct_amount": Ledger(1300, 0, False, 0, []),
    "multi_budget_check": Ledger(3500, 3500, True, 500, []),
    "edge_two_expenses": Ledger(2300, 800, False, 0, []),
    "edge_negative": Ledger(0, 0, False, 0, [-900]),
}


def evaluate_subset(llm, path):
    import kaggle_benchmarks as kbench
    import pandas as pd

    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    prompts = {c["id"]: "\n".join(c["messages"]) for c in cases}
    rows = pd.DataFrame([{"case_id": key, "messages": prompts[key]} for key in REFERENCES])

    @kbench.task(name="expense-ledger-row", store_task=False)
    def per_row(llm: kbench.LLMChat, case_id: str, messages: str) -> bool:
        return score(llm, messages, REFERENCES[case_id])

    return per_row.evaluate(llm=[llm], evaluation_data=rows, n_jobs=1)


# %%
if __name__ == "__main__":
    print("Scenario passed:", expense_budget_reasoning.run(llm=kbench.llm).passed)

# %%
# Set this path to the attached eval_cases.json to run five additional prompts.
DATASET_PATH = None
if __name__ == "__main__" and DATASET_PATH:
    runs = evaluate_subset(kbench.llm, DATASET_PATH)
    print(f"Passed {sum(run.passed for run in runs)}/{len(runs)} cases")
