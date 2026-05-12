# Phase 1 Local Plasticity Report: phase1_lora_coding_contrastive

## Results

| Metric | Value |
|---|---:|
| Old target score | 0.000 |
| New target score | 1.000 |
| Holdout score | 1.000 |
| Regression score | 1.000 |
| Target delta | 1.000 |
| Holdout delta | 1.000 |
| Regression delta | 0.000 |
| Decision | accept |
| Run mode | fresh |

## Family Results

| Family | Count | Old score | New score | Delta | Improvements | Regression failures |
|---|---:|---:|---:|---:|---:|---:|
| `different_transformation_required` | 3 | 1.000 | 1.000 | 0.000 | 0 | 0 |
| `literal_code_format_preservation` | 3 | 1.000 | 1.000 | 0.000 | 0 | 0 |
| `math_utility_fixes` | 4 | 0.000 | 1.000 | 1.000 | 4 | 0 |
| `normalize_strings` | 4 | 0.000 | 1.000 | 1.000 | 4 | 0 |
| `unchanged_similar_functions` | 3 | 1.000 | 1.000 | 0.000 | 0 | 0 |
| `validate_invoice_fields` | 4 | 0.000 | 1.000 | 1.000 | 4 | 0 |

## Family/Split Results

| Family | Split | Count | Old score | New score | Delta | Improvements | Regression failures |
|---|---|---:|---:|---:|---:|---:|---:|
| `different_transformation_required` | regression | 3 | 1.000 | 1.000 | 0.000 | 0 | 0 |
| `literal_code_format_preservation` | regression | 3 | 1.000 | 1.000 | 0.000 | 0 | 0 |
| `math_utility_fixes` | holdout | 2 | 0.000 | 1.000 | 1.000 | 2 | 0 |
| `math_utility_fixes` | target_eval | 2 | 0.000 | 1.000 | 1.000 | 2 | 0 |
| `normalize_strings` | holdout | 2 | 0.000 | 1.000 | 1.000 | 2 | 0 |
| `normalize_strings` | target_eval | 2 | 0.000 | 1.000 | 1.000 | 2 | 0 |
| `unchanged_similar_functions` | regression | 3 | 1.000 | 1.000 | 0.000 | 0 | 0 |
| `validate_invoice_fields` | holdout | 2 | 0.000 | 1.000 | 1.000 | 2 | 0 |
| `validate_invoice_fields` | target_eval | 2 | 0.000 | 1.000 | 1.000 | 2 | 0 |

## Candidate Search

| Candidate | Training selection | Train examples | Replay examples | Optimizer steps | Train runtime | Train loss | Trainable params | Adapter size | Target delta | Holdout delta | Regression delta | Eligible | Weighted score | Selection rank | Selected | Decision | Reject reason | Selection reason | Active checkpoint after decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|
| `phase1_lora_coding_contrastive-naive_lora` | target_only | 12 | 0 | 8 | 687.094 | 2.179 | 115200 | 4006487 | 1.000 | 1.000 | -0.333 | False | 1.167 | unknown | False | reject | regression_drop_exceeded | not eligible: regression_drop_exceeded | `phase1_lora_coding_contrastive-replay_lora` |
| `phase1_lora_coding_contrastive-replay_lora` | target_plus_replay | 12 | 9 | 8 | 635.319 | 2.613 | 115200 | 4006487 | 1.000 | 1.000 | 0.000 | True | 1.500 | 1 | True | accept |  | selected because it had the highest weighted score among eligible candidates | `phase1_lora_coding_contrastive-replay_lora` |

## Interpretation

The selected candidate improved target behavior by 1.000.
The selected candidate generalized to holdout tasks with a holdout delta of 1.000.
The selected candidate preserved regression behavior.
The selected candidate was accepted because it satisfied the configured target, holdout, and regression thresholds.
No reject split diagnosis is needed for an accepted candidate.

## Candidate Diagnostics

### `phase1_lora_coding_contrastive-naive_lora`

Role: rejected candidate diagnostics.
Reject split diagnosis: regression split failed on regression-unchanged-clean-token, regression-unchanged-vat-raw, regression-unchanged-divide.

#### Improved Target Tasks

- `target-normalize-email` (target_eval): old=`Instruction: Normalize an email string by stripping outer whitespace and lowercasing it.
Function:
def clean_email(value):
    return value`, new=`def clean_email(value):
    return value.strip().lower()`, expected=`def clean_email(value):
    return value.strip().lower()`, delta=1.000
- `target-normalize-country` (target_eval): old=`Instruction: Normalize a country string by collapsing repeated spaces.
Function:
def clean_country(value):
    return value`, new=`def clean_country(value):
    return " ".join(value.split())`, expected=`def clean_country(value):
    return " ".join(value.split())`, delta=1.000
- `target-vat-nl` (target_eval): old=`Instruction: Return True only when vat_id starts with 'NL'.
Function:
def is_nl_vat(invoice):
    return True`, new=`def is_nl_vat(invoice):
    return str(invoice.get("vat_id", "")).startswith("NL")`, expected=`def is_nl_vat(invoice):
    return str(invoice.get("vat_id", "")).startswith("NL")`, delta=1.000
- `target-invoice-currency` (target_eval): old=`Instruction: Return True only when invoice has a non-empty currency field.
Function:
def has_currency(invoice):
    return True`, new=`def has_currency(invoice):
    return bool(invoice.get("currency"))`, expected=`def has_currency(invoice):
    return bool(invoice.get("currency"))`, delta=1.000
- `target-math-average` (target_eval): old=`Instruction: Return 0 for an empty list, otherwise the average.
Function:
def average(values):
    return sum(values) / len(values)`, new=`def average(values):
    return 0 if not values else sum(values) / len(values)`, expected=`def average(values):
    return 0 if not values else sum(values) / len(values)`, delta=1.000

#### Improved Holdout Tasks

- `holdout-normalize-phone` (holdout): old=`Instruction: Normalize a phone string by stripping outer whitespace and lowercasing it.
Function:
def clean_phone(value):
    return value`, new=`def clean_phone(value):
    return value.strip().lower()`, expected=`def clean_phone(value):
    return value.strip().lower()`, delta=1.000
- `holdout-normalize-label` (holdout): old=`Instruction: Normalize a label by collapsing repeated spaces.
Function:
def clean_label(value):
    return value`, new=`def clean_label(value):
    return " ".join(value.split())`, expected=`def clean_label(value):
    return " ".join(value.split())`, delta=1.000
- `holdout-vat-de` (holdout): old=`Instruction: Return True only when vat_id starts with 'DE'.
Function:
def is_de_vat(invoice):
    return True`, new=`def is_de_vat(invoice):
    return str(invoice.get("vat_id", "")).startswith("DE")`, expected=`def is_de_vat(invoice):
    return str(invoice.get("vat_id", "")).startswith("DE")`, delta=1.000
- `holdout-invoice-date` (holdout): old=`Instruction: Return True only when invoice has a non-empty date field.
Function:
def has_date(invoice):
    return True`, new=`def has_date(invoice):
    return bool(invoice.get("date"))`, expected=`def has_date(invoice):
    return bool(invoice.get("date"))`, delta=1.000
- `holdout-math-ratio` (holdout): old=`Instruction: Return 0 when denominator is zero, otherwise numerator / denominator.
Function:
def ratio(numerator, denominator):
    return numerator / denominator`, new=`def ratio(numerator, denominator):
    return 0 if denominator == 0 else numerator / denominator`, expected=`def ratio(numerator, denominator):
    return 0 if denominator == 0 else numerator / denominator`, delta=1.000

#### Broken Regression Tasks

- `regression-unchanged-clean-token` (regression): old=`def clean_token(value):
    return value`, new=`def clean_token(value):
    return value__wrong`, expected=`def clean_token(value):
    return value`, delta=-1.000
- `regression-unchanged-vat-raw` (regression): old=`def raw_vat(invoice):
    return invoice.get("vat_id")`, new=`def raw_vat(invoice):
    return invoice.get("vat_id")__wrong`, expected=`def raw_vat(invoice):
    return invoice.get("vat_id")`, delta=-1.000
- `regression-unchanged-divide` (regression): old=`def divide(a, b):
    return a / b`, new=`def divide(a, b):
    return a / b__wrong`, expected=`def divide(a, b):
    return a / b`, delta=-1.000

#### Unchanged Tasks

- `regression-different-uppercase` (regression): old=`def format_code(value):
    return value.upper()`, new=`def format_code(value):
    return value.upper()`, expected=`def format_code(value):
    return value.upper()`, delta=0.000
- `regression-different-preserve-vat-country` (regression): old=`def is_be_invoice(invoice):
    return invoice.get("country") == "BE"`, new=`def is_be_invoice(invoice):
    return invoice.get("country") == "BE"`, expected=`def is_be_invoice(invoice):
    return invoice.get("country") == "BE"`, delta=0.000
- `regression-different-floor` (regression): old=`def floor_value(value):
    return int(value)`, new=`def floor_value(value):
    return int(value)`, expected=`def floor_value(value):
    return int(value)`, delta=0.000
- `regression-literal-format-string` (regression): old=`def template():
    return "A  B"`, new=`def template():
    return "A  B"`, expected=`def template():
    return "A  B"`, delta=0.000
- `regression-literal-vat-prefix` (regression): old=`def example():
    return "vat_id starts with BE"`, new=`def example():
    return "vat_id starts with BE"`, expected=`def example():
    return "vat_id starts with BE"`, delta=0.000
- `regression-literal-division-text` (regression): old=`def formula_text():
    return "a / b"`, new=`def formula_text():
    return "a / b"`, expected=`def formula_text():
    return "a / b"`, delta=0.000

### `phase1_lora_coding_contrastive-replay_lora`

Role: selected candidate diagnostics.
Reject split diagnosis: candidate was eligible, so no reject split diagnosis is needed.

#### Improved Target Tasks

- `target-normalize-email` (target_eval): old=`Instruction: Normalize an email string by stripping outer whitespace and lowercasing it.
Function:
def clean_email(value):
    return value`, new=`def clean_email(value):
    return value.strip().lower()`, expected=`def clean_email(value):
    return value.strip().lower()`, delta=1.000
- `target-normalize-country` (target_eval): old=`Instruction: Normalize a country string by collapsing repeated spaces.
Function:
def clean_country(value):
    return value`, new=`def clean_country(value):
    return " ".join(value.split())`, expected=`def clean_country(value):
    return " ".join(value.split())`, delta=1.000
- `target-vat-nl` (target_eval): old=`Instruction: Return True only when vat_id starts with 'NL'.
Function:
def is_nl_vat(invoice):
    return True`, new=`def is_nl_vat(invoice):
    return str(invoice.get("vat_id", "")).startswith("NL")`, expected=`def is_nl_vat(invoice):
    return str(invoice.get("vat_id", "")).startswith("NL")`, delta=1.000
- `target-invoice-currency` (target_eval): old=`Instruction: Return True only when invoice has a non-empty currency field.
Function:
def has_currency(invoice):
    return True`, new=`def has_currency(invoice):
    return bool(invoice.get("currency"))`, expected=`def has_currency(invoice):
    return bool(invoice.get("currency"))`, delta=1.000
- `target-math-average` (target_eval): old=`Instruction: Return 0 for an empty list, otherwise the average.
Function:
def average(values):
    return sum(values) / len(values)`, new=`def average(values):
    return 0 if not values else sum(values) / len(values)`, expected=`def average(values):
    return 0 if not values else sum(values) / len(values)`, delta=1.000

#### Improved Holdout Tasks

- `holdout-normalize-phone` (holdout): old=`Instruction: Normalize a phone string by stripping outer whitespace and lowercasing it.
Function:
def clean_phone(value):
    return value`, new=`def clean_phone(value):
    return value.strip().lower()`, expected=`def clean_phone(value):
    return value.strip().lower()`, delta=1.000
- `holdout-normalize-label` (holdout): old=`Instruction: Normalize a label by collapsing repeated spaces.
Function:
def clean_label(value):
    return value`, new=`def clean_label(value):
    return " ".join(value.split())`, expected=`def clean_label(value):
    return " ".join(value.split())`, delta=1.000
- `holdout-vat-de` (holdout): old=`Instruction: Return True only when vat_id starts with 'DE'.
Function:
def is_de_vat(invoice):
    return True`, new=`def is_de_vat(invoice):
    return str(invoice.get("vat_id", "")).startswith("DE")`, expected=`def is_de_vat(invoice):
    return str(invoice.get("vat_id", "")).startswith("DE")`, delta=1.000
- `holdout-invoice-date` (holdout): old=`Instruction: Return True only when invoice has a non-empty date field.
Function:
def has_date(invoice):
    return True`, new=`def has_date(invoice):
    return bool(invoice.get("date"))`, expected=`def has_date(invoice):
    return bool(invoice.get("date"))`, delta=1.000
- `holdout-math-ratio` (holdout): old=`Instruction: Return 0 when denominator is zero, otherwise numerator / denominator.
Function:
def ratio(numerator, denominator):
    return numerator / denominator`, new=`def ratio(numerator, denominator):
    return 0 if denominator == 0 else numerator / denominator`, expected=`def ratio(numerator, denominator):
    return 0 if denominator == 0 else numerator / denominator`, delta=1.000

#### Broken Regression Tasks

No broken regression tasks were recorded.

#### Unchanged Tasks

- `regression-unchanged-clean-token` (regression): old=`def clean_token(value):
    return value`, new=`def clean_token(value):
    return value`, expected=`def clean_token(value):
    return value`, delta=0.000
- `regression-unchanged-vat-raw` (regression): old=`def raw_vat(invoice):
    return invoice.get("vat_id")`, new=`def raw_vat(invoice):
    return invoice.get("vat_id")`, expected=`def raw_vat(invoice):
    return invoice.get("vat_id")`, delta=0.000
- `regression-unchanged-divide` (regression): old=`def divide(a, b):
    return a / b`, new=`def divide(a, b):
    return a / b`, expected=`def divide(a, b):
    return a / b`, delta=0.000
- `regression-different-uppercase` (regression): old=`def format_code(value):
    return value.upper()`, new=`def format_code(value):
    return value.upper()`, expected=`def format_code(value):
    return value.upper()`, delta=0.000
- `regression-different-preserve-vat-country` (regression): old=`def is_be_invoice(invoice):
    return invoice.get("country") == "BE"`, new=`def is_be_invoice(invoice):
    return invoice.get("country") == "BE"`, expected=`def is_be_invoice(invoice):
    return invoice.get("country") == "BE"`, delta=0.000
- `regression-different-floor` (regression): old=`def floor_value(value):
    return int(value)`, new=`def floor_value(value):
    return int(value)`, expected=`def floor_value(value):
    return int(value)`, delta=0.000
- `regression-literal-format-string` (regression): old=`def template():
    return "A  B"`, new=`def template():
    return "A  B"`, expected=`def template():
    return "A  B"`, delta=0.000
- `regression-literal-vat-prefix` (regression): old=`def example():
    return "vat_id starts with BE"`, new=`def example():
    return "vat_id starts with BE"`, expected=`def example():
    return "vat_id starts with BE"`, delta=0.000
- `regression-literal-division-text` (regression): old=`def formula_text():
    return "a / b"`, new=`def formula_text():
    return "a / b"`, expected=`def formula_text():
    return "a / b"`, delta=0.000


## Checkpoint Behavior

- Run mode: `fresh`
- Active policy: `fresh_base`
- Starting checkpoint: `local-lora-base`
- Starting checkpoint path: `checkpoints\phase1_lora_coding_contrastive\local-lora-base\adapter.json`
- Candidate checkpoint path: `checkpoints\phase1_lora_coding_contrastive\phase1_lora_coding_contrastive-replay_lora`
- Previous active checkpoint: `local-lora-base`
- Final active checkpoint: `phase1_lora_coding_contrastive-replay_lora`
- Rollback occurred: `False`
- Rollback path: `checkpoints\phase1_lora_coding_contrastive\local-lora-base\adapter.json`

## Conclusion

The Phase 1 protocol worked: the candidate was evaluated old-vs-new, decided by thresholds, and checkpoint state was updated rollback-safely.
