---
title: Homework 4 -- Ukrainian School Math with Small LLMs
author: Vladyslav Shymanovskyi
course: Artificial Intelligence · UCU
date: 2026-12-13
---

**Fine-tuned model (LoRA adapter with model card):** [VladyslavSh/MamayLM-Gemma-3-4B-IT-v1.0-uk-school-math-lora](https://huggingface.co/VladyslavSh/MamayLM-Gemma-3-4B-IT-v1.0-uk-school-math-lora)

## 1. Task

The goal is to make a small open language model solve grade-5 math word problems written in Ukrainian and to predict
the numeric answer for each of the 3561 test problems. Only two models may produce the answers: Gemma-3-4B-it and
MamayLM-4B (the same Gemma model further trained on Ukrainian), as they are or fine-tuned. The training set has
1526 problems from 29 skills with answers, hints and typical wrong answers. The metric is accuracy, and an answer
counts only in the canonical format: an integer without spaces, a decimal with a dot, or a fraction in lowest terms. All of the code in one notebook.

## 2. Main takeaways of EDA

The skills are spread almost evenly, and their proportions in train and test are the same, so a validation set cut
from train represents the test set well. The problems are short and follow a small number of templates per skill
(for example, "Округли число 836463 до сотень."), which later made it easy to generate new problems of the same kind.

The most useful finding was a formatting rule: a non-integer answer (160 of 1526) is a decimal exactly when the
statement contains a decimal number, and a fraction otherwise, so `38 : 1000` must be answered `19/500`, not `0.038`.
The prompt states this rule, and a formatter rewrites the model's own number into the canonical form without computing
anything. It leaves every gold answer of the training set unchanged.

## 3. Method

**Validation.** I split off 400 problems, stratified by skill and with a fixed random seed, as the validation set.
The other 1126 problems formed the pool used for few-shot examples and training. Every prompting strategy and every
fine-tuned model was compared on exactly these 400 problems.

**Prompting.** Generation ran with vLLM in bf16 on an RTX 4090. I compared a direct answer, chain-of-thought
(step-by-step reasoning ending with "Відповідь: <число>"), few-shot chain-of-thought (three examples of the same
skill, taken from the model's own correct solutions on pool problems), and program-of-thought, where the model
writes a Python program that is executed. Each was also run with self-consistency (eight samples at temperature 0.7
and a majority vote), and in a "hybrid" chain-of-thought and program samples voted together.

**Fine-tuning.** I fine-tuned MamayLM, the model with the best prompting results, using LoRA (rank 16, alpha 32,
on all attention and MLP projections of the language model, 2 epochs, learning rate 1e-4 with cosine decay, effective
batch 16, maximum length 1024 tokens, loss only on the solution). The training solutions were written by the open
teacher model Qwen3-4B-Instruct-2507, which the rules allow as a teacher. For each problem the teacher wrote four
solutions, and a solution was kept only if its final answer matched the correct one. Programs were kept only if
running them printed the correct answer. The training problems were the 1126 pool problems plus synthetic problems
from my own Python generators. One generator per skill imitates the statement templates and computes the answer in
code. Generated statements that coincide with any train or test statement were discarded, so the model was never
trained on a test problem.

## 4. Experiments and results

Validation accuracy on the same 400 problems (the full prompting table is in Appendix A):

| Experiment | Model and setup | Accuracy |
|---|---|---|
| Prompting, single answer | MamayLM, direct answer / chain-of-thought / few-shot CoT | 66.2 / 79.2 / **95.2** |
| | Gemma, chain-of-thought / few-shot CoT | 85.5 / 90.2 |
| Prompting, voting | MamayLM, 8 CoT samples / few-shot CoT + few-shot programs (16) | 92.2 / **97.5** |
| Fine-tuning v1 | 2244 solutions for pool problems only (ablation), 1 sample / 8 votes | 93.0 / 98.5 |
| | + 2900 synthetic problems, 8028 solutions, 1 sample / 8 votes | **97.2 / 99.5** |
| Fine-tuning v2 | + teacher programs and extra problems for weak skills, 8 CoT + 8 program votes | **99.8** |
| Fine-tuning v3 | + 600 rounding problems with a precise method, 1 sample / 8 + 8 votes | 98.5 / 99.5 |
| Reinforcement learning | GRPO on top of v2, 8 votes / 8 + 8 votes | 99.2 / 99.8 |

Asking only for the answer gave 63-66%, and step-by-step reasoning added 13-22 points. MamayLM was weaker than Gemma
without examples (79.2% against 85.5%) but clearly better with three examples of the same skill (95.2% against 90.2%),
which is why I fine-tuned it. Programs were very reliable for arithmetic but often wrote the wrong program for unit
conversion or mixed fractions, so mixing program and text votes gave the best prompting result, 97.5%. The model rarely
made the "human" mistakes listed in the dataset (3-11% of its errors) and almost never made format errors. Most errors
were arithmetic slips, such as borrowing in decimal subtraction, and confusion in rounding, GCD and mass units.

The largest single gain came from fine-tuning: with one answer and no examples, MamayLM went from 79.2% to 97.2%,
matching the best prompting setup that needed 16 answers. The synthetic problems added 4.2 points of this. Since one
validation problem is worth 0.25 points, I also checked the models on 870 fresh synthetic problems, where the ordering
held: 80.3% for the base model, 91.0% without synthetic data and 96.2% with it. Training on the teacher's programs (v2)
gave the best validation result, 99.8%, with one rounding error left.

**Unsuccessful attempts.**

- Kaggle's T4 GPUs could not run Gemma 3: they have no bf16, float16 overflows (the model wrote "our our our ..."), and
  float32 ran at about 270 tokens per second. A rented RTX 4090 was about 25 times faster.
- The first program prompt gave inexact numbers because the model wrote `Fraction(8.38)` from a float. Asking for
  `Fraction('8.38')` raised MamayLM's program accuracy from 72.0% to 85.0%.
- GRPO, reinforcement learning that rewards a correct answer, gave no measurable gain (99.2-99.8%). Only 349 of
  2866 candidate problems were informative (the model sometimes right, sometimes wrong), and 100 steps were too few
  to change the remaining arithmetic slips.
- A precise rounding method taught through the teacher (v3) improved rounding only slightly, from 82.8% to 85.9% of
  correct samples.

## 5. Final model and how to reproduce it

The final model is the v3 recipe, which had the best average validation accuracy over the five inference strategies
(99.00% against 98.95% for v2), retrained with the 400 validation problems added (17462 examples). Validation can
no longer measure it, so the synthetic problems were the sanity check (96.9%). For each test problem it writes 16
step-by-step solutions and 16 programs, and the most frequent answer wins. The LoRA adapter with its model card is
published at [VladyslavSh/MamayLM-Gemma-3-4B-IT-v1.0-uk-school-math-lora](https://huggingface.co/VladyslavSh/MamayLM-Gemma-3-4B-IT-v1.0-uk-school-math-lora).

Public leaderboard scores of the four submissions: v1 0.99250, v2 0.99719, v3 0.99906, and the final model
1.00000. The selected submissions are `submission_final.csv` (the final model) and `submission_ft_v3.csv` (v3,
trained without the validation problems).

To reproduce, put the competition files into `data/`, log in to Hugging Face with access to Gemma, and run the notebook
from top to bottom on a GPU with bf16 support (an RTX 4090 was used, about ten hours from scratch). Generations are
cached in `outputs/gens/`, and training runs in a separate environment that the notebook creates.

## Appendix A. All prompting strategies

Validation accuracy (%) on 400 problems. "Votes" is the number of answers generated per problem.

| Strategy | Gemma | MamayLM | Votes |
|---|---|---|---|
| Direct answer | 63.2 | 66.2 | 1 |
| Chain-of-thought | 85.5 | 79.2 | 1 |
| Few-shot chain-of-thought | 90.2 | 95.2 | 1 |
| Program-of-thought | 76.5 | 85.0 | 1 |
| Few-shot program-of-thought | 92.8 | 90.8 | 1 |
| Chain-of-thought, voting | 94.5 | 92.2 | 8 |
| Few-shot chain-of-thought, voting | 92.5 | 96.8 | 8 |
| Program-of-thought, voting | 81.8 | 89.5 | 8 |
| Few-shot program-of-thought, voting | 93.8 | 93.0 | 8 |
| Hybrid: chain-of-thought + programs | 96.0 | 95.8 | 16 |
| Hybrid: few-shot chain-of-thought + few-shot programs | 97.2 | **97.5** | 16 |

![Validation accuracy per skill for four strategies of both models (hardest skills on top)](images/val_heatmap_by_skill.png)

## Appendix B. Fine-tuned models

| Model | Training examples | CoT, 1 sample | 8 CoT votes | 8 CoT + 8 program votes | Synthetic dev set (870) |
|---|---|---|---|---|---|
| MamayLM, no fine-tuning | 0 | 79.2 | 92.2 | 95.8 | 80.3 |
| v1, pool problems only | 2244 | 93.0 | 98.5 | - | 91.0 |
| v1, pool + synthetic | 8028 | 97.2 | 99.5 | - | 96.2 |
| v2, + programs and weak skills | 14540 | 98.0 | 99.5 | **99.8** | 97.0 |
| GRPO on top of v2 | - | 98.0 | 99.2 | 99.8 | 97.2 |
| v3, + rounding method | 16289 | 98.5 | 99.5 | 99.5 | 97.5 |

![Validation accuracy and public leaderboard score at each stage](images/score_progress.png)
