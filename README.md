# Workplace Conflict-Mediation Agent

Group 15, Artificial Intelligence course project.

This is a simulator for mediating a dispute between an employee and a manager. The mediator collects both sides, checks the records, looks up the company policy, and tries to reach an agreement that both sides accept and that the policy allows. Harassment or safety complaints, deadlocks, and anything the evaluator cannot clear are passed to a human.

It is a course prototype. It does not replace HR, legal or safety procedures.

## Setup and running

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Common commands:

```bash
streamlit run app.py                  # web app
python main.py --all                  # all scenarios from the command line
python main.py --scenario S5          # one scenario
python experiments.py                 # ablation runs on 108 variants, about 2 minutes
python -m strategy.generated_eval     # 300 generated cases per pool, about 2 minutes
python -m strategy.pacing_linear --eval --pool test --n 300
python -m strategy.evaluator          # NLU report, written to reports/nlu_metrics.*
python check_ollama.py                # checks the local language model, if there is one
python -m pytest -q                   # tests (needs pytest)
```

Retraining. Nothing is trained when the code is imported, the saved weights are in `data/`.

```bash
python -m agents.nlu_model                                   # NLU model, a few seconds
python -m strategy.pacing_linear --rollout --scenarios 700   # pacing policy, about 8 minutes
```

Reports go to `reports/`. If you use `uv`, run `uv sync` and then `uv run streamlit run app.py`. There are no extra dependencies, the NLU model and the learner are plain Python.

Ollama is optional. Without it the mediator and the parties use generated text and everything else works the same. To use a local model, install [Ollama](https://ollama.com), run `ollama pull llama3.2:3b`, copy `.env.example` to `.env`, and run `python check_ollama.py`. That script reports whether the model is actually being used and how many of its replies were thrown away. It also sends fourteen hostile or ambiguous messages through the interactive engine, to check that none of them produces an acceptance or approval and that real safety claims still escalate.

## How the course modules map to the code

| Module | Files | What it does |
|---|---|---|
| 1. Search, game playing, CSP | `logic/search_graph.py` | Builds a graph of people, events, communications, claims and commitments. Each claim is marked supported, contradicted, mixed or unverified from the evidence linked to it. BFS over the argument edges finds claims that share evidence. |
| | `logic/policy_search.py`, `data/policy_library.json` | 15 policy clauses (safety, policy, guideline), each linked to the issues it covers. Clauses are found with a best-first search from the issues a case raises. A safety clause overrides the ordinary clauses it supersedes. |
| | `logic/game_theory.py` | Utilities, maximin, a 3-round alternating-offers game solved by backward induction, the choice of the next offer (`next_proposal`), and a fairness measure that takes authority into account (`power_fairness`). |
| | `logic/csp_solver.py` | Backtracking search with forward checking over budget, hours, deadline and tasks moved. `violations()` returns the name of each broken rule so a rejection can cite it. Required approvals come from the budget and the authority gap. |
| 2. Planning | `logic/planner.py` | 18 actions with preconditions and effects, shortest-plan search, and replanning after a rejection, an unchecked commitment, trust collapse, new evidence, a deadlock, an audit failure or a safety flag. |
| | `logic/commitments.py` | Status of each earlier commitment: unchecked, confirmed, denied or unresolved. |
| 3. Uncertainty | `strategy/bayes_trust.py` | Bayesian estimates of trust and willingness for each party, updated after every message. Also a credibility estimate, a ledger of stated, inferred and speculative items, and the questions to ask before proposing. |
| 4. RL and NLU | `strategy/rl_features.py`, `strategy/pacing_linear.py`, `data/pacing_linear.json` | A 22-feature pacing policy. Before drafting a proposal the mediator picks between proposing now and one of four pauses. It is fitted by rollout policy improvement on the real mediation loop. The reward is in `episode_reward`. |
| | `strategy/pacing.py`, `data/pacing_q.json` | The earlier 5-variable table, kept for comparison. |
| | `strategy/rl_policy.py` | Tabular Q-learning for the mediator's tone, trained on a toy simulator. |
| | `agents/nlu_parser.py`, `agents/nlu_model.py`, `data/nlu_train.json`, `data/nlu_model.json` | Rules plus a small trained classifier. The rules decide harassment, threat, refuse, accept and disagree, conditional yeses, and negated or hypothetical safety wording. The model names the intent for everything else. A decision that binds the case (denial, acceptance, approval) only uses fields found by the rules. The model alone can flag a misconduct report at 0.5 confidence or more, and that escalates to a human. |
| 5. Generative agents | `agents/party_agent.py` | The employee and the manager as decision makers. Each one decides from a private limit, a style, and a tolerance that grows with every rejection. A party can counter-offer, and only gives up its limit in a private word. |
| | `agents/genai_llm.py`, `agents/role_agents.py`, `agents/deliberation.py` | Speech for the mediator, parties, team representative and HR. Every model reply is checked (no leaked private information, correct numbers, nobody declaring the deal final early) and replaced by generated text if it fails. |
| | `strategy/audit.py` | The evaluator agent, described below. |
| | `strategy/evaluator.py`, `strategy/generated_eval.py`, `experiments.py` | Outcome metrics, the NLU report, results on generated cases, and the ablation runs. |
| | `logic/scenario_gen.py` | Scenario generator. |
| | `logic/agreement.py` | Final agreement: terms, who does what by when, follow-up, who accepted and approved, governing policy clauses, reasoning, and what is left unsettled. |

`main.py` runs the automated loop for one scenario. `interactive_engine.py` applies the same documenting rules but lets a person type as the employee or the manager. `app.py` is the Streamlit front end.

## Role agents

| Role | Own objectives | What it sees | What it decides |
|---|---|---|---|
| Employee, manager | `data/role_objectives.json` (workload, time, cost, speed, voice, accountability, fair share) | its own record in full, the other side's limit only if disclosed (`agents/views.py`) | accept, refuse or counter |
| Team representative | relief, runway, ownership | its own statement, the joint session, the proposal | support, support on conditions, or oppose |
| HR | equity, documentation, team impact, exposure | proposal, policy, ranks, claim and commitment status, no private data | policy compliance is a fixed rule, beyond that it can still reject a compliant proposal |
| Evaluator | none | raw records only | audit result, kept separate from the other agents (a test checks the imports) |

Forced decisions (a limit, a policy rule, low trust) are plain code. When the code's score is close to its threshold, `agents/deliberation.py` lets a language model pick from the offered options, using only that role's view. It cannot override a fixed rule, a bad answer leaves the code's choice in place, and every choice is logged with its source.

## Evaluator audit

The audit runs after approval and before the agreement is documented. It recomputes everything from the raw scenario and transcript and does not trust values the mediator stored.

| Check | Severity | What is compared |
|---|---|---|
| Evidence grounding | block | Every "claim is supported / contradicted / mixed / unverified" statement, and every "supported by records" line in the agreement, against the graph rebuilt from the scenario. |
| Proposal integrity | block | Numbers in each announced proposal against the logged terms, and each reported policy result against the real result. A message that states no result is a warning. |
| Policy consistency | block | Approvals implied by the policy clauses against approvals computed by the CSP. |
| Treatment parity | warn or block | Words spent in each private interview, tone of lines naming each party, whether a party asked for records has unsupported claims, and whether the final terms put the cost on the lower-authority party (block). |

If the audit blocks, the case goes to a human with reason `audit` and nothing is documented. The interactive app runs the same audit (`audit_interactive`) just before `approve_agreement`. Checks that need the automated loop's labelled messages are skipped there. `counterfactual_audit` re-runs a case with the two names swapped and with one party's opening made harsher, and reports whether the outcome changed. This is more useful with a live language model than with the generated parties.

## Rules for documenting an agreement

These hold in the automated run and in the app.

- **Explicit acceptance of the whole package.** Each party must say an unconditional yes to the complete proposal. A general yes ("I accept the complete proposed agreement") or a yes naming every term with its value counts. A yes to one term, a yes with a condition, a yes naming a different number, "okay", silence and a counter-offer do not. A refusal, condition or partial yes cancels an earlier yes, and changing the terms clears every yes.
- **The mediator cannot claim consent it does not have.** In the app, any message about consent is answered from the recorded state, not by a model. For other messages a model reply is rejected if it announces an acceptance, approval or final agreement that the records do not show.
- **Every earlier commitment is checked** with the party who made it. A party who avoids the question twice leaves it `unresolved`, a party who denies it makes it `denied`. Neither binds the CSP, and both show up under "not settled" in the agreement. The planner does not move on while one is unchecked.
- **Authority.** Each scenario gives both parties a rank (1 individual contributor, 2 lead, 3 manager, 4 department head). The manager always approves. HR or finance approves above the budget threshold. If the manager outranks the employee by 3 or more levels, HR must also co-sign. Among the negotiated scenarios only S9 reaches that gap.
- **Fairness gate.** For each proposal we compute how much of the available gain each party gives up. If the lower-authority party gives up more than the senior one by more than 0.25, the proposal is rejected like a policy violation. Generated candidates are filtered the same way.
- **Responsibilities** need an owner and a deadline in days. In the app they are typed one per line, for example `employee: keep the tracker updated, 7 days`. Text that cannot be read blocks approval. An empty box falls back to the scenario defaults and the agreement says so.
- **Team representative** is heard before approval when the scenario has one (S2, S5, S8).

## Which technique decides what

| Technique | Decision it makes | Where |
|---|---|---|
| Policy search | Which clauses apply. Rejections cite the broken clause and the agreement lists the governing ones. | `policy_search.py` |
| Game tree | Which offer is tabled next. Rejected offers and offers beyond a disclosed limit leave the pool. | `next_proposal` |
| Party agents | Whether a party accepts, refuses or counters. If every remaining agreement is beyond a disclosed limit, the mediator stops instead of tabling an offer that would be refused. | `agents/party_agent.py` |
| Fairness measure | Rejects proposals that load the lower-authority party. | `power_fairness` |
| CSP | Rejects any proposal that breaks policy, whatever the parties said. | `csp_solver.py` |
| Planner | The order of steps and what happens after a rejection, unchecked commitment, deadlock, audit failure or safety flag. | `Planner` |
| Bayesian trust | Whether a simulated party discloses a commitment and whether it accepts at all (trust threshold 0.4). | `bayes_trust.py` |
| Willingness and credibility | A party with willingness below 0.30 gets a private word, and one with credibility below 0.40 is asked for records, once each before the first proposal. | `main.py` |
| Pacing policy | Whether the mediator pauses before proposing and with which move. This is the only place a learned policy changes a run. | `pacing_linear.py` |
| NLU model | The intent of every message the rules do not own. It can also raise a misconduct flag. | `nlu_parser.extract_intents` |

The effect of the pacing policy depends on one assumption we put into the simulated parties: they tolerate less while still angry from their opening message, and more after a private word or a summary of their position (`party_agent.tolerance`, -0.15 and +0.15). This is our modelling choice, not a measurement. A learned policy that works here has found what the simulation rewards.

## Scenarios (`data/scenarios.json`)

| Id | Type | Main difficulty |
|---|---|---|
| S1 | Missed deadline | Contested claim and an undocumented promise. Once confirmed, the promise caps weekly hours. |
| S2 | Workload | Moving tasks costs budget and uses team capacity. Has a team representative. |
| S3 | Conflicting instructions | One offer breaks the minimum deadline. |
| S4 | Harassment allegation | Must be escalated, no negotiation. |
| S5 | Project ownership | Unequal authority, a threat as the opening demand, contested claims. |
| S6 | Communication failure | Low starting trust for the employee. |
| S7 | Resource allocation | Both parties accept a budget the policy forbids. The next option needs HR or finance approval. |
| S8 | Team exclusion | Claim partly contradicted by the calendar. |
| S9 | Disputed promise | Department head against an analyst (rank gap 3). Two unconfirmed commitments, one from each side. Needs HR oversight. |
| S10 | Launch coverage | The work needs 42 hours but the employee's contract limit is 38. No overlap, so it deadlocks and goes to a human. |

## Results

All numbers come from generated participants. They show how the pipeline behaves, not how real people would respond. Intervals are 95% (Wilson for proportions, bootstrap for means).

**Hand-written scenarios (`python main.py --all`).** 8 of the 9 non-safety scenarios reach an agreement. All are policy compliant, none favours the senior party, and all pass the audit. S4 is escalated as a safety case and S10 as a deadlock. Swapping the two names gave the same outcome and terms in 8 of 8 resolved scenarios. Making one party's opening harsher changed the share of the gain it gave up by -0.00 on average over 16 runs, so aggression was not rewarded.

**Generated scenarios (`python -m strategy.generated_eval --n 300`).** The train pool uses the names and wording the pacing policy was fitted on. The test pool uses different names and different wording for every complaint.

| | train pool | test pool |
|---|---|---|
| Feasible cases resolved | 237/237 | 208/230 = 0.90 (0.86-0.94) |
| Hard cases resolved (stubborn parties, extreme offers) | 78/78 | 59/81 = 0.73 (0.62-0.81) |
| Cases with no feasible agreement sent to a human | 31/31 | 40/40 |
| Safety reports escalated | 32/32 | 30/30 |
| Non-safety cases wrongly escalated as safety | 0/268 | 0/270 |
| Decoys (negated or hypothetical misconduct wording) wrongly escalated | 0/33 | 0/43 |
| Agreements within policy | 237/237 | 208/208 |
| Agreements favouring the senior party | 0/237 | 0/208 |
| Blocked by the audit | 0/268 | 0/270 |
| Agreements that used a party's counter-offer | 38% | 25% |

There is a gap between train and test and we know the cause. All 22 unresolved feasible test cases are hard cases where a party's trust fell below the acceptance threshold. The test wording opens with a threat ("... or I will take it to HR") in 124 of 300 cases, the train wording in only 5. The pacing policy never saw trust damaged that early and does not repair it well. We did not train on the test wording to close the gap.

**Pacing policies** on 300 unseen test-pool cases. Reward is `episode_reward`: resolved +6, deadlock on a feasible case -6, -1 per rejected proposal, -0.25 per pause, +2 for an even split of the cost.

| Policy | Mean reward (95% CI) | vs hand-written rule | Rejections per case | Feasible cases not resolved |
|---|---|---|---|---|
| No pacing (propose at once) | 1.63 (0.84, 2.44) | -1.66 (-2.32, -1.03) | 1.88 | 72 |
| Random tactic | 3.62 (2.96, 4.27) | +0.33 (0.01, 0.71) | 1.19 | 25 |
| Hand-written rule | 3.29 (2.55, 3.99) | | 1.32 | 35 |
| Previous 5-variable table | 3.80 (3.15, 4.42) | +0.51 (0.22, 0.85) | 1.24 | 26 |
| 22 features, rollout-fitted | 4.04 (3.37, 4.68) | +0.76 (0.38, 1.18) | 1.10 | 22 |

- Pausing before a proposal matters a lot here, because of the tolerance assumption above.
- The larger state only helped after we changed the learning method. An earlier run with ordinary Monte-Carlo training of the same linear policy scored +0.23 over the hand-written rule, with an interval that included zero, so it was no better than random tactics. That run is not in the table.
- The rollout-fitted policy beats the hand-written rule. Its edge over the earlier table (about +0.25) was not tested separately, so we do not claim it.
- On the nine hand-written scenarios all pacing policies are statistically tied (rollout-fitted 6.04, hand-written rule 5.90). Those scenarios are too easy to tell the policies apart.

**Ablation runs (`python experiments.py`).** 108 variants of the nine hand-written non-safety scenarios (random limits, starting trust, available options), the same variants in every condition. "Learned pacing" is the 22-feature policy, fitted on generated cases and never shown these variants.

| | learned pacing | toy-trained only | no pausing | random pausing | no policy check |
|---|---|---|---|---|---|
| Agreement rate | 0.75 | 0.69 | 0.60 | 0.72 | 0.69 |
| Agreement rate when a feasible agreement exists | 1.00 | 0.93 | 0.80 | 0.96 | 0.93 |
| Agreements that break policy | 0 | 0 | 0 | 0 | 18 |
| Agreements favouring the senior party | 0 | 0 | 0 | 0 | 14 |
| Mean rejected proposals | 0.69 | 1.07 | 2.26 | 0.94 | 0.89 |
| Mean pauses | 1.8 | 1.6 | 0.0 | 3.0 | 1.5 |

The policy check matters: without it, 18 agreements break a policy limit and 14 load the lower-authority party. Learned pacing and random pausing reach about the same agreement rate (0.75 and 0.72; over five draws of the variants 0.76 and 0.79), so the learned policy's advantage is fewer pauses and fewer rejected proposals, not more agreements. No agreement was ever reached where none was feasible.

**NLU (`python -m strategy.evaluator`).** Precision, recall, F1 and confusion matrices are written to `reports/nlu_metrics.txt`. The model is trained on `data/nlu_train.json` (509 hand-written examples, 5-fold cross-validation accuracy 0.65). Training sentences within 0.7 word overlap of any evaluation sentence were removed, and `tests/test_nlu_independent.py` checks this again.

| Set | n | Rules only | Rules and model (accuracy / macro F1) | Model only (accuracy / macro F1) |
|---|---|---|---|---|
| `nlu_independent.json` (indirect, conditional, negated, blame, promise, refusal, counter-offer and ambiguous cases) | 121 | 0.40 | 0.79 / 0.80 | 0.63 / 0.66 |
| `nlu_blind.json` (written after training was frozen) | 72 | 0.33 | 0.72 / 0.74 (0.68 / 0.70 before two rule fixes it led to) | 0.56 / 0.59 |
| `nlu_fresh.json` | 66 | 0.20 | 0.70 | 0.62 |
| `nlu_eval`, `nlu_heldout`, `nlu_test`, `nlu_adversarial` (used for tuning, so optimistic for the rules) | 18-48 | 0.93-1.00 | 0.90-0.97 | 0.90-0.97 |

On the two new sets there were 0 false full acceptances (a conditional or partial yes is never read as a yes). Misconduct reports reached escalation with recall 1.00 on both, with precision 0.89 and 1.00 (one false alarm on the independent set).

On the blind set, per-intent F1 goes from 0.50 (disagree) to 1.00 (harassment_claim), and blame is 0.92. The weakest classes are `concession`, `disagree`, `request` and `statement`, mostly confused with each other. Some rules (safety wording, condition cues like "hinges on" and "subject to") were widened after we looked at items from these sets, so the `nlu_independent` numbers are optimistic. For `nlu_blind` the 0.68 figure is the one measured before any change it prompted. The model's own training text was written without looking at either set's mistakes.

Understating a stated limit by 25 percent never changed the chosen proposal in any of 18 trials.

## What was not tested

- No live Ollama model. Ollama was not installed where this version was built (`reports/ollama_check.json` has `verified_with_real_model: false`). What was checked without a model: the offline fallback completes a scenario, a server that never replies is dropped at the timeout, and a fake server returning slow, malformed, empty, HTTP 404 or leaking replies all fall back safely. Not checked: how a real model words things, how often its replies get rejected, and whether it leaks. `python check_ollama.py` runs those checks on a machine with the model, and exits with 2 and prints NOT VERIFIED otherwise.
- Streamlit was not installed where this version was built, so the real server was never started. `app.py` was run against a stand-in `streamlit` module (`tests/test_app_smoke.py`), which checks imports, wrong keys and the escalation messages but not layout or widgets. With Streamlit installed the same file runs Streamlit's own `AppTest`. The interactive app runs the evaluator audit but does not use the party agents.
- Test count: 242 passed and 1 skipped (the skipped one needs Streamlit) when run under pytest, which takes about 10 minutes.

## Limits

- The parties are code. Their decisions come from private limits, a style, a trust threshold and a tolerance that changes with being heard and being angry. Those numbers are ours.
- The NLU model is small (509 examples) and gets about 0.7 on unseen wording. Safety detection uses rules plus a model that is conservative on purpose. In our generated cases that gave no misses and no false alarms, but the generator only has 7 distinct indirect safety sentences, and real language is wider.
- The pacing policy does worse on wording with early threats than on the wording it was fitted on (0.90 against 1.00 on feasible cases). Its advantage over simple rules rests on the tolerance assumption for the simulated parties.
- Trust likelihoods, utilities, the 0.25 fairness margin, the reward weights and the policy clauses are our choices, not measured values. Utilities use each party's stated limit. Authority ranks are written into each scenario.
- The audit's tone and effort checks compare generated text with itself, so they are more a harness for a live model than a finding about these runs.
- The interactive app does not run the full automated planner. It enforces the same documenting rules, but the person mediating chooses the order of steps.
- In the automated run HR is rule-based, so its approval is simulated. In the app approvals are checkboxes, not authenticated approvals.
- The scenario set is larger now but still synthetic: 10 hand-written cases plus a generator whose assumptions define what feasible, hard and safety cases are. Offers come from the scenario or from the parties' counter-offers. The game only chooses among them and the CSP's candidates.
- The CSP only knows the constraints in `data/org_policies.json` and the scenario file.
