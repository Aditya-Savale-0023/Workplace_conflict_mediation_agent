import json
import pandas as pd
import streamlit as st
from pathlib import Path

from agents.genai_llm import backend_name
import experiments
from interactive_engine import (approve_agreement, collect_team_input, commitment_questions, create_session,
                                escalation_message, helper_reviews, negotiation_outline, readiness, recommend_tactic,
                                record_commitment_check, submit_message, suggest_agreement, validate_proposal)
from logic.agreement import acceptance_status, render_agreement
from main import default_agent, load_scenarios, new_state, run_simulation
from strategy.bayes_trust import clarifying_questions, credibility, interest_ledger
from strategy.evaluator import (evaluate, llm_report, manipulation_sensitivity, nlu_report, report_text,
                                save_report, summarize_runs)
from strategy.rl_policy import RLAgent, compare_with_baselines

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="Workplace Conflict Mediation Agent", layout="wide")

@st.cache_resource
def get_rl():
    return default_agent()

@st.cache_data
def load_policies():
    return json.loads((BASE / "data" / "org_policies.json").read_text(encoding="utf-8"))

def resp_lines(items):
    return "\n".join(f"{r['owner']}: {r['task']}, {r['due_days']} days" for r in items or [])


scenarios = load_scenarios()
policies = load_policies()
rl = get_rl()

st.title("Workplace Conflict-Mediation Agent")
st.caption("Group 15, Artificial Intelligence. Decision support only: serious concerns go to a human.")
backend = backend_name()
if backend == "ollama":
    st.success("Dialogue backend: local Ollama model.")
else:
    st.warning("Ollama is not reachable, so the mediator uses scripted offline replies. Nothing is sent to a hosted model.")

with st.sidebar:
    st.header("Scenario")
    title = st.selectbox("Choose a conflict", [s["title"] for s in scenarios])
    scenario = next(s for s in scenarios if s["title"] == title)
    st.caption(f"Dialogue backend: {backend}")
    st.caption("Scenario type: " + scenario["category"].replace("_", " "))
    st.caption("Authority: " + "; ".join(f"{k}: {v}" for k, v in scenario.get("authority", {}).items()))
    show_hidden = st.checkbox("Show simulation ground truth (demonstration only)", value=False)
    if show_hidden:
        st.warning("Ground truth is for demonstration only and must never be passed to mediator prompts: "
                   f"Employee goal: {scenario['employee']['hidden_goal']}; Manager goal: {scenario['manager']['hidden_goal']}.")

if st.session_state.get("interactive_scenario_id") != scenario["id"]:
    st.session_state["interactive_scenario_id"] = scenario["id"]
    st.session_state["interactive_state"] = create_session(scenario, policies)
    for transient_key in ("last_agreement_check", "approval_result", "helper_reviews"):
        st.session_state.pop(transient_key, None)

interactive_tab, simulation_tab, modules_tab = st.tabs(["Interactive mediation", "Automated simulation", "Modules and evaluation"])

with interactive_tab:
    state = st.session_state["interactive_state"]
    left, right = st.columns([2, 1])
    with left:
        st.subheader(scenario["title"])
        st.caption("Pick who is speaking and type a message. The mediator replies to it, and the conversation carries over between messages.")
        role = st.radio("Speak as", ["employee", "manager"], horizontal=True, key=f"role_{scenario['id']}")
        for i, msg in enumerate(state["transcript"]):
            with st.chat_message("assistant" if msg["role"] == "mediator" else "user"):
                st.markdown(f"**{msg['role'].title()}**: {msg['text']}")
        if state["status"] == "escalated":
            st.error(escalation_message(state))
            for f in (state.get("audit") or {}).get("blocking", []):
                st.write(f"- Blocking finding ({f['check']}): {f['detail']}")
        elif state["status"] == "resolved":
            st.success("Agreement approved and documented.")
        with st.expander("What is stated, inferred or unverified"):
            st.dataframe(pd.DataFrame(interest_ledger(state)), hide_index=True)
            for q in clarifying_questions(state):
                st.write("- " + q)
        if state["status"] == "running":
            st.caption("Suggested next mediator move (learned policy, advice only): "
                       + recommend_tactic(state, rl).replace("_", " "))
        user_text = st.chat_input("Write your message", disabled=state["status"] != "running", key=f"chat_{scenario['id']}")
        if user_text:
            submit_message(state, role, user_text)
            st.session_state["interactive_state"] = state
            st.rerun()
    with right:
        st.subheader("Agreement builder")
        st.write("Edit the terms and validate them. The agreement is final only after the policy check and the required approvals.")
        if st.button("Suggest a feasible, balanced proposal (maximin)", disabled=state["status"] != "running", use_container_width=True):
            proposal = suggest_agreement(state)
            if proposal:
                st.session_state["agreement_resp"] = resp_lines(proposal.get("responsibilities") or scenario.get("default_responsibilities"))
                st.session_state["agreement_budget"] = int(proposal["budget"])
                st.session_state["agreement_hours"] = int(proposal["hours_per_week"])
                st.session_state["agreement_deadline"] = int(proposal["deadline_days"])
                st.session_state["agreement_note"] = proposal.get("note", "")
                st.rerun()
            else:
                st.error("No policy-feasible proposal exists. Review the constraints.")
        if st.button("Show offer and counter-offer outline", use_container_width=True, disabled=state["status"] != "running"):
            st.session_state["outline"] = negotiation_outline(state)
        if st.session_state.get("outline") and state["status"] == "running":
            for step in st.session_state["outline"]["path"]:
                who = step["proposer"]
                st.write(f"Round {step['round']}: {who} offers {step['terms']} and it is "
                         f"{'accepted' if step['accepted'] else 'rejected'}." if step["terms"] else
                         f"Round {step['round']}: {who} makes no acceptable offer.")
        budget = st.number_input("Budget", min_value=0, max_value=100000, value=int(st.session_state.get("agreement_budget", 3500)), step=100, key="agreement_budget")
        hours = st.number_input("Hours per week", min_value=0, max_value=100, value=int(st.session_state.get("agreement_hours", 40)), step=1, key="agreement_hours")
        deadline = st.number_input("Deadline (days)", min_value=0, max_value=365, value=int(st.session_state.get("agreement_deadline", 7)), step=1, key="agreement_deadline")
        note = st.text_input("Summary", value=st.session_state.get("agreement_note", ""), key="agreement_note")
        resp_text = st.text_area("Responsibilities (one per line: owner: task, N days)", key="agreement_resp", height=110,
                                 placeholder="employee: keep the tracker updated, 7 days\nmanager: send the data, 3 days",
                                 help="Owners: employee, manager, both, hr, team. Leave empty to use the scenario's default responsibilities, which the agreement will label as defaults.")
        agreement = {"budget": int(budget), "hours_per_week": int(hours), "deadline_days": int(deadline),
                     "responsibilities": resp_text.strip(), "note": note.strip()}
        if st.button("Validate proposal", use_container_width=True):
            check = validate_proposal(state, agreement)
            st.session_state["last_agreement_check"] = check
        if st.session_state.get("last_agreement_check"):
            chk = st.session_state["last_agreement_check"]
            if chk["valid"]:
                st.success("Passes the policy constraints and the fairness check.")
                st.info("Approvals required: " + ", ".join(chk["required_approvals"]))
            else:
                st.error("Proposal rejected by the policy or fairness check.")
                for reason in chk["reasons"]:
                    st.write(f"- {reason}")
        st.divider()
        st.caption("Terms count as on the table after you press Validate or Suggest.")
        accepted, missing = acceptance_status(state)
        st.write(f"Accepted these exact terms: {', '.join(accepted) or 'nobody'}. Still needed: {', '.join(missing) or 'none'}.")
        pending = commitment_questions(state)
        if pending:
            st.markdown("**Earlier commitments to check**")
            for idx, question in pending:
                st.write(question)
                outcome = st.selectbox("Answer", ["confirmed", "denied", "unresolved"], key=f"cm_{scenario['id']}_{idx}")
                if st.button("Record answer", key=f"cmbtn_{scenario['id']}_{idx}"):
                    record_commitment_check(state, idx, outcome)
                    st.rerun()
        if scenario.get("team_representative"):
            if state.get("team_input"):
                st.write("**Team representative:** " + state["team_input"])
            elif st.button("Hear the team representative", use_container_width=True):
                collect_team_input(state)
                st.rerun()
        blockers = readiness(state)
        if blockers:
            st.info("Before this can be documented:")
            for b in blockers:
                st.write("- " + b)
        else:
            st.success("Ready for approvals.")
        manager_approved = st.checkbox("Manager approval received", key="manager_approved_box")
        hr_approved = st.checkbox("HR approval received (hr_finance and/or hr_oversight, if required)", key="hr_approved_box")
        if st.button("Approve and document agreement", type="primary", use_container_width=True,
                      disabled=state["status"] != "running"):
            state["proposed_agreement"] = agreement
            result = approve_agreement(state, manager_approved, hr_approved)
            st.session_state["interactive_state"] = state
            st.session_state["approval_result"] = result
            st.rerun()
        if st.session_state.get("approval_result"):
            result = st.session_state["approval_result"]
            if result["approved"]:
                st.success("Agreement approved. The independent evaluator audit passed.")
                st.text(render_agreement(state["final_agreement"]))
            elif result.get("escalated"):
                st.error("The independent evaluator audit blocked this agreement. Nothing was documented.")
                for reason in result["reasons"]:
                    st.write(f"- {reason}")
            else:
                st.warning("Agreement not approved yet.")
                for reason in result["reasons"]:
                    st.write(f"- {reason}")
            for w in result.get("warnings", []):
                st.warning(f"Evaluator warning ({w['check']}): {w['detail']}")
        if st.button("Run independent role reviews", use_container_width=True):
            st.session_state["helper_reviews"] = helper_reviews(state)
        if st.session_state.get("helper_reviews"):
            with st.expander("Team representative, HR and evaluator", expanded=True):
                reviews = st.session_state["helper_reviews"]
                st.markdown("**Team representative**")
                st.write(reviews["team_representative"])
                st.markdown("**HR policy review**")
                st.json(reviews["hr_policy"])
                st.markdown("**Independent evaluator**")
                st.json(reviews["evaluator"])
        st.download_button("Download conversation JSON", json.dumps({k: v for k, v in state.items() if k not in ("scenario", "policies")}, indent=2, default=str),
                           file_name=f"mediation_{scenario['id']}.json", mime="application/json", use_container_width=True)

with simulation_tab:
    st.subheader("Automated end-to-end simulation")
    st.caption("This mode runs scripted participant profiles automatically. Use Interactive mediation to participate yourself.")
    llm_review = st.checkbox("Add local LLM evaluator review", value=False, key="sim_llm_review", disabled=backend == "stub")
    if st.button("Run full simulation", type="primary", key="run_simulation"):
        with st.spinner("Running mediation simulation..."):
            sim_state = run_simulation(new_state(scenario), rl_agent=rl)
            text = report_text(sim_state)
            if llm_review:
                text += "\n\nLLM evaluator:\n" + llm_report(sim_state)
            save_report(sim_state, text)
        st.session_state["simulation_result"] = (sim_state, text)
    if st.session_state.get("simulation_result"):
        sim_state, report = st.session_state["simulation_result"]
        if sim_state["scenario"]["id"] == scenario["id"]:
            if sim_state["status"] == "resolved": st.success("Resolved: the agreement passed the policy checks and was approved.")
            elif sim_state["status"] == "escalated": st.error(escalation_message(sim_state))
            else: st.warning(f"Simulation status: {sim_state['status']}")
            a, b, c, d, e, f = st.tabs(["Transcript", "Plan & trace", "Trust", "Agreement & policy", "Fairness report", "RL vs baselines"])
            with a:
                for i, msg in enumerate(sim_state["transcript"]):
                    with st.chat_message("assistant" if msg["role"] == "mediator" else "user"):
                        st.markdown(f"**{msg['role'].title()}**: {msg['text']}")
            with b: st.dataframe(pd.DataFrame(sim_state["trace"]), hide_index=True)
            with c:
                st.line_chart(pd.DataFrame(sim_state["trace"]).set_index("turn")[["trust_employee", "trust_manager"]])
                st.write("Willingness posterior:", sim_state.get("willingness", {}), " Credibility from records:", {p: credibility(sim_state, p) for p in ("employee", "manager")})
            with d:
                if sim_state.get("final_agreement"):
                    st.text(render_agreement(sim_state["final_agreement"]))
                st.dataframe(pd.DataFrame(sim_state["constraint_checks"]), hide_index=True)
                if sim_state.get("claim_report"): st.dataframe(pd.DataFrame(sim_state["claim_report"]), hide_index=True)
            with e:
                st.code(report)
                st.json(evaluate(sim_state))
                st.download_button("Download fairness report", report, file_name=f"fairness_report_{scenario['id']}.txt")
            with f:
                if st.button("Run comparison (1000 simulated episodes each)"):
                    st.dataframe(pd.DataFrame(compare_with_baselines(getattr(rl, "base", rl), 1000)).T)
                    st.caption("Measured on the toy simulator in strategy/rl_policy.py. This is not evidence about real mediation.")

with modules_tab:
    st.subheader("Evaluation across all scenarios")
    st.caption("Runs every scenario with the scripted participants. Agreement rates here describe the simulator, not real people.")
    if st.button("Run all scenarios"):
        with st.spinner("Running..."):
            runs = [run_simulation(new_state(sc), rl_agent=rl) for sc in scenarios]
            st.session_state["batch"] = summarize_runs(runs)
    if st.session_state.get("batch"):
        rows, summary = st.session_state["batch"]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.json(summary)
        for label, both in nlu_report().items():
            r, h = both["rules"], both["hybrid"]
            st.write(f"NLU, {label}: {r['n']} messages, intent accuracy {r['intent_accuracy']} with rules alone, "
                     f"{h['intent_accuracy']} with rules and the trained model.")
        trials = manipulation_sensitivity(scenarios, policies)
        st.write(f"Understating a stated limit by 25 percent changed the chosen proposal in "
                 f"{sum(t['proposal_changed'] for t in trials)} of {len(trials)} trials.")
    st.subheader("Ablation experiments")
    st.caption("Five conditions on the same generated variants of the nine non-safety scenarios (12 each), with scripted participants.")
    if st.button("Run ablation experiments"):
        with st.spinner("Running (a few seconds)..."):
            st.session_state["ablation"] = experiments.run_all(per=12, seed=7)
    if st.session_state.get("ablation"):
        results, n_variants = st.session_state["ablation"]
        st.dataframe(pd.DataFrame(results))
        st.caption(f"{n_variants} variants. Differences between the learned and random pausing are small.")
    st.subheader("Where each module lives")
    modules = [
        ("Search and evidence graph (logic/search_graph.py)", "Graph of people, events, communications, claims and commitments. BFS retrieves related records, and each claim is labelled supported, contradicted, mixed or unverified."),
        ("Game tree and maximin (logic/game_theory.py)", "Alternating offers solved by backward induction. In the simulation it chooses which offer is tabled next, and rejected offers leave the pool. Also the authority-aware fairness measure (share of the available gain each party gives up). Utilities use each party's stated limits, not hidden goals."),
        ("Constraint satisfaction (logic/csp_solver.py)", "Backtracking search over budget, hours, deadline and tasks moved. Rules cover policy caps, work needs, team capacity, task cost and verified commitments. Approval levels come from the budget and from the authority gap between the parties."),
        ("Planning (logic/planner.py)", "STRIPS-style actions with preconditions and effects, shortest-plan search, and replanning after rejected or infeasible proposals, trust collapse or a safety flag."),
        ("Uncertainty (strategy/bayes_trust.py)", "Bayesian trust and willingness, a separate credibility estimate from the records, a stated/inferred/speculative ledger, strategic-opening detection and clarifying questions. Likelihoods are assumptions."),
        ("Reinforcement learning (strategy/rl_policy.py)", "Tabular Q-learning over trust, phase, hostility and open issues, compared with fixed strategies on a toy simulator. In the simulation a second table decides whether the mediator pauses before proposing; in the interactive tab it suggests the next move."),
        ("NLU (agents/nlu_parser.py)", "Rule-based intents, accusations, offers, refusals, promises, conditions, commitments and sentiment. Negation-aware: 'I do not agree' is a refusal and 'I agree if...' is not an acceptance. One safety detector is used everywhere."),
        ("Agents (agents/)", "Employee, manager, team representative, mediator and HR speak in the simulation. The evaluator reports in strategy/evaluator.py. Any LLM turn is validated and replaced by scripted text if it fails."),
    ]
    for name, detail in modules:
        with st.expander(name):
            st.write(detail)
    st.warning("Limits: safety detection is rules plus a small trained model (about 0.7 intent accuracy on unseen wording) and can miss indirect language, and the trust likelihoods and RL rewards are assumptions. Serious cases must go to an authorised human.")
