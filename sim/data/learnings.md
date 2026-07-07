# Learned principles

Auto-distilled from Self-Improve runs. Stylistic lessons auto-inject into the generator + optimizer prompts once support ≥ 2.

## Structural — suggested lint rules (promote to code by hand)
- **Ensure agents adhere strictly to their designated roles to prevent off-role behavior.** _(support 1, avg +7.0, ACTIVE)_
- **For real-time agents, trigger only on explicit evidence in the newest input and ignore stale or resolved prior context.** _(support 1, avg +5.0, ACTIVE)_
- **Role-specific agents should verify the latest speaker/source before acting, rather than inferring whose problem to solve from surrounding context.** _(support 1, avg +5.0, ACTIVE)_
- **Use cooldowns and unresolved-problem checks for agents prone to repeated advice, so they remain sparse without missing fresh issues.** _(support 1, avg +6.0, ACTIVE)_
- **Gate advice on the most recent explicit relevant cue, and suppress responses based only on older context or conversational transitions.** _(support 1, avg +16.0, ACTIVE)_
- **Define each agent’s lane with speaker/source constraints and non-overlap rules so agents do not respond to the wrong participant or duplicate another agent’s job.** _(support 1, avg +15.0, ACTIVE)_
- **Tune cooldowns by task urgency: same-turn issues need permissive firing, while repetitive logistics or status checks need stronger cooldowns to avoid stale repeats.** _(support 1, avg +16.0, ACTIVE)_
- **For commitment-tracking agents, require explicit owner-plus-action evidence and forbid inferred details or overlap with planning/scheduling advice.** _(support 1, avg +16.0, ACTIVE)_
- **Trigger agents only from explicit signals in the latest relevant external turn; do not let prior context or user-originated side remarks activate real-time advice.** _(support 1, avg +10.0, ACTIVE)_
- **Give each agent narrow role boundaries with explicit exclusions so it cannot drift into adjacent coaching responsibilities.** _(support 1, avg +10.0, ACTIVE)_
- **For real-time copilots, tune cooldowns around immediacy: allow same-turn responses to clear direct triggers while preventing delayed stale whispers.** _(support 1, avg +2.0, ACTIVE)_
- **Constrain rewrite or repair agents to a single concrete output form to prevent them from becoming generic advice generators.** _(support 1, avg +2.0, ACTIVE)_
- **Background or scheduled agents should use valid trigger wiring and perform silent state updates instead of emitting user-visible messages.** _(support 1, avg +9.0, ACTIVE)_
- **Specialist agents should have narrow, concrete, mutually disjoint trigger lanes so they do not answer outside their role or overlap with other agents.** _(support 1, avg +9.0, ACTIVE)_
- **Silent background executions should leave an explicit observable state marker rather than creating a visible notification.** _(support 1, avg +4.0, ACTIVE)_
- **Validate trigger conditions against the actual shared-state schema so agents can fire or write state reliably without broken event wiring.** _(support 1, avg +12.0, ACTIVE)_
- **Keep background summarization/state maintenance silent unless user-facing output is explicitly needed.** _(support 1, avg +12.0, ACTIVE)_
- **Tune agents according to their observed failure mode: expand under-firing agents around explicit user signals while narrowing overactive agents with stricter trigger conditions.** _(support 1, avg +8.0, ACTIVE)_
- **When coordination is already working, improve quality by tightening agent lanes, latest-turn gates, cooldowns, and overlap suppressions rather than rewiring event flow.** _(support 1, avg +16.0, ACTIVE)_

## Stylistic — injected into prompts when ACTIVE
- **Reduce whisper frequency by increasing cooldown periods and emphasizing criticality to maintain high signal-to-noise ratio.** _(support 1, avg +6.0, candidate)_
- **Ensure whispers provide unique, high-value insights to reduce noise and improve signal quality.** _(support 1, avg +7.0, candidate)_
- **Capture tasks or constraints only when the user makes a new, explicit commitment or states a quoteable constraint; avoid inventing actions from vague plans.** _(support 1, avg +6.0, candidate)_
- **Advice agents should act only on the latest relevant user turn and suppress stale or generic suggestions.** _(support 1, avg +9.0, candidate)_
- **Default agents to latest-turn, concrete evidence gates rather than broad or stale interpretation, especially when multiple agents could comment on the same moment.** _(support 1, avg +12.0, candidate)_
- **Reduce noise by suppressing routine low-value coaching, praise, and generic clarifications; use cooldowns to prevent repetitive whispers.** _(support 1, avg +12.0, candidate)_
- **Recover useful coverage by allowing only high-threshold, concrete trigger moments; avoid reintroducing vague or generic triggers when widening an agent’s scope.** _(support 1, avg +4.0, candidate)_
- **Require each intervention to provide a precise, actionable next behavior and include prematurity guards so advice is not generic, stale, or formulaic.** _(support 1, avg +2.0, candidate)_

## Domain-specific
_(none yet)_
