## 9. A/B Testing Plan for Evaluating HR Intervention Effectiveness

The goal is to test whether proactive intervention on employees identified by the model as **high risk** reduces actual attrition.

### Hypotheses
Let:
- $p_C$ = 90-day attrition rate in the control group
- $p_T$ = 90-day attrition rate in the treatment group

Null hypothesis:

$$
H_0: p_T \ge p_C
$$

Alternative hypothesis:

$$
H_1: p_T < p_C
$$

### Groups
- **Control:** high-risk employees who receive no intervention
- **Treatment:** high-risk employees who receive intervention

Only employees classified as high risk should enter the experiment, because this is the real target population for action.

### Randomization and contamination
Employees should be assigned randomly to treatment and control.  
To reduce contamination:
- use a strict intervention protocol,
- avoid informal intervention in the control group,
- if needed, randomize by manager or team rather than by employee.

### Primary metric
- **90-day attrition rate**

### Secondary metrics
- employee satisfaction
- performance score
- absenteeism
- longer-horizon retention

### Sample size
This is a two-proportion test. Assume:
- baseline high-risk attrition: $p_C = 0.20$
- target treated attrition: $p_T = 0.15$
- significance level: $\alpha = 0.05$
- power: $0.8$

Then:

$$
\bar p = \frac{p_C + p_T}{2} = 0.175
$$

Approximate sample size per group:

$$
n \approx ((1.96 * \sqrt{2\bar p(1-\bar p)} + 0.84 * \sqrt{p_C(1-p_C)+p_T(1-p_T)})^2)/(p_C-p_T)^2
$$

Using:
- $z_{1-\alpha/2} \approx 1.96$
- $z_{1-\beta} \approx 0.84$

gives approximately:

$$
n \approx 904
$$

So the experiment requires about:
- **904 employees in treatment**
- **904 employees in control**
- **1,808 total**

### Minimum detectable effect
I interpret “5% reduction” as an **absolute reduction of 5 percentage points**:

$$
20\% \rightarrow 15\%
$$

This is business-meaningful, but may be ambitious in practice. A smaller effect would require a much larger sample.

### Minimum duration
The experiment must include:
- time to enroll enough high-risk employees,
- time to apply the intervention,
- a full 90-day observation window.

So the minimum duration is:

$$
\text{enrollment time} + 90 \text{ days}
$$

### Ethics
Main ethical issues:
- unequal treatment,
- fairness across groups,
- privacy of HR data.

Mitigations:
- use only low-risk interventions,
- get HR/legal approval,
- monitor subgroup fairness,
- if the intervention works, consider later rollout to the control group.

### Monitoring and decision rule
The new intervention policy should be adopted only if the treatment group shows:
- lower 90-day attrition,
- acceptable employee-satisfaction and performance outcomes,
- a practically favorable false-positive / false-negative tradeoff.

### Limitations
A/B testing in HR is harder than in product analytics because of:
- small eligible populations,
- delayed outcomes,
- contamination between employees or managers,
- ethical constraints.

### Alternatives
If randomization is difficult, possible quasi-experimental alternatives are:
- difference-in-differences,
- propensity-score matching,
- regression discontinuity around a risk threshold.

### Conclusion
The cleanest design is a randomized experiment on high-risk employees, with 90-day attrition as the primary outcome. However, feasibility depends on sample size, contamination risk, and ethics, so quasi-experimental alternatives may be needed in practice.