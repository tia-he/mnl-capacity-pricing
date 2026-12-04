# MNL Choice Modeling & Capacity-Constrained Time-Slot Pricing

Pricing personal-training sessions at a 10,000-member health club using a multinomial logit (MNL) choice model, hourly floor-capacity constraints, and peak / off-peak price tiers.

![Hourly utilization under each pricing policy](figures/hourly_utilization.png)

## Business question

Members can book a training session in one of six daily time slots (6 am – 11 pm) or not book at all. Using a 1,000-member WTP survey:

1. How much do students value each time slot, and is the average enough to model demand?
2. How do we calibrate a choice model for students vs. non-students?
3. What flat prices maximize revenue if capacity is ignored?
4. How congested would the floor be — and what are the best prices once capacity (20 sessions/hour) is enforced?
5. Does a peak / off-peak price menu for non-students do better?

## Approach

- **Demand model:** segment-level MNL with an outside (no-purchase) option. Slot utilities come from mean WTP; the Gumbel scale is calibrated from the average within-slot WTP variance (µ = √(6V̄)/π).
- **Segments:** students (29.2% of members) vs. non-students (fixed + flexible schedules pooled, 70.8%).
- **Optimization:** SciPy constrained optimization with price-ordering constraints (student ≤ off-peak ≤ peak) and six hourly capacity constraints; multiple starting points per problem.
- **Peak-set search:** exhaustive comparison of all 62 non-empty, proper subsets of time slots as the "peak" tier.
- **Implementation check:** cents-rounded price menus verified to remain capacity-feasible.

## Key results

| Policy | Student | Non-student off-peak | Non-student peak | Gross revenue / day | Peak hourly load |
|---|---|---|---|---|---|
| Unconstrained flat rates | $68.97 | $87.27 | $87.27 | $80,647 | 104 (522% of capacity) |
| Capacity-constrained flat rates | $107.55 | $168.39 | $168.39 | $29,441 | 20.0 |
| **Peak / off-peak menu** | **$107.55** | **$140.56** | **$166.43** | **$36,705** | **20.0** |

- Ignoring capacity, every slot is overbooked — noon–2 pm demand would exceed capacity by 5×.
- Enforcing capacity with flat prices leaves most off-peak hours under-used (33–71% utilization).
- The best peak set is **6–9 am, noon–2 pm and 9–11 pm**. The tiered menu lifts daily revenue by **+$7,264 (+24.7%)** over constrained flat pricing, filling previously idle hours without breaching capacity.
- Counter-intuitively, the high-WTP 5–9 pm slot belongs in the *off-peak* tier: at four hours long it can absorb more sessions under the same hourly limit.

![Student WTP distributions by slot](figures/student_histograms.png)

## Repository structure

```
├── analysis.py                    # calibration, optimization, peak-set search, figures
├── data/
│   └── health_club_wtp_survey.csv # 1,000 survey responses (WTP per slot, member type)
├── results/                       # model parameters, scenario summary, utilization tables, JSON
├── figures/                       # generated charts
├── report.pdf                     # 5-page written analysis
└── requirements.txt
```

## Reproduce

```bash
pip install -r requirements.txt
python analysis.py
```

## Limitations

- MNL is calibrated from WTP moments rather than estimated from observed purchases, and assumes a single scale per segment.
- Capacity is enforced in expectation, not as a guarantee against random overload.
- Some optimal prices exceed the highest observed WTP ($150); demand there relies on the logit tail and should be validated before deployment.

**Tools:** Python · pandas · NumPy · SciPy · Matplotlib
