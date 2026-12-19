# RETENTION ECONOMICS & MODEL ASSUMPTIONS REGISTER
Coursework: BAA5123 AI and Decision Making — Topic 2

All economic calculations in this decision support system rely on explicit, configurable scenario parameters. In compliance with academic integrity standards, **these values are scenario assumptions, not verified historical company financials**.

---

## 1. Assumptions Table

| Assumption Parameter | Base Value | Unit | Rationale | Source | Sensitivity Range Tested? | Business Decision Implication |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `CONTRIBUTION_MARGIN_RATE` | 0.60 | Ratio (0 to 1) | `MonthlyCharges` reflects gross top-line billings. Direct variable network infrastructure and billing service costs consume ~40% of revenue. | Industry telecom benchmarks & project brief guidance | Yes (0.30 – 0.90) | Over-estimating margin exaggerates the justifiable intervention spend, causing over-spending on unprofitable accounts. |
| `RETENTION_SUCCESS_RATE` ($S$) | 0.25 | Probability | Not all contacted customers accept retention incentives. Historical customer management literature estimates a 20%–35% offer take-up. | Industry benchmark (El Attar & El-Hajj 2026; Rößler 2025) | Yes (0.05 – 0.60) | If actual effectiveness drops below ~14%, retention outreach on lower-tier accounts fails to break even. |
| `CONTACT_COST` | $15.00 | USD / customer | Accounts for retention specialist agent labor, outbound telephony telephony minutes, and CRM case logging overhead. | Operational retention team labor costing | Yes ($5.00 – $50.00) | Higher labor costs require restricting calls to customers with greater margin at risk. |
| `RETENTION_OFFER_COST` | $35.00 | USD / customer | Promotional discount, equipment upgrade concession, or temporary tariff reduction awarded to accepting customers. | Promotional discount guideline | Yes ($10.00 – $100.00) | Overly generous discounts destroy customer lifetime value even if churn is averted. |
| `MARGIN_HORIZON_MONTHS` | 12 | Months | Time window over which saved contribution margin is credited to the retention campaign. | Standard 1-year annual business planning cycle | Yes (3 – 24 months) | Shorter horizons penalize long-term value; longer horizons risk overestimating customer durability. |
| `WEEKLY_CONTACT_CAPACITY` | 250 | Accounts / week | Fixed headcount and operating hours of the dedicated customer retention management specialist desk. | Assignment brief constraint definition | Yes (50 – 500 accounts) | Primary binding operational constraint. Sizing weekly call lists ensures zero queue overflow. |
| `WEEKLY_RETENTION_BUDGET` | None (Optional) | USD / week | Optional hard monetary ceiling on weekly retention subsidies and administrative overhead. | Management constraint configuration | Yes (Tested with $120.00 in automated test suite) | When enabled, prevents over-expenditure even if contact capacity remains available. |

---

## 2. Mathematical Decision Logic

For each customer $i$:

$$\text{Estimated Monthly Margin}_i = \text{MonthlyCharges}_i \times \text{Contribution Margin Rate}$$

$$\text{Margin at Risk}_i = \text{Estimated Monthly Margin}_i \times \text{Margin Horizon}$$

$$\text{Expected Gross Retained Margin}_i = \hat{P}(\text{Churn}_i) \times S \times \text{Margin at Risk}_i$$

$$\text{Intervention Cost}_i = \text{Contact Cost} + \text{Retention Offer Cost}$$

$$\text{Expected Net Retention Value}_i = \text{Expected Gross Retained Margin}_i - \text{Intervention Cost}_i$$

### Customer Break-Even Condition
An outreach contact is economically viable if and only if:

$$\text{Expected Net Retention Value}_i > 0 \iff \hat{P}(\text{Churn}_i) > \frac{\text{Intervention Cost}_i}{S \times \text{Margin at Risk}_i} = P_{\text{breakeven}, i}$$
