# Economic Decision Logic

For customer *i*:

- Monthly contribution margin = `MonthlyCharges × contribution_margin_rate`
- Margin horizon value = `monthly contribution margin × horizon_months`
- Expected margin at risk = `P(churn) × margin horizon value`
- Expected retained margin = `P(churn) × margin horizon value × retention_success_rate`
- Expected net retention value = `expected retained margin − expected intervention cost`

Default expected intervention cost uses the conservative mode:

`contact_cost + retention_offer_cost`

Optional expected-redemption mode is:

`contact_cost + offer_redemption_probability × retention_offer_cost`

Break-even retention success rate:

`intervention cost / (P(churn) × margin horizon value)`

Break-even churn probability:

`intervention cost / (margin horizon value × retention success rate)`

Break-even churn probabilities above 1.0 are not clipped. They indicate that the intervention cannot break even under the current assumptions even if churn were certain.
