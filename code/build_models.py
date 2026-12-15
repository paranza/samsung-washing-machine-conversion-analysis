"""Build 04_logit_models.ipynb: purchase probability by tier, Samsung against competitors.

Run:  python build_models.py   (after build_cleaning.py and build_tiers.py)
Reads work/clean/first_views.parquet and product_tiers.parquet.
Writes work/model_results.json.
"""
from nbbuild import md, code, build, MODEL_SETUP

md("""
# 04. Logit models: purchase probability by tier

**Course 30420 Marketing Analytics, Group 16**

After a shopper first views a Samsung washing machine, how does the probability of buying it later
in the same session differ between the core tier (below 450) and the higher tier (450 to below
700)? And is the difference specific to Samsung, or the same for competitors?

The tiers come from notebook 03 and use prices only.

| Model | Sample | Variables | Question |
|---|---|---|---|
| M0 | Samsung | Tier | The raw gap |
| M1 | Samsung | Tier, week, what the shopper did before the view | The gap for similar shoppers and weeks |
| M2 | Samsung and LG, core and higher | M1 plus brand and brand x tier | Is the gap specific to Samsung? |
| M3 | All six brands | Curve in log price, brand, controls | The pattern without any cut |
| M4 | Products with price changes | Product effects and log event price | The same product at different prices |

All models are logit (Session 12). We report predicted probabilities and their differences, not
coefficients, because coefficients of different logit models cannot be compared directly.

We report two kinds of standard errors. Clustering by user handles the fact that one shopper can
have several rows. But a tier belongs to a product, and Samsung has only 42 products in the two
tiers, a few of them with most of the views. So the tier comparison is in practice a comparison
of about 40 products. Clustering by product takes this into account and gives wider intervals.
When the two differ, we trust the product-level interval.

These are associations in observed data. They do not measure what a conversion test would gain.
""")

md("""
## Setup: control variables and model functions

The next cell is the same in notebooks 04 and 05. It defines the control variables and four
functions: fit a logit, predict a scenario, get its standard error, and compare two scenarios.
""")

code(MODEL_SETUP)

code("""
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

# Tables from notebooks 02 and 03.
first_views = pd.read_parquet(CLEAN / 'first_views.parquet')
product_tiers = pd.read_parquet(CLEAN / 'product_tiers.parquet').set_index('product_id')

# One row per first view of a washing machine, all six brands.
washers = add_model_columns(first_views[first_views.product_category.eq('washing_machine')])
washers['tier'] = washers.product_id.map(product_tiers.tier.astype(str))
washers['typical_price'] = washers.product_id.map(product_tiers.price)   # median price of the product
washers['log_typical_price'] = np.log(washers.typical_price)
washers['log_event_price'] = np.log(washers.price)                       # price at this view


def show(gap, label):
    '''Print one comparison on one line.'''
    print(f"{label:<34} {gap['p_low']:.2%} -> {gap['p_high']:.2%}   difference {gap['diff']*100:+.2f} points [{gap['diff_lo']*100:+.2f}, {gap['diff_hi']*100:+.2f}]   ratio {gap['ratio']:.2f} [{gap['ratio_lo']:.2f}, {gap['ratio_hi']:.2f}]")


# All comparisons are stored here and saved at the end.
GAPS = {}

samsung = washers[washers.brand.eq('samsung')]
print('Samsung, raw counts by tier:')
print(samsung.groupby('tier').agg(first_views=('y', 'size'), users=('user_id', 'nunique'), purchases=('y', 'sum'),
                                  rate=('y', 'mean'), median_price=('price', 'median')).round(4).to_string())
""")

md("""
## 1. Samsung: core against higher (M0, M1)

The controls in M1 are all known before the first view of the product:

- week, weekend, time of day;
- products and brands already viewed in the session, and whether this is the first washing machine of the session;
- whether something is already in the cart in this session;
- earlier sessions, whether the shopper has bought something before, and whether the shopper saw this product in an earlier session.

Time of day is in UTC, because we do not know the country of the store.
""")

code("""
# M0: tier only. M1: tier plus controls.
m0 = fit_logit('y ~ C(tier)', samsung)
m1 = fit_logit(f'y ~ C(tier) + {CONTROLS}', samsung)
n_purchases = int(samsung.y.sum())
n_purchases_higher = int(samsung[samsung.tier == "Higher"].y.sum())
print(f'M0: {int(m0.nobs):,} rows, {n_purchases} purchases, {len(m0.params)} parameters, pseudo R2 {m0.prsquared:.3f}')
print(f'M1: {int(m1.nobs):,} rows, {n_purchases} purchases, {len(m1.params)} parameters, pseudo R2 {m1.prsquared:.3f}')
# Rule of thumb: at least 10 purchases per parameter.
print(f'Purchases per parameter in M1: {samsung.y.sum() / len(m1.params):.0f} overall; the higher tier alone has {n_purchases_higher} purchases.')
print()

# Coefficients. Odds ratio = exp(coefficient).
coefficients = pd.DataFrame({'coef': m1.params, 'se': m1.bse, 'odds_ratio': np.exp(m1.params), 'p': m1.pvalues}).round(3)
print('M1 coefficients (week effects not shown):')
print(coefficients[~coefficients.index.str.startswith('C(week_label)')].to_string())
print()

# Gap between tiers, as predicted probabilities for the same shoppers and weeks.
HIGHER, CORE, PREMIUM = {'tier': 'Higher'}, {'tier': 'Core'}, {'tier': 'Premium'}
GAPS['M0 higher vs core'] = compare_scenarios(m0, samsung, HIGHER, CORE)
show(GAPS['M0 higher vs core'], 'M0 raw: core -> higher')
GAPS['M1 higher vs core'] = compare_scenarios(m1, samsung, HIGHER, CORE)
show(GAPS['M1 higher vs core'], 'M1 adjusted: core -> higher')
GAPS['M1 premium vs core'] = compare_scenarios(m1, samsung, PREMIUM, CORE)
show(GAPS['M1 premium vs core'], 'M1 adjusted: core -> premium')
print()

# Same model, clustered by product instead of user.
print('Same M1, standard errors clustered by product (48 products):')
m1_by_product = fit_logit(f'y ~ C(tier) + {CONTROLS}', samsung, 'product_id')
GAPS['M1 higher vs core, product clusters'] = compare_scenarios(m1_by_product, samsung, HIGHER, CORE)
show(GAPS['M1 higher vs core, product clusters'], 'M1 adjusted: core -> higher')
term = 'C(tier)[T.Higher]'
print(f'Higher coefficient {m1.params[term]:+.3f}: se {m1.bse[term]:.3f} by user (p = {m1.pvalues[term]:.3f}), se {m1_by_product.bse[term]:.3f} by product (p = {m1_by_product.pvalues[term]:.3f}).')
""")

md("""
**Result.** With controls, Samsung's higher tier converts at about three quarters of the core rate.
Clustered by user, the interval is clearly below 1. Clustered by product, it reaches 1. Notebook 05
adds a permutation test at product level.
""")

md("""
### Inside the higher tier

The tiers were set from prices only. When we look at purchases, the higher tier is not uniform. We
chose the split at 500 below after seeing the purchases, so it only describes the data. It is not
a tested hypothesis.
""")

code("""
# Four price bands: the higher tier is split at 500.
BANDS = ['below 450', '450 to 500', '500 to 700', '700 and above']
samsung = samsung.assign(band=pd.cut(samsung.typical_price, [0, 450, 500, 700, np.inf], right=False, labels=BANDS).astype(str))
print(samsung.groupby('band').agg(products=('product_id', 'nunique'), first_views=('y', 'size'),
                                  purchases=('y', 'sum'), rate=('y', 'mean')).loc[BANDS].round(4).to_string())

# M1 with bands instead of tiers. Reference: below 450.
band_term = "C(band, Treatment('below 450'))"
m_band = fit_logit(f'y ~ {band_term} + {CONTROLS}', samsung)
m_band_by_product = fit_logit(f'y ~ {band_term} + {CONTROLS}', samsung, 'product_id')
print()
for band in ['450 to 500', '500 to 700', '700 and above']:
    term = f"{band_term}[T.{band}]"
    gap = compare_scenarios(m_band_by_product, samsung, {'band': band}, {'band': 'below 450'})
    print(f"{band:<14} against below 450: odds ratio {np.exp(m_band.params[term]):.2f}, p = {m_band.pvalues[term]:.3f} by user, p = {m_band_by_product.pvalues[term]:.3f} by product; probability ratio {gap['ratio']:.2f} [{gap['ratio_lo']:.2f}, {gap['ratio_hi']:.2f}] (product clusters)")
    GAPS[f'band {band} vs below 450'] = gap
""")

md("""
**Result.** Products from 450 to 500 convert almost like core products. The clear drop is for
products from 500 to 700, which convert at less than half the core rate. So the "one quarter less"
of the higher tier is an average of "about the same" (450 to 500) and "less than half" (500 to
700). The 500 to 700 group has only 31 purchases, so its exact size is uncertain.

### Does comparing more products explain the gap?

A session buys at most about one washing machine. If shoppers of expensive machines view more
machines, each view has a lower chance of being the one bought, even if the shopper is just as
likely to buy something. We check this in two ways: sessions with only one washing machine, and a
comparison at session level (did the session buy any Samsung washing machine?).
""")

code("""
# Washing machines (any brand) viewed in each session.
washers_per_session = washers.groupby('session_id').product_id.nunique()
samsung = samsung.assign(n_washers_in_session=samsung.session_id.map(washers_per_session))
print('Washing machines viewed in the session, average by tier of the Samsung product viewed:')
print(samsung.groupby('tier').n_washers_in_session.mean().round(2).to_string())

# Check 1: sessions with exactly one washing machine.
single = samsung[samsung.n_washers_in_session == 1]
single_by_tier = single.groupby('tier').agg(first_views=('y', 'size'), purchases=('y', 'sum'), rate=('y', 'mean'))
print()
print('Sessions that viewed exactly one washing machine:')
print(single_by_tier.round(4).to_string())
single_ratio = single_by_tier.rate['Higher'] / single_by_tier.rate['Core']
raw_ratio = samsung[samsung.tier == 'Higher'].y.mean() / samsung[samsung.tier == 'Core'].y.mean()
print(f"Ratio higher/core: {single_ratio:.2f} (all sessions: {raw_ratio:.2f}).")

# Check 2: session level. Did the session buy any Samsung core or higher product?
# Sessions are labelled 'Core', 'Higher' or 'Core+Higher' by the tiers they viewed.
core_or_higher = samsung[samsung.tier.isin(['Core', 'Higher'])]
session_table = core_or_higher.groupby('session_id').agg(
    tiers=('tier', lambda tiers: '+'.join(sorted(set(tiers)))), bought=('y', 'max'), views=('y', 'size'))
by_session_type = session_table.groupby('tiers').agg(sessions=('bought', 'size'), bought_any=('bought', 'mean'),
                                                     samsung_products_viewed=('views', 'mean'))
print()
print('Session level (Samsung core and higher products only):')
print(by_session_type.round(4).to_string())
session_ratio = by_session_type.bought_any['Higher'] / by_session_type.bought_any['Core']
print(f"Ratio higher-only/core-only sessions: {session_ratio:.2f}.")

# Check 3: sessions that viewed both tiers.
both_tier_sessions = session_table.index[session_table.tiers == 'Core+Higher']
both = samsung[samsung.session_id.isin(both_tier_sessions) & samsung.tier.isin(['Core', 'Higher'])]
print()
print('Inside sessions that viewed both tiers (per view):')
print(both.groupby('tier').agg(first_views=('y', 'size'), purchases=('y', 'sum'), rate=('y', 'mean')).round(4).to_string())

GAPS['single product sessions ratio'] = {'ratio': float(single_ratio)}
GAPS['session level ratio'] = {'ratio': float(session_ratio)}
""")

md("""
**Result.** Part of the raw gap comes from this. Shoppers of higher-tier products compare more
machines. In sessions with one washing machine the ratio is about 0.87 instead of 0.67, and at
session level it is about 0.70. In sessions that viewed both tiers, the higher-tier product is not
bought less often per view. So a gap remains, but it is smaller than the raw number.
""")

md("""
## 2. Samsung against LG (M2)

LG is the only competitor with enough products and purchases in both tiers (notebook 03). The model
uses Samsung and LG first views in the core and higher tiers and lets the tier gap differ by brand.

If Samsung's drop from core to higher is clearly larger than LG's, Samsung has its own problem in
the higher tier. If not, the data shows no sign of a Samsung-specific weakness. LG's higher tier
has only 46 purchases, so "no difference" means the data cannot separate the two drops. It does not
prove they are equal.
""")

code("""
samsung_lg = washers[washers.brand.isin(['samsung', 'lg']) & washers.tier.isin(['Core', 'Higher'])]
print(samsung_lg.groupby(['brand', 'tier']).agg(first_views=('y', 'size'), purchases=('y', 'sum'), rate=('y', 'mean')).round(4).to_string())

# M2: tier, brand and their interaction.
# The interaction shows how much Samsung's change differs from LG's.
m2 = fit_logit(f'y ~ C(tier) * C(brand) + {CONTROLS}', samsung_lg)
interaction = 'C(tier)[T.Higher]:C(brand)[T.samsung]'
print()
m2_by_product = fit_logit(f'y ~ C(tier) * C(brand) + {CONTROLS}', samsung_lg, 'product_id')
m2_raw = fit_logit('y ~ C(tier) * C(brand)', samsung_lg)
print(f'Interaction (higher x Samsung), with controls: coefficient {m2.params[interaction]:+.3f}, p = {m2.pvalues[interaction]:.3f} by user, p = {m2_by_product.pvalues[interaction]:.3f} by product.')
print(f'Interaction (higher x Samsung), no controls:   coefficient {m2_raw.params[interaction]:+.3f}, p = {m2_raw.pvalues[interaction]:.3f} by user.')
print('A positive interaction means the Samsung drop is smaller than the LG drop.')

# Core-to-higher gap of each brand, as predicted probabilities.
gap_samsung = compare_scenarios(m2, samsung_lg, {'tier': 'Higher', 'brand': 'samsung'}, {'tier': 'Core', 'brand': 'samsung'})
show(gap_samsung, 'Samsung: core -> higher')
gap_lg = compare_scenarios(m2, samsung_lg, {'tier': 'Higher', 'brand': 'lg'}, {'tier': 'Core', 'brand': 'lg'})
show(gap_lg, 'LG: core -> higher')
GAPS['M2 samsung'] = gap_samsung
GAPS['M2 lg'] = gap_lg

# Difference between the two gaps.
# cells[(brand, tier)] = (predicted probability, gradient).
cells = {(brand, tier): average_prediction(m2, samsung_lg, tier=tier, brand=brand)
         for brand in ['samsung', 'lg'] for tier in ['Core', 'Higher']}

def prob(brand, tier): return cells[brand, tier][0]
def grad(brand, tier): return cells[brand, tier][1]

# (a) In points: (Samsung higher - Samsung core) - (LG higher - LG core).
gap_diff = (prob('samsung', 'Higher') - prob('samsung', 'Core')) - (prob('lg', 'Higher') - prob('lg', 'Core'))
gap_diff_grad = (grad('samsung', 'Higher') - grad('samsung', 'Core')) - (grad('lg', 'Higher') - grad('lg', 'Core'))
gap_diff_se = delta_se(m2, gap_diff_grad)

# (b) Samsung's higher/core ratio divided by LG's (1 = same relative drop), on the log scale.
log_ratio_of_ratios = np.log(gap_samsung['ratio'] / gap_lg['ratio'])
signs = [(('samsung', 'Higher'), 1), (('samsung', 'Core'), -1), (('lg', 'Higher'), -1), (('lg', 'Core'), 1)]
ror_grad = sum(sign * cells[key][1] / cells[key][0] for key, sign in signs)
ror_se = delta_se(m2, ror_grad)

print(f"Samsung gap minus LG gap: {gap_diff*100:+.2f} points [{(gap_diff-1.96*gap_diff_se)*100:+.2f}, {(gap_diff+1.96*gap_diff_se)*100:+.2f}]")
print(f"Samsung ratio divided by LG ratio: {np.exp(log_ratio_of_ratios):.2f} [{np.exp(log_ratio_of_ratios-1.96*ror_se):.2f}, {np.exp(log_ratio_of_ratios+1.96*ror_se):.2f}]  (1 means the same relative drop)")
GAPS['M2 gap difference'] = {
    'diff': gap_diff, 'diff_lo': gap_diff-1.96*gap_diff_se, 'diff_hi': gap_diff+1.96*gap_diff_se,
    'ratio_of_ratios': float(np.exp(log_ratio_of_ratios)),
    'ror_lo': float(np.exp(log_ratio_of_ratios-1.96*ror_se)), 'ror_hi': float(np.exp(log_ratio_of_ratios+1.96*ror_se)),
    'p_interaction': float(m2.pvalues[interaction])}
""")

code("""
# Chart: predicted purchase probability by tier. Error bars are 95% intervals.
fig, (ax_tiers, ax_brands) = plt.subplots(1, 2, figsize=(13, 4.8), layout='constrained')
BAR_WIDTH, BAR_STEP = .34, .36

# Left: Samsung by tier, M0 and M1.
tier_names = ['Core', 'Higher', 'Premium']
for j, (model, label, color) in enumerate([(m0, 'M0 raw', LIGHT), (m1, 'M1 adjusted', BLUE)]):
    estimates = [average_prediction(model, samsung, tier=tier) for tier in tier_names]
    ax_tiers.bar(np.arange(3) + (j - .5) * BAR_STEP, [p * 100 for p, _ in estimates], BAR_WIDTH, color=color, label=label,
                 yerr=[1.96 * delta_se(model, g) * 100 for _, g in estimates], capsize=4, ecolor='#42566B')
ax_tiers.set_xticks(range(3), tier_names)
ax_tiers.set_ylabel('Predicted purchase probability (%)')
ax_tiers.legend(frameon=False)
ax_tiers.set_title('Samsung by tier', loc='left', weight='bold')
ax_tiers.grid(axis='y', alpha=.6)
ax_tiers.set_axisbelow(True)

# Right: Samsung and LG, core and higher (M2).
for j, (brand, color) in enumerate([('samsung', BLUE), ('lg', GOLD)]):
    estimates = [cells[brand, tier] for tier in ['Core', 'Higher']]
    ax_brands.bar(np.arange(2) + (j - .5) * BAR_STEP, [p * 100 for p, _ in estimates], BAR_WIDTH, color=color,
                  label='Samsung' if brand == 'samsung' else 'LG',
                  yerr=[1.96 * delta_se(m2, g) * 100 for _, g in estimates], capsize=4, ecolor='#42566B')
ax_brands.set_xticks(range(2), ['Core', 'Higher'])
ax_brands.legend(frameon=False)
ax_brands.grid(axis='y', alpha=.6)
ax_brands.set_axisbelow(True)
ax_brands.set_title('Samsung and LG, same shoppers and weeks (M2)', loc='left', weight='bold')
savefig(fig, '10_tier_probabilities')
""", figure='10_tier_probabilities')

md("""
**Result.** Samsung's drop from core to higher is not larger than LG's. The estimates go the other
way (Samsung keeps about 76% of its core rate, LG about 60%), but the difference is not
significant. We find no evidence that the higher tier is a weak point specific to Samsung.
""")

md("""
## 3. No cut: price as a curve (M3)

This model uses all six brands. Instead of tiers it has a flexible curve in the log of the
product's typical price (natural cubic spline, 4 degrees of freedom), plus brand effects and the
same controls. If the tier result depended on where we cut, the curve would show it.
""")

code("""
# M3: curve in log price (cr = natural cubic spline), all six brands.
m3 = fit_logit(f"y ~ cr(log_typical_price, df=4, constraints='center') + C(brand) + {CONTROLS}", washers)
# Versions with a straight line in log price, easier to explain.
m3_linear = fit_logit(f'y ~ log_typical_price + C(brand) + {CONTROLS}', washers)
m3_samsung = fit_logit(f'y ~ log_typical_price + {CONTROLS}', samsung)

def odds_change_for_10pct(model):
    '''Change in the odds of purchase when the price is 10% higher.'''
    return np.exp(model.params['log_typical_price'] * np.log(1.1)) - 1

print(f'M3: {int(m3.nobs):,} rows, {int(washers.y.sum()):,} purchases, six brands.')
print(f"Linear version, all brands: coefficient on log price {m3_linear.params['log_typical_price']:+.3f} (se {m3_linear.bse['log_typical_price']:.3f}). A 10% higher price goes with {odds_change_for_10pct(m3_linear):+.1%} odds of purchase.")
print(f"Linear version, Samsung only: coefficient on log price {m3_samsung.params['log_typical_price']:+.3f} (se {m3_samsung.bse['log_typical_price']:.3f}). A 10% higher price goes with {odds_change_for_10pct(m3_samsung):+.1%} odds of purchase.")
print('Brand effects relative to Artel (log odds), same price and shopper history:')
print(pd.DataFrame({'coef': m3.params, 'se': m3.bse}).filter(like='C(brand)', axis=0).round(3).to_string())

# Chart: model curve for Samsung and LG, with the products as dots.
price_grid = np.exp(np.linspace(np.log(300), np.log(1000), 40))    # 40 prices from 300 to 1000
fig, ax = plt.subplots(figsize=(11, 5.2), layout='constrained')
reference = washers[washers.brand.isin(['samsung', 'lg'])]          # shoppers used for the predictions
for brand, color in [('samsung', BLUE), ('lg', GOLD)]:
    estimates = [average_prediction(m3, reference, log_typical_price=np.log(price), brand=brand) for price in price_grid]
    p = np.array([estimate[0] for estimate in estimates])
    p_se = np.array([delta_se(m3, estimate[1]) for estimate in estimates])
    ax.plot(price_grid, p * 100, color=color, lw=2.4, label=('Samsung' if brand == 'samsung' else 'LG') + ', model curve')
    ax.fill_between(price_grid, (p - 1.96 * p_se) * 100, (p + 1.96 * p_se) * 100, color=color, alpha=.15)

    # Purchase rate of each product with 300 or more first views.
    per_product = washers[washers.brand.eq(brand)].groupby('product_id').agg(
        price=('typical_price', 'first'), n=('y', 'size'), r=('y', 'mean'))
    per_product = per_product[per_product.n >= 300]
    ax.scatter(per_product.price, per_product.r * 100, s=per_product.n / 25, color=color, alpha=.45, edgecolor='white')
for cut in [450, 700]:
    ax.axvline(cut, color=RED, lw=1.3)
ax.set_xscale('log')
ax.set_xticks([300, 350, 400, 450, 500, 600, 700, 850, 1000])
ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax.set_xlabel('Typical product price (log scale)')
ax.set_ylabel('Purchase probability after first view (%)')
ax.legend(frameon=False)
ax.set_title('Purchase probability falls as price rises. Dots: products with 300 or more first views.', loc='left', weight='bold')
ax.grid(axis='y', alpha=.6)
savefig(fig, '11_price_curve')
""", figure='11_price_curve')

md("""
## 4. Price changes on the same product (M4)

Tiers compare different products, so a tier gap mixes price with everything else that differs
between cheap and expensive machines. Some products changed price during the two months. With one
effect per product, the model compares the same product at different prices (related to price
elasticity, Session 16).

Limits: price changes are not random (they can be promotions), prices moved only a few percent, and
products with no purchase drop out because their product effect cannot be estimated. Standard
errors are clustered by product. This is an association, not a causal price effect.
""")

code("""
def within_product_model(data, label):
    '''M4: logit with one effect per product, so only price changes of the same product count.'''
    # Products with no purchase are left out.
    purchases_per_product = data.groupby('product_id').y.sum()
    usable = data[data.product_id.isin(purchases_per_product[purchases_per_product >= 1].index)]
    result = fit_logit('y ~ log_event_price + C(product_id) + C(week_label)', usable, 'product_id')
    # How much the price moves around each product's mean (log scale).
    price_movement = (usable.log_event_price - usable.groupby('product_id').log_event_price.transform('mean')).std()
    print(f"{label:<16} {usable.product_id.nunique():>3} products, {len(usable):>7,} rows, price varies by {price_movement:.1%} around each product's mean: coefficient on log price {result.params['log_event_price']:+.2f} (se {result.bse['log_event_price']:.2f}, p = {result.pvalues['log_event_price']:.2f})")
    return result

m4_samsung = within_product_model(samsung, 'Samsung')
m4_samsung_lg = within_product_model(washers[washers.brand.isin(['samsung', 'lg'])], 'Samsung and LG')
m4_all = within_product_model(washers, 'All six brands')
""")

md("""
**Result.** For Samsung alone this model tells us nothing: prices moved too little and the interval
is very wide. With all six brands the coefficient is negative (the same machine sells less often at
a higher price), but this comes from the other brands, whose prices moved more. We do not use it to
say anything about Samsung's price sensitivity.
""")

md("""
## 5. Does the model predict later weeks?

We fit M1 on views before 11 November and test it on views from 11 November on. Week effects cannot
be used for weeks not yet seen, so the validation model keeps only the other controls. We compare
three models: no predictor, tier only, tier plus history. AUC measures ranking (0.5 is random).
Brier score and log loss measure how accurate the probabilities are (lower is better).
""")

code("""
# Fit on the earlier weeks, test on the later weeks.
SPLIT_DATE = pd.Timestamp('2019-11-11', tz='UTC')
train, test = samsung[samsung.t < SPLIT_DATE], samsung[samsung.t >= SPLIT_DATE]
print(f'Training: {len(train):,} rows, {int(train.y.sum())} purchases. Test: {len(test):,} rows, {int(test.y.sum())} purchases.')

specs = {'no predictor': 'y ~ 1',
         'tier only': 'y ~ C(tier)',
         'tier + time of day + history': f'y ~ C(tier) + {TIME_OF_DAY_CONTROLS} + {HISTORY_CONTROLS}'}
rows = []
for name, formula in specs.items():
    predicted = smf.logit(formula, train).fit(disp=0).predict(test)
    # With no predictor everyone gets the same probability, so AUC is 0.5.
    auc = roc_auc_score(test.y, predicted) if name != 'no predictor' else 0.5
    rows.append({'model': name, 'AUC': auc, 'Brier': brier_score_loss(test.y, predicted), 'log loss': log_loss(test.y, predicted),
                 'mean predicted': predicted.mean(), 'actual': test.y.mean()})
    if name.startswith('tier +'):
        predicted_full = predicted
validation = pd.DataFrame(rows)
print(validation.round(4).to_string(index=False))

# Calibration: ten groups by predicted probability, predicted against actual rate.
calibration = (test.assign(p=predicted_full, bin=pd.qcut(predicted_full, 10, duplicates='drop'))
               .groupby('bin', observed=True).agg(n=('y', 'size'), predicted=('p', 'mean'), actual=('y', 'mean')))
print()
print('Calibration on the test weeks (ten groups by predicted probability):')
print(calibration.round(4).to_string())

fig, ax = plt.subplots(figsize=(6.2, 5.6), layout='constrained')
top = calibration.predicted.max() * 100
ax.plot([0, top], [0, top], color='#9BA7B4', lw=1.2)    # perfect calibration
ax.scatter(calibration.predicted * 100, calibration.actual * 100, s=60, color=BLUE)
ax.set_xlabel('Predicted purchase probability (%)')
ax.set_ylabel('Actual purchase rate (%)')
ax.set_title('Calibration on later weeks', loc='left', weight='bold')
ax.grid(alpha=.5)
savefig(fig, '12_calibration')
""", figure='12_calibration')

md("""
## 6. Sensitivity of the Samsung gap

Each row refits M1 with one change and reports the adjusted gap between higher and core. No Samsung
row has the "unusual price" flag from notebook 02, so there is no check for it.
""")

code("""
M1_FORMULA = f'y ~ C(tier) + {CONTROLS}'

def sensitivity_check(data, label, outcome='y', cluster='user_id', formula=M1_FORMULA):
    '''Refit the model on `data` and return the higher against core gap as one row.'''
    data = data.assign(y=data[outcome].astype(int))
    result = fit_logit(formula, data, cluster)
    gap = compare_scenarios(result, data, {'tier': 'Higher'}, {'tier': 'Core'})
    return {'check': label, 'rows': len(data), 'purchases_higher': int(data[data.tier == 'Higher'].y.sum()),
            'core_%': gap['p_low'] * 100, 'higher_%': gap['p_high'] * 100,
            'diff_points': gap['diff'] * 100, 'lo': gap['diff_lo'] * 100, 'hi': gap['diff_hi'] * 100,
            'ratio': gap['ratio'], 'ratio_lo': gap['ratio_lo'], 'ratio_hi': gap['ratio_hi']}

# Samsung product with the most purchases.
top_product = samsung[samsung.bought].product_id.value_counts().index[0]
# Old rule: tier from the price of each view.
tier_from_event_price = np.select([samsung.price < 450, samsung.price < 700], ['Core', 'Higher'], 'Premium')
# M1 without the cart control (for the last check).
formula_without_cart = M1_FORMULA.replace('sess_prior_cart + ', '')

sensitivity = pd.DataFrame([
    sensitivity_check(samsung, 'Baseline M1'),
    sensitivity_check(samsung, 'No controls (M0)', formula='y ~ C(tier)'),
    sensitivity_check(samsung, 'Cluster by product', cluster='product_id'),
    sensitivity_check(samsung[samsung.product_id != top_product], f'Without top product {top_product}'),
    sensitivity_check(samsung[~samsung.spike_day], 'Without spike days 14 to 17 Nov'),
    sensitivity_check(samsung[~samsung.heavy_user], 'Without very active users'),
    sensitivity_check(samsung[~samsung.long_session], 'Without very long sessions'),
    sensitivity_check(samsung.assign(tier=tier_from_event_price), 'Tier from event price, not product'),
    sensitivity_check(samsung[samsung.ok_7d], 'Outcome: purchase within 7 days', outcome='buy_7d'),
    sensitivity_check(samsung, 'Outcome: add to cart', outcome='carted'),
    sensitivity_check(samsung[samsung.sess_prior_cart == 0], 'Only shoppers with empty cart so far', formula=formula_without_cart),
])
print(sensitivity.round(2).to_string(index=False))

# Save the results of this notebook.
def coef_and_se(model, name):
    return [float(model.params[name]), float(model.bse[name])]

results = {
    'gaps': {label: {key: float(value) for key, value in gap.items()} for label, gap in GAPS.items()},
    'validation': validation.to_dict('records'),
    'sensitivity': sensitivity.to_dict('records'),
    'within_product_logprice': {'samsung': coef_and_se(m4_samsung, 'log_event_price'),
                                'samsung_lg': coef_and_se(m4_samsung_lg, 'log_event_price'),
                                'all': coef_and_se(m4_all, 'log_event_price')},
    'price_slope_linear': {'all': coef_and_se(m3_linear, 'log_typical_price'),
                           'samsung': coef_and_se(m3_samsung, 'log_typical_price')}}
(ROOT / 'work' / 'model_results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
""")

if __name__ == "__main__":
    build("04_logit_models", "04 Logit models")
