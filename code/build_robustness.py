"""Build 05_robustness.ipynb: does the result depend on the cut? Plus decision numbers.

Run:  python build_robustness.py   (after the other three build scripts)
Reads work/clean/first_views.parquet and product_tiers.parquet.
Writes work/cut_grid.csv and work/decision_results.json.
"""
from nbbuild import md, code, build, MODEL_SETUP

md("""
# 05. Robustness of the ranges and decision numbers

**Course 30420 Marketing Analytics, Group 16**

Notebook 03 chose the boundaries (450 and 700) from prices and browsing only. Notebook 04 found
that Samsung's higher tier converts less than its core tier. Here we answer the question behind the
professor's feedback: would the conclusion change with another cut?

Checks:

1. Every split from 350 to 650, with different upper limits, two ways of assigning tiers, with and without controls. One chart shows all the results.
2. A permutation test: tiers assigned to products at random.
3. Dropping each Samsung product in turn.

Section 4 gives the numbers for the decision: volume, how long a test would take, and when the
higher tier would be the better place to test. Section 5 compares Samsung and LG on the same
measures.
""")

md("""
## Setup: control variables and model functions

The next cell is the same in notebooks 04 and 05. It defines the control variables and four
functions: fit a logit, predict a scenario, get its standard error, and compare two scenarios.
""")

code(MODEL_SETUP)

code("""
from scipy.stats import norm

# Tables from notebooks 02 and 03.
first_views = pd.read_parquet(CLEAN / 'first_views.parquet')
product_tiers = pd.read_parquet(CLEAN / 'product_tiers.parquet').set_index('product_id')

# One row per first view of a Samsung washing machine.
is_samsung_washer = first_views.product_category.eq('washing_machine') & first_views.brand.eq('samsung')
samsung = add_model_columns(first_views[is_samsung_washer])
samsung['typical_price'] = samsung.product_id.map(product_tiers.price)   # median price of the product

# User codes for clustering. row_number lets a subset of rows find its codes.
USER_CODES = pd.factorize(samsung.user_id)[0]
samsung['row_number'] = np.arange(len(samsung))


def higher_vs_core(data, adjusted):
    '''Compare the higher group with the core group.

    data needs a column `is_higher` (1 = higher, 0 = core).
    adjusted=True adds the controls of model M1.

    Returns the core probability, the higher probability, their ratio
    (higher / core) and the 95% interval of the ratio (clustered by user).
    '''
    formula = 'y ~ is_higher' + (' + ' + CONTROLS if adjusted else '')
    result = fit_logit(formula, data, groups=USER_CODES[data.row_number.values])
    gap = compare_scenarios(result, data, {'is_higher': 1}, {'is_higher': 0})
    return gap['p_low'], gap['p_high'], gap['ratio'], gap['ratio_lo'], gap['ratio_hi']


print(f'{len(samsung):,} Samsung first views, {samsung.product_id.nunique()} products, {int(samsung.y.sum())} purchases.')
""")

md("""
## 1. Every reasonable cut

- **Split**: 350 to 650 in steps of 10 (31 values).
- **Upper limit**: products above 700 left out, above 800 left out, or no limit.
- **Assignment**: by the product's typical price (our rule), or by the price of each event with a floor at 300 (the old rule).
- **Controls**: none, or all the M1 controls.

This gives 372 versions of the same comparison. We call a version thin when one side has fewer than
30 purchases or fewer than 3 products. Splits close to each other often give the same two groups
(no product is priced between them), so the number of distinct comparisons is smaller. It is
printed below. All versions use the same data, so they show how much the result depends on the cut.
They are not independent confirmations.
""")

code("""
# 2 assignments x 3 upper limits x 31 splits x 2 (controls or not) = 372 versions.
# `lo` and `hi` are the 95% interval of the ratio.
rows = []
for assignment in ['product', 'event']:
    # 'product': typical price of the product (our rule).
    # 'event':   price at each view, with a floor at 300 (old rule).
    price = samsung.typical_price if assignment == 'product' else samsung.price

    for upper in [700, 800, np.inf]:
        in_range = price < upper
        if assignment == 'event':
            in_range = in_range & (price >= 300)
        base = samsung[in_range]
        base_price = price.loc[base.index]

        for split in range(350, 651, 10):
            data = base.assign(is_higher=(base_price >= split).astype(int))
            higher, core = data[data.is_higher == 1], data[data.is_higher == 0]
            buys_high, buys_low = int(higher.y.sum()), int(core.y.sum())
            products_high, products_low = higher.product_id.nunique(), core.product_id.nunique()
            # Thin: too few purchases or products on one side.
            thin = min(buys_high, buys_low) < 30 or min(products_high, products_low) < 3

            for adjusted in [False, True]:
                p_low, p_high, ratio, lo, hi = higher_vs_core(data, adjusted)
                rows.append({'by': assignment, 'upper': upper, 'split': split, 'adjusted': adjusted,
                             'views_low': len(core), 'views_high': len(higher),
                             'buys_low': buys_low, 'buys_high': buys_high,
                             'products_low': products_low, 'products_high': products_high,
                             'p_low': p_low, 'p_high': p_high, 'ratio': ratio, 'lo': lo, 'hi': hi, 'thin': thin})
grid = pd.DataFrame(rows)
grid.to_csv(ROOT / 'work' / 'cut_grid.csv', index=False)

# Summary.
usable = grid[~grid.thin]
# Two versions are the same if they have the same views and purchases on each side.
distinct = usable.drop_duplicates(['by', 'upper', 'adjusted', 'views_low', 'views_high', 'buys_low', 'buys_high'])
print(f'{len(grid)} versions, {len(usable)} with enough data on both sides, {len(distinct)} of them distinct.')
print(f'Distinct versions only: ratio below 1 in {(distinct.ratio < 1).mean():.0%}, whole interval below 1 in {(distinct.hi < 1).mean():.0%} (intervals clustered by user).')
print(f'Ratio higher/core below 1 (higher tier converts less): {(usable.ratio < 1).mean():.0%} of versions.')
print(f'Whole 95% interval below 1: {(usable.hi < 1).mean():.0%} of versions.')
print(f'Ratio: median {usable.ratio.median():.2f}, from {usable.ratio.min():.2f} to {usable.ratio.max():.2f}.')
print()
print('By group of versions (median ratio, range, share with interval below 1):')
by_group = usable.groupby(['by', 'adjusted']).agg(
    versions=('ratio', 'size'), median=('ratio', 'median'), lowest=('ratio', 'min'), highest=('ratio', 'max'),
    interval_below_1=('hi', lambda upper_ends: (upper_ends < 1).mean()))
print(by_group.round(2).to_string())
print()

# Our rule (product price, above 700 left out, with controls), for every split.
our_rule = grid[(grid.by == 'product') & (grid.upper == 700) & grid.adjusted]
print('Our rule (product price, above 700 left out, with controls), by split:')
SHOWN = ['split', 'products_low', 'products_high', 'buys_low', 'buys_high', 'p_low', 'p_high', 'ratio', 'lo', 'hi']
print(our_rule[SHOWN].assign(p_low=lambda z: z.p_low * 100, p_high=lambda z: z.p_high * 100).round(2).to_string(index=False))
""")

code("""
fig, (ax_split, ax_all) = plt.subplots(1, 2, figsize=(14, 5.4), layout='constrained')

# Left: ratio for every split, our rule, with and without controls.
ax_split.fill_between(our_rule.split, our_rule.lo, our_rule.hi, color=LIGHT, alpha=.6)
ax_split.plot(our_rule.split, our_rule.ratio, color=BLUE, lw=2.4, marker='o', ms=4, label='With controls')
our_rule_raw = grid[(grid.by == 'product') & (grid.upper == 700) & ~grid.adjusted]
ax_split.plot(our_rule_raw.split, our_rule_raw.ratio, color=GOLD, lw=1.8, ls='--', label='No controls')
ax_split.axhline(1, color='#42566B', lw=1)     # 1 = same conversion
ax_split.axvline(450, color=RED, lw=1.4)
ax_split.text(453, 1.02, 'chosen', color=RED, fontsize=9)
ax_split.set_xlabel('Split between core and higher (typical product price)')
ax_split.set_ylabel('Purchase probability, higher divided by core')
ax_split.set_ylim(.1, 1.2)
ax_split.legend(frameon=False, loc='lower left')
ax_split.set_title('Higher converts less at every split; size varies', loc='left', weight='bold')
ax_split.grid(axis='y', alpha=.6)

# Right: all 372 versions sorted by result.
ordered = grid.sort_values('ratio').reset_index(drop=True)
x = np.arange(len(ordered))
colors = np.where(ordered.thin, '#C9D3DC', np.where(ordered.adjusted, BLUE, GOLD))
ax_all.vlines(x, ordered.lo, ordered.hi, color=colors, lw=.8, alpha=.7)
ax_all.scatter(x, ordered.ratio, s=6, color=colors, zorder=3)
chosen = ordered[(ordered.by == 'product') & (ordered.upper == 700) & ordered.adjusted & (ordered.split == 450)]
ax_all.scatter(chosen.index, chosen.ratio, s=120, facecolor='none', edgecolor=RED, lw=2, zorder=4, label='Chosen rule')
ax_all.axhline(1, color='#42566B', lw=1)
ax_all.set_ylim(.2, 1.3)
ax_all.set_xlabel('372 versions, sorted by result')
ax_all.set_ylabel('Higher divided by core, 95% interval')
# Empty points, only for the legend.
ax_all.scatter([], [], s=20, color=BLUE, label='With controls')
ax_all.scatter([], [], s=20, color=GOLD, label='No controls')
ax_all.scatter([], [], s=20, color='#C9D3DC', label='Thin data')
ax_all.legend(frameon=False, loc='upper left', fontsize=9)
ax_all.set_title('All versions at once', loc='left', weight='bold')
ax_all.grid(axis='y', alpha=.6)
savefig(fig, '13_cut_robustness')
""", figure='13_cut_robustness')

md("""
**Result.** The direction never changes: in every usable version the higher group converts less.
The size does change. With a split between 440 and 480 the ratio is about 0.75. From 490 up it
falls to about 0.45, because the products priced 460 to 490 convert almost like core products and
the real drop is for products above 500. For splits below about 430 the interval reaches or comes
close to 1. So the result is better described as conversion falling when price rises, not as one
fixed gap.

## 2. Permutation test at product level

A tier belongs to a product, and there are only 42 products in the two tiers. So we ask: if
"higher" were a random set of 20 products, how often would we see a gap this large? We shuffle
which 20 products are called "higher" and recompute (a) the raw ratio of purchase rates, 5,000
times, and (b) the coefficient of the M1 model, 500 times. P-values are two-sided.
""")

code("""
# Core and higher tiers only.
two_tiers = samsung[samsung.typical_price < 700]
# One row per product: n = first views, b = purchases.
per_product = two_tiers.groupby('product_id').agg(n=('y', 'size'), b=('y', 'sum'), price=('typical_price', 'first'))
is_higher_product = (per_product.price >= 450).values

def raw_ratio(higher_mask):
    '''Purchase rate of the products marked as higher, divided by the rate of the others.'''
    rate_higher = per_product.b[higher_mask].sum() / per_product.n[higher_mask].sum()
    rate_core = per_product.b[~higher_mask].sum() / per_product.n[~higher_mask].sum()
    return rate_higher / rate_core

# (a) Raw ratio, 5,000 shuffles.
observed_ratio = raw_ratio(is_higher_product)
rng = np.random.default_rng(SEED)
shuffled_ratios = np.array([raw_ratio(rng.permutation(is_higher_product)) for _ in range(5000)])
print(f'Observed raw ratio (higher/core): {observed_ratio:.2f}.')
print(f'Random tiers: median {np.median(shuffled_ratios):.2f}, middle 95% from {np.quantile(shuffled_ratios, .025):.2f} to {np.quantile(shuffled_ratios, .975):.2f}.')
# Two-sided p-value: share of shuffles at least as far from 1 as the observed ratio (log scale).
# The +1 counts the observed result too, so p is never exactly 0.
n_as_extreme = np.sum(np.abs(np.log(shuffled_ratios)) >= abs(np.log(observed_ratio)))
p_raw = (n_as_extreme + 1) / (len(shuffled_ratios) + 1)
print(f'Raw ratio: two-sided permutation p = {p_raw:.3f}.')

# (b) Coefficient of the M1 model, 500 shuffles (each one refits the logit).
def adjusted_coefficient(higher_products):
    '''Coefficient of "higher" in M1 when these products are the higher group.'''
    data = two_tiers.assign(is_higher=two_tiers.product_id.isin(higher_products).astype(int))
    return smf.logit('y ~ is_higher + ' + CONTROLS, data).fit(disp=0, maxiter=200).params['is_higher']

observed_coef = adjusted_coefficient(per_product.index[is_higher_product])
shuffled_coefs = np.array([adjusted_coefficient(per_product.index[rng.permutation(is_higher_product)]) for _ in range(500)])
p_adj = (np.sum(np.abs(shuffled_coefs) >= abs(observed_coef)) + 1) / (len(shuffled_coefs) + 1)
print(f'Adjusted coefficient: observed {observed_coef:+.3f}; random tiers middle 95% from {np.quantile(shuffled_coefs, .025):+.3f} to {np.quantile(shuffled_coefs, .975):+.3f}; two-sided permutation p = {p_adj:.3f}.')
print('Random tiers vary a lot because a few products have most of the views.')
""")

md("""
## 3. Dropping one product at a time

The result should not depend on one product. We remove each of the 42 core and higher products in
turn and refit the model with controls.
""")

code("""
base = two_tiers.assign(is_higher=(two_tiers.typical_price >= 450).astype(int))
_, _, full_ratio, full_lo, full_hi = higher_vs_core(base, True)

# 42 fits, each without one product.
rows = []
for product_id in per_product.index:
    without_product = base[base.product_id != product_id]
    _, _, ratio, lo, hi = higher_vs_core(without_product, True)
    rows.append((product_id, per_product.price[product_id], int(per_product.n[product_id]), ratio, lo, hi))
leave_one_out = pd.DataFrame(rows, columns=['product', 'price', 'first_views', 'ratio', 'lo', 'hi']).sort_values('ratio')

print(f'All products: ratio {full_ratio:.2f} [{full_lo:.2f}, {full_hi:.2f}].')
print(f'Leaving one out: ratio from {leave_one_out.ratio.min():.2f} to {leave_one_out.ratio.max():.2f}; upper end of the interval never above {leave_one_out.hi.max():.2f}.')
print('The three products that matter most in each direction:')
print(pd.concat([leave_one_out.head(3), leave_one_out.tail(3)]).round(2).to_string(index=False))
""")

md("""
## 4. Decision numbers

The models show where conversion is lower. They do not show where a test would pay off. Three
things matter for this choice, and we can read them from the data without assuming margins or
uplifts:

1. **Volume**: first views and purchases in each tier.
2. **Time to test**: how many first views an A/B test needs to detect a given relative uplift, and how many weeks of traffic that is. The data is a sample of the store's sessions, so the weeks are not real calendar time. What matters is the ratio between tiers.
3. **Value**: revenue per first view, to compare the same relative uplift across tiers.
""")

code("""
# Volume, funnel and value by tier.
samsung['tier'] = samsung.product_id.map(product_tiers.tier.astype(str))
weeks_observed = (samsung.t.max() - samsung.t.min()).total_seconds() / (7 * 86400)

def average_price_when_bought(prices):
    '''Average price of the views that ended in a purchase.'''
    return prices[samsung.loc[prices.index, 'y'] == 1].mean()

by_tier = samsung.groupby('tier').agg(
    products=('product_id', 'nunique'), first_views=('y', 'size'), users=('user_id', 'nunique'),
    purchases=('y', 'sum'), rate=('y', 'mean'), cart_rate=('carted', 'mean'),
    avg_price_bought=('price', average_price_when_bought))
by_tier['buy_given_cart'] = samsung[samsung.carted].groupby('tier').y.mean()
by_tier['views_per_week'] = by_tier.first_views / weeks_observed
# Revenue = sum of the prices of the views that ended in a purchase.
by_tier['revenue'] = samsung[samsung.y == 1].groupby('tier').price.sum()
by_tier['revenue_per_view'] = by_tier.revenue / by_tier.first_views
by_tier['share_of_views'] = by_tier.first_views / by_tier.first_views.sum()
by_tier['share_of_revenue'] = by_tier.revenue / by_tier.revenue.sum()
by_tier = by_tier.loc[['Core', 'Higher', 'Premium']]
SHOWN = ['products', 'first_views', 'share_of_views', 'purchases', 'rate', 'cart_rate', 'buy_given_cart',
         'avg_price_bought', 'revenue_per_view', 'share_of_revenue']
print(by_tier[SHOWN].round(3).to_string())
print()
print('"cart_rate" is the share of first views followed by add to cart; "buy_given_cart" is the purchase rate among those.')


# Size of an A/B test.
def views_per_arm(rate, uplift, alpha=.05, power=.8):
    '''First views needed in each arm of an A/B test to detect a relative uplift.

    Standard formula for two proportions (two-sided test).
    rate: current purchase rate. uplift: relative change (0.20 = +20%).
    '''
    new_rate = rate * (1 + uplift)
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return z ** 2 * (rate * (1 - rate) + new_rate * (1 - new_rate)) / (new_rate - rate) ** 2

rows = []
for uplift in [.10, .15, .20, .30]:
    row = {'relative uplift to detect': f'{uplift:.0%}'}
    for tier in ['Core', 'Higher']:
        n = views_per_arm(by_tier.rate[tier], uplift)
        row[f'{tier}: views per arm'] = round(n)
        # Two arms, each with half of the tier's weekly traffic.
        row[f'{tier}: weeks of this traffic'] = round(2 * n / by_tier.views_per_week[tier], 1)
    row['higher needs x times longer'] = round(row['Higher: weeks of this traffic'] / row['Core: weeks of this traffic'], 1)
    rows.append(row)
test_sizes = pd.DataFrame(rows)
print()
print('A/B test size (two-sided 5% test, 80% power), half of the tier traffic in each arm:')
print(test_sizes.to_string(index=False))

# Value: when would the higher tier be the better place to test?
revenue_ratio = by_tier.revenue_per_view['Higher'] / by_tier.revenue_per_view['Core']
volume_ratio = by_tier.first_views['Core'] / by_tier.first_views['Higher']
break_even = volume_ratio / revenue_ratio
print()
print(f"Revenue per first view: core {by_tier.revenue_per_view['Core']:.2f}, higher {by_tier.revenue_per_view['Higher']:.2f} (store currency). Ratio higher/core: {revenue_ratio:.2f}.")
print(f'Core has {volume_ratio:.1f} times the first views of higher.')
print(f'With the same relative uplift in both tiers, a core test would move about {break_even:.1f} times the revenue of a higher-tier test.')
print(f'So the higher tier is the better target only if its uplift (or its margin rate) is more than about {break_even:.1f} times that of core.')
print('This comparison rests on assumptions. The data does not show which uplift is possible, and shoppers switching between tiers are ignored.')
print('Weekly traffic includes the spike days (14 to 17 November). A real test would randomise users, not views; the difference is small here.')

# Save the results of this notebook.
results = {
    'tier_table': by_tier.reset_index().to_dict('records'),
    'power': test_sizes.to_dict('records'),
    'core_to_higher_views': float(volume_ratio),
    'revenue_per_view_ratio': float(revenue_ratio),
    'break_even_multiple': float(break_even),
    'grid': {'versions': int(len(grid)), 'usable': int(len(usable)),
             'share_ratio_below_1': float((usable.ratio < 1).mean()),
             'share_interval_below_1': float((usable.hi < 1).mean()),
             'ratio_median': float(usable.ratio.median()),
             'ratio_min': float(usable.ratio.min()), 'ratio_max': float(usable.ratio.max())},
    'permutation': {'observed_raw_ratio': float(observed_ratio), 'p_raw_two_sided': float(p_raw),
                    'observed_adj_coef': float(observed_coef), 'p_adj_two_sided': float(p_adj)},
    'distinct_versions': int(len(distinct)),
    'leave_one_out': {'min': float(leave_one_out.ratio.min()), 'max': float(leave_one_out.ratio.max()),
                      'max_upper': float(leave_one_out.hi.max())}}
(ROOT / 'work' / 'decision_results.json').write_text(json.dumps(results, indent=2, default=str), encoding='utf-8')
""")

md("""
## 5. Samsung and LG: where to look next

Here we compare the same funnel and browsing measures for Samsung and LG, with the same price
tiers. These numbers only describe the data. They do not show that a brand caused the differences.
LG has only 46 purchases in the higher tier, so its numbers are noisy. `buy_given_cart` is the
purchase rate among views with a cart event. The purchase does not always come after the cart event.
""")

code("""
# Samsung and LG with the same price tiers.
brand_washers = first_views[
    first_views.product_category.eq('washing_machine') & first_views.brand.isin(['samsung', 'lg'])
].copy()
brand_washers['tier'] = brand_washers.product_id.map(product_tiers.tier.astype(str))
washers_per_session = first_views[first_views.product_category.eq('washing_machine')].groupby('session_id').product_id.nunique()
brand_washers['machines_per_session'] = brand_washers.session_id.map(washers_per_session)

funnel = brand_washers.groupby(['brand', 'tier']).agg(
    products=('product_id', 'nunique'), views=('bought', 'size'), purchases=('bought', 'sum'),
    conversion=('bought', 'mean'), add_to_cart=('carted', 'mean'),
    machines_per_session=('machines_per_session', 'mean'))
funnel['buy_given_cart'] = brand_washers[brand_washers.carted].groupby(['brand', 'tier']).bought.mean()
focus = funnel.loc[(slice(None), ['Core', 'Higher']), :]
print(focus.round(3).to_string())
print('Higher/core conversion ratio:')
conversion = funnel.conversion.unstack()
print((conversion['Higher'] / conversion['Core']).round(2).to_string())

# The 500 to 700 band by brand.
price = brand_washers.product_id.map(product_tiers.price)
upper = brand_washers[price.between(500, 700, inclusive='left')]
print('\\n500 to 700 band:')
print(upper.groupby('brand').agg(products=('product_id', 'nunique'), views=('bought', 'size'),
                                 purchases=('bought', 'sum'), conversion=('bought', 'mean')).round(3).to_string())
""")

md("""
Three things to look at in the table:

1. The funnel rates by brand: is the drop from core to higher larger for Samsung?
2. The products from 500 to 700 by brand, keeping in mind the small number of purchases.
3. How many machines shoppers view, by brand and tier, before working on a comparison feature.

These are benchmarks and ideas for tests, not measured effects. The data does not show how much an
intervention would gain.

**AI use.** We used generative AI to help write the code and to edit the look of the charts and
notebooks. The ideas behind the analysis (the question, the price tiers, the models and the checks)
are ours and come from the professor's suggestions.
""")

if __name__ == "__main__":
    build("05_robustness", "05 Robustness and decision")
