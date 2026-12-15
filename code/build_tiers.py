"""Build 03_price_tiers.ipynb: price tiers and which competitors to compare with.

Run:  python build_tiers.py   (after build_cleaning.py)
Reads work/clean/first_views.parquet and products.parquet.
Writes work/clean/product_tiers.parquet and work/tier_rule.json.
"""
from nbbuild import md, code, build

md("""
# 03. Product tiers

**Course 30420 Marketing Analytics, Group 16**

Feedback on our first notebook: the ranges 300 to 500 and 500 to 700 looked arbitrary. Here we
replace them with tiers based on the data. We look at three things:

1. **Prices**: where are the gaps in Samsung's product prices? (k-means, Session 8)
2. **Browsing**: do shoppers browse products differently? (PCA then k-means, Sessions 10 and 8)
3. **Co-views**: which products are viewed in the same session? (co-view map, Session 10)

We do not use purchase or cart data to set the tiers. The tiers are fixed here and purchase rates
are studied in notebook 04, so we cannot pick the cut that gives the result we like.

A tier belongs to a product, based on its median first-view price over the two months. So a product
does not change tier when its price moves a little.
""")

code("""
import warnings
# Hide notices about future library versions only.
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)
# Avoids a scikit-learn notice on Windows.
os.environ['LOKY_MAX_CPU_COUNT'] = '4'

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import MDS
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from scipy import sparse

# Tables from notebook 02.
first_views = pd.read_parquet(CLEAN / 'first_views.parquet')
products = pd.read_parquet(CLEAN / 'products.parquet')

# One row per first view of a washing machine.
washer_views = first_views[first_views.product_category.eq('washing_machine')].copy()

# One row per washing machine. `price` is the median first-view price.
washers = products[products.product_category.eq('washing_machine')].set_index('product_id').copy()
washers['price'] = washers.fv_price_median
washers['logp'] = np.log(washers.price)

# Samsung products from cheapest to most expensive.
samsung_products = washers[washers.brand.eq('samsung')].sort_values('price')
print(f'Samsung washing machines: {len(samsung_products)} products, {int(samsung_products.first_views.sum()):,} first views.')
""")

md("""
## 1. Problems with the old ranges

The old ranges used the price of each event. This creates two problems.
""")

code("""
samsung_views = washer_views[washer_views.brand.eq('samsung')]

def old_band(price):
    '''Old ranges, from the price of each view.'''
    return np.select([price < 300, price < 500, price < 700],
                     ['below 300', '300 to 500', '500 to 700'], 'above 700')

samsung_views = samsung_views.assign(old=old_band(samsung_views.price))

# Problem 1: a product whose price crosses a cut is in two ranges.
bands_per_product = samsung_views.groupby('product_id').old.nunique()
moved_ids = bands_per_product[bands_per_product > 1].index
is_moved = samsung_views.product_id.isin(moved_ids)
moved_table = (samsung_views[is_moved].groupby(['product_id', 'old']).size().unstack(fill_value=0)
               .join(samsung_products[['price', 'first_views', 'bought']])
               .sort_values('first_views', ascending=False))
share_of_purchases = samsung_views[is_moved].bought.sum() / samsung_views.bought.sum()
print(f'{len(moved_ids)} Samsung products appear in more than one old range. They hold {is_moved.mean():.1%} of Samsung first views')
print(f'and {share_of_purchases:.1%} of Samsung purchases.')
print(moved_table.round(1).to_string())

# Problem 2: the 500 cut is in the middle of a group of products.
near_500 = samsung_products[(samsung_products.price > 480) & (samsung_products.price < 520)]
print()
print(f'The 500 cut also runs through a dense group: {len(near_500)} products have a typical price between 480 and 520,')
print(f'with {int(near_500.first_views.sum()):,} first views.')
""")

md("""
## 2. Prices

The chart shows each Samsung product at its typical price (log scale, bigger dots have more first
views). Gaps between products are possible boundaries. We run k-means on log price with 2 to 5
groups, with and without weighting by views, and see which boundaries come back most often.
""")

code("""
# Gap between each product and the one just below it.
gaps = pd.DataFrame({'below': samsung_products.price.shift().values, 'above': samsung_products.price.values},
                    index=samsung_products.index).dropna()
gaps['gap_pct'] = gaps.above / gaps.below - 1
largest_gaps = gaps.sort_values('gap_pct', ascending=False).head(8)
print('Largest relative gaps between neighbouring Samsung products:')
print(largest_gaps.round(3).to_string(index=False))


def kmeans_1d(product_table, k, weighted, seed=SEED):
    '''k-means on log price with k groups.

    We use log price so a 10% gap counts the same at 300 and at 900.
    weighted=True weights products by first views.

    Returns:
      labels      group of each product, 0 = cheapest
      breaks      for each boundary: (highest price below, lowest price above)
      silhouette  how well separated the groups are
    '''
    x = product_table.logp.values.reshape(-1, 1)
    weights = product_table.first_views.values if weighted else None
    km = KMeans(k, n_init=50, random_state=seed).fit(x, sample_weight=weights)

    # Renumber the groups from cheapest to most expensive.
    order = np.argsort(km.cluster_centers_.ravel())
    rank = np.empty(k, int)
    rank[order] = np.arange(k)
    labels = rank[km.labels_]

    prices = product_table.price.values
    breaks = [(prices[labels == i].max(), prices[labels == i + 1].min()) for i in range(k - 1)]
    return labels, breaks, silhouette_score(x, labels)


# 8 runs: k = 2 to 5, with and without weights.
rows = []
times_chosen = {}   # how many runs use each gap as a boundary
for weighted in [False, True]:
    for k in [2, 3, 4, 5]:
        labels, breaks, silhouette = kmeans_1d(samsung_products, k, weighted)
        rows.append({'weights': 'views' if weighted else 'none', 'k': k, 'silhouette': round(silhouette, 3),
                     'breaks (last below, first above)': '  '.join(f'{a:.0f}|{b:.0f}' for a, b in breaks),
                     'products': [int((labels == i).sum()) for i in range(k)],
                     'first_views': [int(samsung_products.first_views.values[labels == i].sum()) for i in range(k)]})
        for below, above in breaks:
            gap_key = (round(below), round(above))
            times_chosen[gap_key] = times_chosen.get(gap_key, 0) + 1
kmeans_table = pd.DataFrame(rows)
print()
print(kmeans_table.to_string(index=False))

print()
print('Times each gap is chosen as a boundary (out of 8 runs):')
for (below, above), n in sorted(times_chosen.items(), key=lambda item: -item[1]):
    print(f'  between {below} and {above}: {n}')
""")

code("""
# Bootstrap: would the boundaries move with a slightly different product list?
# Resample the products 1,000 times, refit k-means with 3 groups (no weights)
# and save the two boundaries. A boundary is the middle of its gap.
rng = np.random.default_rng(SEED)
lower_boundaries, upper_boundaries = [], []
for _ in range(1000):
    resample = samsung_products.iloc[rng.integers(0, len(samsung_products), len(samsung_products))]
    if resample.price.nunique() < 6:
        continue    # too few different prices for 3 groups
    _, breaks, _ = kmeans_1d(resample, 3, False, seed=0)
    lower_boundaries.append(np.sqrt(breaks[0][0] * breaks[0][1]))
    upper_boundaries.append(np.sqrt(breaks[1][0] * breaks[1][1]))
lower_boundaries, upper_boundaries = np.array(lower_boundaries), np.array(upper_boundaries)

# Share of resamples where the boundary is inside the gap we use.
lower_in_gap = np.mean((lower_boundaries > 437.5) & (lower_boundaries < 460.6))
upper_in_gap = np.mean((upper_boundaries > 656.3) & (upper_boundaries < 792.8))
print('Bootstrap of products, k = 3, boundary = middle of the gap:')
print(f'  lower boundary: median {np.median(lower_boundaries):.0f}, middle 80% of resamples {np.quantile(lower_boundaries,.1):.0f} to {np.quantile(lower_boundaries,.9):.0f}; inside 438 to 460 in {lower_in_gap:.0%} of resamples')
print(f'  upper boundary: median {np.median(upper_boundaries):.0f}, middle 80% of resamples {np.quantile(upper_boundaries,.1):.0f} to {np.quantile(upper_boundaries,.9):.0f}; inside 656 to 793 in {upper_in_gap:.0%} of resamples')
""")

code("""
# Tier rule: round numbers inside the two gaps (438 to 460 and 656 to 793).
LOW_CUT, HIGH_CUT = 450.0, 700.0
TIERS = ['Core', 'Higher', 'Premium']
TIER_COLORS = {'Core': BLUE, 'Higher': TEAL, 'Premium': GOLD}

def tier_of(price):
    '''Core below 450, Higher 450 to below 700, Premium 700 and above.'''
    names = np.select([price < LOW_CUT, price < HIGH_CUT], ['Core', 'Higher'], 'Premium')
    return pd.Categorical(names, TIERS, ordered=True)

washers['tier'] = tier_of(washers.price)
samsung_products = washers[washers.brand.eq('samsung')].sort_values('price')

# Chart: Samsung products by price, with old cuts and new boundaries.
fig, ax = plt.subplots(figsize=(12, 4.6), layout='constrained')
# Random vertical position, only so the dots do not overlap.
jitter = np.random.default_rng(1).uniform(-.25, .25, len(samsung_products))
ax.scatter(samsung_products.price, jitter, s=20 + samsung_products.first_views / 12,
           c=samsung_products.tier.map(TIER_COLORS), alpha=.75, edgecolor='white')
for cut in [LOW_CUT, HIGH_CUT]:
    ax.axvline(cut, color=RED, lw=1.6)
for cut in [300, 500]:
    ax.axvline(cut, color='#9BA7B4', lw=1.2, ls='--')
ax.set_xscale('log')
ax.set_xticks([300, 350, 400, 450, 500, 600, 700, 800, 1000, 1400])
ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax.set_yticks([])
ax.set_ylim(-.6, .6)
ax.set_xlabel('Typical first-view price of the product (log scale)')
ax.set_title('Samsung products by typical price. Red: new boundaries (450, 700). Grey dashed: old cuts (300, 500).',
             loc='left', weight='bold')
for name, x in [('Core', 360), ('Higher', 550), ('Premium', 1000)]:
    ax.text(x, .5, name, color=TIER_COLORS[name], weight='bold', ha='center')
savefig(fig, '07_price_ladder')

print()
print(samsung_products.groupby('tier', observed=True).agg(
    products=('price', 'size'), price_min=('price', 'min'), price_max=('price', 'max'),
    first_views=('first_views', 'sum'), low_traffic_products=('low_traffic', 'sum')).round(0).to_string())
""", figure='07_price_ladder')

md("""
**Result.** The two boundaries chosen most often are the gap from 656 to 793 (5 of 8 runs) and the
gap from 438 to 460 (4 of 8 runs). No Samsung product has a typical price inside these gaps, so any
cut placed there gives the same groups. We use 450 and 700.

The upper boundary is clear: it is the second largest gap (21%). The lower boundary is weaker. The
438 to 460 gap is 5%, about the same as the gaps at 490 to 515 and 515 to 540. The silhouette
scores are similar for all numbers of groups, and the bootstrap puts the boundary in this gap in
72% of resamples. So 450 is a reasonable choice, but not the only possible one. This is why notebook
05 repeats the main result for every split from 350 to 650.

The group above 700 is small. We keep it separate because its prices are much higher than the rest.
""")

md("""
## 3. Browsing: PCA and k-means

The data has no product specifications, but it shows how shoppers browse each product. For every
Samsung and LG washing machine with at least 30 first views we compute the features below. None of
them uses purchases or carts. They are only used to describe products, not to set the tier rule.

| Feature | Meaning |
|---|---|
| `log_price` | Typical price |
| `price_move` | Price range over the two months, as a share of the typical price |
| `log_views` | Number of first views |
| `repeat_views` | Average views of the product inside a session |
| `returning` | Share of first views by users who saw the product in an earlier session |
| `spike_share` | Share of first views on the spike days (14 to 17 November) |
| `others_price` | Average log price of the other washing machines viewed by the same users |
| `compare_share` | Share of viewers who looked at 2 or more washing machines |
| `cross_brand` | Share of sessions that also view another brand's washing machine |
| `cheap_brand` | Share of sessions that also view Artel, Beko, Indesit or Midea |
| `other_category` | Share of viewers who also viewed another product category |
| `entry_share` | Share of first views where the product is the first washing machine of the session |
""")

code("""
# Log typical price of the product, for every view.
washer_views['lp'] = washer_views.product_id.map(washers.logp)

# User level: the other washing machines the same user viewed.
# One row per user and product. 'sum' and 'size' are per user.
user_products = washer_views.drop_duplicates(['user_id', 'product_id'])[['user_id', 'product_id', 'lp']]
user_totals = user_products.groupby('user_id').lp.agg(['sum', 'size'])
user_products = user_products.join(user_totals, on='user_id')
# Average log price of the user's other washing machines.
n_others = (user_products['size'] - 1).clip(lower=1)
user_products['others_lp'] = np.where(user_products['size'] > 1,
                                      (user_products['sum'] - user_products.lp) / n_others, np.nan)
user_products['compares'] = user_products['size'] > 1

# Session level: brands in the same session.
brands_in_session = washer_views.groupby('session_id').brand.agg(lambda brands: frozenset(brands))
CHEAP_BRANDS = {'artel', 'beko', 'indesit', 'midea'}
washer_views['n_brands'] = washer_views.session_id.map(brands_in_session.map(len))
washer_views['has_cheap'] = washer_views.session_id.map(
    brands_in_session.map(lambda brands: len(brands & CHEAP_BRANDS) > 0))

# Did the user also view another category?
categories_per_user = first_views.groupby('user_id').product_category.nunique()
washer_views['other_cat'] = washer_views.user_id.map(categories_per_user) > 1

# One row per product, one column per feature.
by_product = washer_views.groupby('product_id')
features = pd.DataFrame({
    'log_price': washers.logp,
    'price_move': washers.price_range_pct,
    'log_views': np.log(washers.first_views),
    'repeat_views': by_product.views_of_product_in_session.mean(),
    'returning': by_product.user_viewed_product_before.mean(),
    'spike_share': by_product.spike_day.mean(),
    'others_price': user_products.groupby('product_id').others_lp.mean(),
    'compare_share': user_products.groupby('product_id').compares.mean(),
    'cross_brand': washer_views.assign(x=washer_views.n_brands > 1).groupby('product_id').x.mean(),
    'cheap_brand': by_product.has_cheap.mean(),
    'other_category': washer_views.drop_duplicates(['user_id', 'product_id']).groupby('product_id').other_cat.mean(),
    'entry_share': by_product.sess_first_in_category.mean(),
})

# Samsung and LG products with at least 30 first views.
is_usable = washers.brand.isin(['samsung', 'lg']) & ~washers.low_traffic
features = features[is_usable].dropna()
feature_brands = washers.loc[features.index].brand
print(f'{len(features)} products enter the analysis ({(feature_brands=="samsung").sum()} Samsung, {(feature_brands=="lg").sum()} LG).')
print(features.describe().T[['mean', 'std', 'min', 'max']].round(3).to_string())
print()
print('Correlation of each feature with log price:')
print(features.corr().log_price.drop('log_price').round(2).sort_values().to_string())
""")

code("""
# PCA on the browsing features. Price is left out, to see if browsing alone gives price tiers.
behavior_columns = [c for c in features.columns if c != 'log_price']
standardized = StandardScaler().fit_transform(features[behavior_columns])
pca = PCA().fit(standardized)

# Keep components with eigenvalue above 1.
n_keep = int((pca.explained_variance_ > 1).sum())
print('PCA on the 11 behavior features (price itself left out).')
print('Share of variance by component:', np.round(pca.explained_variance_ratio_[:6], 3), f'-> {n_keep} components have eigenvalue above 1')

component_names = [f'PC{i+1}' for i in range(n_keep)]
loadings = pd.DataFrame(pca.components_[:n_keep].T, index=behavior_columns, columns=component_names)
print(loadings.round(2).to_string())
scores = pd.DataFrame(pca.transform(standardized)[:, :n_keep], index=features.index, columns=component_names)
print()
print('Correlation of each component with log price (price was not an input):')
print(scores.corrwith(features.log_price).round(2).to_string())

# k-means on the scores. Do the browsing groups match the price tiers?
# ARI: 1 = same groups, 0 = no better than chance.
feature_tiers = washers.loc[features.index].tier
rows = []
for k in [2, 3, 4]:
    km = KMeans(k, n_init=50, random_state=SEED).fit(scores.values)
    rows.append({'k': k, 'silhouette': round(silhouette_score(scores.values, km.labels_), 3),
                 'ARI vs price tiers': round(adjusted_rand_score(feature_tiers.astype(str), km.labels_), 3)})
    if k == 3:
        behavior_cluster = km.labels_    # used below and saved
print()
print('k-means on the behavior components:')
print(pd.DataFrame(rows).to_string(index=False))

crosstab = pd.crosstab(feature_tiers, pd.Series(behavior_cluster, index=features.index, name='behavior cluster'))
print()
print('Price tier against behavior cluster (k = 3):')
print(crosstab.to_string())
print()
print('Cluster profiles (median typical price, median first views):')
print(washers.loc[features.index].assign(cluster=behavior_cluster).groupby('cluster').agg(
    products=('price', 'size'), median_price=('price', 'median'), median_views=('first_views', 'median')).round(0).to_string())

# Chart: scree plot (left), products on the first two components (right).
fig, (ax_scree, ax_map) = plt.subplots(1, 2, figsize=(13, 5.2), layout='constrained')
ax_scree.bar(range(1, len(pca.explained_variance_) + 1), pca.explained_variance_, color=LIGHT)
ax_scree.axhline(1, color=RED, lw=1.2)
ax_scree.set_xlabel('Component')
ax_scree.set_ylabel('Eigenvalue')
ax_scree.set_title('Scree plot (behavior features)', loc='left', weight='bold')

feature_products = washers.loc[features.index]
for name in TIERS:
    for brand, marker in [('samsung', 'o'), ('lg', '^')]:
        ids = feature_products[(feature_products.tier == name) & (feature_products.brand == brand)].index
        ax_map.scatter(scores.loc[ids, 'PC1'], scores.loc[ids, 'PC2'], c=TIER_COLORS[name], marker=marker, s=60,
                       alpha=.8, edgecolor='white', label=f'{name}, {brand.title() if brand != "lg" else "LG"}')
ax_map.set_xlabel('PC1')
ax_map.set_ylabel('PC2')
ax_map.legend(frameon=False, fontsize=9, ncol=3, loc='upper center', bbox_to_anchor=(.5, -.14))
ax_map.set_title('Products on the first two behavior components, colored by price tier', loc='left', weight='bold')
savefig(fig, '08_behavior_pca')
""", figure='08_behavior_pca')

md("""
**Result.** Browsing does not give the same groups as price. The first component is about
popularity: a few products with many views against many products with few views. Its correlation
with price is about -0.5, and the browsing clusters match the price tiers only weakly (ARI about
0.2 to 0.3).

So browsing does not give a better boundary than price, and we keep price as the tier rule. One
useful fact: most of the popular products are in the core tier, so the core tier is both cheaper
and more visible. For this reason notebook 04 controls for what the shopper did before the view,
and checks the result without the top product.
""")

md("""
## 4. Co-views: which products are viewed together?

If two products are often viewed in the same session, shoppers see them as alternatives. For every
pair of Samsung and LG washing machines we count the sessions that view both. We turn the counts
into distances and draw a two-dimensional map (multidimensional scaling, as in the perceptual maps
of Session 10).

We also ask: if we cut the products in two groups by price, which cut separates the fewest co-viewed
pairs? For each cut we compute the normalized cut: co-views across the cut, divided by the total
co-views of each side. A low value means shoppers rarely compare across that price.
""")

code("""
# Sessions by products table: 1 if the session viewed the product.
product_ids = list(features.index)
views_subset = washer_views[washer_views.product_id.isin(product_ids)]
session_codes, session_ids = pd.factorize(views_subset.session_id)
product_codes = pd.Categorical(views_subset.product_id, product_ids).codes
session_by_product = sparse.csr_matrix((np.ones(len(views_subset)), (session_codes, product_codes)),
                                       shape=(len(session_ids), len(product_ids)))

# coviews[i, j] = sessions that viewed both product i and product j.
coviews = (session_by_product.T @ session_by_product).toarray()
sessions_per_product = np.diag(coviews).copy()    # sessions of each product
np.fill_diagonal(coviews, 0)
# Cosine similarity: co-views relative to the popularity of the two products.
cosine = coviews / np.sqrt(np.outer(sessions_per_product, sessions_per_product))

tier_arr = washers.loc[product_ids].tier.astype(str).values
brand_arr = washers.loc[product_ids].brand.values
price_arr = washers.loc[product_ids].price.values

# Share of co-views inside the same tier, against tier labels shuffled at random.
same_tier = tier_arr[:, None] == tier_arr[None, :]
same_tier_share = coviews[same_tier].sum() / coviews.sum()
rng = np.random.default_rng(SEED)
shuffled_shares = []
for _ in range(2000):
    shuffled = rng.permutation(tier_arr)
    shuffled_shares.append(coviews[shuffled[:, None] == shuffled[None, :]].sum() / coviews.sum())
print(f'Share of co-viewed pairs inside the same price tier: {same_tier_share:.1%}. With shuffled tier labels: {np.mean(shuffled_shares):.1%} on average, never above {np.max(shuffled_shares):.1%} in 2,000 shuffles.')


def ncut_curve(mask):
    '''Normalized cut for every cut of the products in `mask`, sorted by price.

    Value = co-views across the cut / all co-views of the cheap side
            + co-views across the cut / all co-views of the expensive side.
    At least 3 products stay on each side.
    '''
    idx = np.where(mask)[0]
    idx = idx[np.argsort(price_arr[idx])]
    sub = coviews[np.ix_(idx, idx)]
    prices = price_arr[idx]
    out = []
    for j in range(3, len(idx) - 2):
        if prices[j] == prices[j - 1]:
            continue    # same price, no cut
        across = sub[:j, j:].sum()
        total_low, total_high = sub[:j, :].sum(), sub[j:, :].sum()
        if total_low > 0 and total_high > 0:
            cut_price = np.sqrt(prices[j - 1] * prices[j])    # middle of the gap
            out.append((cut_price, across / total_low + across / total_high, prices[j - 1], prices[j]))
    return pd.DataFrame(out, columns=['cut_price', 'ncut', 'below', 'above'])

ncut_samsung = ncut_curve(brand_arr == 'samsung')
ncut_all = ncut_curve(np.ones(len(product_ids), bool))
print()
print('Samsung only, five lowest normalized cuts:')
print(ncut_samsung.nsmallest(5, 'ncut').round(3).to_string(index=False))
print()
print('Samsung and LG, five lowest normalized cuts:')
print(ncut_all.nsmallest(5, 'ncut').round(3).to_string(index=False))
""")

code("""
# Co-view map. Distance = 1 - cosine similarity.
distance = 1 - cosine
np.fill_diagonal(distance, 0)
xy = MDS(n_components=2, dissimilarity='precomputed', random_state=SEED, n_init=8).fit_transform(distance)

fig, (ax_map, ax_cut) = plt.subplots(1, 2, figsize=(13.5, 5.4), layout='constrained')
for name in TIERS:
    for brand, marker in [('samsung', 'o'), ('lg', '^')]:
        sel = (tier_arr == name) & (brand_arr == brand)
        ax_map.scatter(xy[sel, 0], xy[sel, 1], c=TIER_COLORS[name], marker=marker,
                       s=25 + sessions_per_product[sel] / 25, alpha=.8, edgecolor='white',
                       label=f'{name}, {"LG" if brand == "lg" else "Samsung"}')
ax_map.set_xticks([])
ax_map.set_yticks([])
ax_map.legend(frameon=False, fontsize=9, ncol=3, loc='upper center', bbox_to_anchor=(.5, -.03))
ax_map.set_title('Co-view map: close products are viewed in the same sessions', loc='left', weight='bold')

ax_cut.plot(ncut_samsung.cut_price, ncut_samsung.ncut, marker='o', ms=4, color=BLUE, label='Samsung only')
ax_cut.plot(ncut_all.cut_price, ncut_all.ncut, marker='o', ms=3, color=LIGHT, label='Samsung and LG')
for cut in [LOW_CUT, HIGH_CUT]:
    ax_cut.axvline(cut, color=RED, lw=1.4)
ax_cut.set_xscale('log')
ax_cut.set_xticks([300, 350, 400, 450, 500, 600, 700, 900])
ax_cut.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax_cut.set_xlabel('Price at which the ladder is cut')
ax_cut.set_ylabel('Normalized cut (lower: fewer comparisons across)')
ax_cut.legend(frameon=False)
ax_cut.set_title('Where do shoppers stop comparing across price?', loc='left', weight='bold')
savefig(fig, '09_coview_map')

# Price difference between co-viewed products (each pair once, log scale).
pair_i, pair_j = np.triu_indices(len(product_ids), 1)
log_price_diff = np.abs(np.log(price_arr[pair_i] / price_arr[pair_j]))
print()
print(f'Median price difference inside a pair: {np.exp(np.median(log_price_diff)) - 1:.0%} over all possible pairs,')
# Median weighted by co-views.
order = np.argsort(log_price_diff)
cumulative_share = np.cumsum(coviews[pair_i, pair_j][order]) / coviews[pair_i, pair_j].sum()
weighted_median = log_price_diff[order][np.searchsorted(cumulative_share, .5)]
print(f'{np.exp(weighted_median) - 1:.0%} when pairs are weighted by how often they are co-viewed.')
""", figure='09_coview_map')

md("""
**Result.** Shoppers compare products with similar prices: 62% of co-viewed pairs are in the same
tier, against 35% with random tier labels. But there is no clear break at 450. The normalized cut
is lowest in the 438 to 460 gap, but only by a little (0.713 against 0.717 to 0.720 for the cuts
nearby). Co-viewed products differ by about 20% in price, much more than the width of that gap.

Two limits. Any split by price would beat random labels, so the 62% does not point to 450
specifically. And the normalized cut prefers splits with similar volume on both sides. So the
co-views agree with the 450 boundary, but they do not prove it.
""")

md("""
## 5. Which competitors can we compare with?

A competitor is a useful benchmark for a tier only if it has enough products, views and purchases
in that tier. The second table shows which brands Samsung shoppers view in the same session.
""")

code("""
# Products, views and purchases by brand and tier.
washer_views['tier'] = tier_of(washer_views.product_id.map(washers.price))
brand_tier = washer_views.groupby(['brand', 'tier'], observed=False).agg(
    products=('product_id', 'nunique'), first_views=('bought', 'size'), purchases=('bought', 'sum')).unstack('tier')
brand_tier.columns = [f'{measure} {tier}' for measure, tier in brand_tier.columns]
print('Products, first views and purchases by brand and tier (tier cuts 450 and 700 applied to every brand):')
print(brand_tier.astype(int).to_string())

# Other brands viewed in Samsung sessions.
# A session is labelled by the highest Samsung tier it viewed.
is_samsung = washer_views.brand.eq('samsung')
highest_samsung_tier = washer_views[is_samsung].groupby('session_id').tier.agg(lambda tiers: tiers.max())
OTHER_BRANDS = ['lg', 'beko', 'indesit', 'midea', 'artel']
rows = {}
for name in TIERS:
    session_ids_in_tier = highest_samsung_tier.index[highest_samsung_tier == name]
    views_in_sessions = washer_views[washer_views.session_id.isin(session_ids_in_tier)]
    rows[name] = {brand: views_in_sessions[views_in_sessions.brand.eq(brand)].session_id.nunique() / len(session_ids_in_tier)
                  for brand in OTHER_BRANDS}
    rows[name]['sessions'] = len(session_ids_in_tier)
co_brand = pd.DataFrame(rows).T
print()
print('Share of Samsung-viewing sessions that also view each brand (by highest Samsung tier seen in the session):')
print(co_brand.assign(sessions=co_brand.sessions.astype(int)).round(3).to_string())

# Price of the other-brand products viewed in those sessions.
in_samsung_session = washer_views.session_id.isin(highest_samsung_tier.index)
other_brand_views = (washer_views[in_samsung_session & washer_views.brand.ne('samsung')]
                     .assign(s_tier=lambda z: z.session_id.map(highest_samsung_tier)))
print()
print('Median price of other-brand washing machines viewed in those sessions:')
print(other_brand_views.groupby(['s_tier', 'brand'], observed=True).price.median().unstack().round(0).to_string())
""")

md("""
**Result.** Only LG can be a benchmark by tier. Artel, Indesit and Midea have no product above 450,
and Beko has two with three purchases. LG is also the brand Samsung shoppers compare with most (20%
of core sessions, 30% of higher, 39% of premium). When Samsung shoppers view the four cheaper
brands, they view products around 200, far below Samsung's prices.

So we use LG as the benchmark for the core and higher tiers. The four cheaper brands are used only
in the model with continuous price. Premium has 11 purchases for Samsung and 11 for LG, too few for
a model, so we only describe it.

## 6. Final tiers

| Tier | Rule (typical product price) | Samsung products | First views | Purchases |
|---|---|---|---|---|
| Core | below 450 | 22 | 23,331 | 736 |
| Higher | 450 to below 700 | 20 | 7,709 | 163 |
| Premium | 700 and above | 6 | 1,644 | 11 |

With the old ranges the higher group had 50 purchases. Now it has 163, because the boundary no
longer cuts through the products priced 460 to 500.
""")

code("""
# Save the tier of every washing machine (read by notebooks 04 and 05).
washers['behavior_cluster'] = pd.Series(behavior_cluster, index=features.index).reindex(washers.index)
SAVED_COLUMNS = ['brand', 'price', 'tier', 'low_traffic', 'first_views', 'behavior_cluster']
washers[SAVED_COLUMNS].reset_index().to_parquet(CLEAN / 'product_tiers.parquet', index=False)

# Save the rule and the numbers behind it.
samsung_core = samsung_products[samsung_products.tier == 'Core']
samsung_higher = samsung_products[samsung_products.tier == 'Higher']
samsung_premium = samsung_products[samsung_products.tier == 'Premium']
rule = {'unit': 'product', 'price_used': 'median first-view price over 1 Oct to 30 Nov 2019',
        'cuts': [LOW_CUT, HIGH_CUT], 'tiers': TIERS,
        'empty_gaps_samsung': [[float(samsung_core.price.max()), float(samsung_higher.price.min())],
                               [float(samsung_higher.price.max()), float(samsung_premium.price.min())]],
        'bootstrap_lower_in_gap': float(lower_in_gap), 'bootstrap_upper_in_gap': float(upper_in_gap),
        'coview_same_tier_share': float(same_tier_share),
        'coview_same_tier_shuffled_mean': float(np.mean(shuffled_shares))}
(ROOT / 'work' / 'tier_rule.json').write_text(json.dumps(rule, indent=2), encoding='utf-8')
print(json.dumps(rule, indent=2))
print()
print(washers[washers.brand.isin(['samsung', 'lg'])].groupby(['brand', 'tier'], observed=True).agg(
    products=('price', 'size'), first_views=('first_views', 'sum'), purchases=('bought', 'sum')).to_string())
""")

if __name__ == "__main__":
    build("03_price_tiers", "03 Product tiers")
