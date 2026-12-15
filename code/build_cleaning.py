"""Build 02_data_cleaning.ipynb: check and clean the data, make the analysis tables.

Run:  python build_cleaning.py
Reads the raw CSV. Writes work/clean/*.parquet and work/cleaning_log.json,
which notebooks 03 to 05 read.
"""
from nbbuild import md, code, build

md("""
# 02. Data cleaning and analysis tables

**Course 30420 Marketing Analytics, Group 16**

This notebook cleans the raw behavior file and builds the tables used by notebooks 03 to 05.
The raw CSV is not changed. Each rule prints how many rows it affects, and the counts are saved
in `work/cleaning_log.json`.

- **Drop** rules remove rows we cannot use (exact duplicates, sessions shared by two users).
- **Flag** rules keep the rows and add a true/false column, so we can run results with and without them.
""")

code("""
raw = pd.read_csv(SOURCE)

# Every rule is stored in LOG and saved at the end.
LOG = []

def log(rule, action, rows_affected, rows_left, note=''):
    '''Store one cleaning rule and print it.'''
    LOG.append({'rule': rule, 'action': action, 'rows_affected': int(rows_affected),
                'rows_left': int(rows_left), 'note': note})
    print(f'{rule:<46} {action:<5} affected {int(rows_affected):>8,}   left {int(rows_left):>8,}  {note}')

# Stop if the columns are not the expected ones.
EXPECTED_COLUMNS = ['event_time', 'event_type', 'user_id', 'session_id',
                    'product_id', 'product_category', 'brand', 'price']
assert list(raw.columns) == EXPECTED_COLUMNS, raw.columns

log('raw file', 'load', 0, len(raw))
print(raw.dtypes.to_string())
""")

md("""
## 1. Basic checks

Missing values, exact duplicates, time format, price above zero, known event types, and one brand
and one category per product.
""")

code("""
# Missing values (there are none).
has_missing = raw[EXPECTED_COLUMNS].isna().any(axis=1)
log('missing value in any column', 'check', has_missing.sum(), len(raw))

# Exact duplicates: keep the first copy.
is_duplicate = raw.duplicated()
events = raw[~is_duplicate].copy()
log('exact duplicate rows', 'drop', is_duplicate.sum(), len(events),
    'same time, type, user, session, product, price')

# Unreadable times, and prices that are missing or not above zero.
events['event_time'] = pd.to_datetime(events.event_time, utc=True, errors='coerce')
is_unusable = events.event_time.isna() | ~np.isfinite(events.price) | events.price.le(0)
events = events[~is_unusable]
log('unreadable time or price not above zero', 'drop', is_unusable.sum(), len(events))

# Event types other than view, cart and purchase.
is_unknown_type = ~events.event_type.isin(['view', 'cart', 'purchase'])
events = events[~is_unknown_type]
log('unknown event type', 'drop', is_unknown_type.sum(), len(events))

# One brand and one category per product (check only).
labels_per_product = events.groupby('product_id').agg(brands=('brand', 'nunique'),
                                                      categories=('product_category', 'nunique'))
n_inconsistent = ((labels_per_product.brands > 1) | (labels_per_product.categories > 1)).sum()
log('products with more than one brand or category', 'check', n_inconsistent, len(events))

# Text columns: lower case, no spaces at the ends.
for column in ['brand', 'product_category', 'event_type']:
    assert events[column].eq(events[column].str.strip().str.lower()).all(), column
print('Text columns are already lower case with no stray spaces.')
print('Window:', events.event_time.min(), 'to', events.event_time.max())

# Which event types were duplicated?
print('Duplicate rows by event type:', raw[is_duplicate].event_type.value_counts().to_dict())
""")

md("""
## 2. Sessions and users

- A session should belong to one user. Sessions with two users are dropped.
- Very long sessions probably mean the session code was reused. They are flagged, not dropped.
- Very active users may be bots or resellers. They are flagged, not dropped.
""")

code("""
# Sessions shared by two users: drop.
users_per_session = events.groupby('session_id').user_id.nunique()
shared_session_ids = users_per_session[users_per_session > 1].index
in_shared_session = events.session_id.isin(shared_session_ids)
events = events[~in_shared_session].copy()
log('sessions with more than one user', 'drop', in_shared_session.sum(), len(events),
    f'{(users_per_session > 1).sum()} sessions')

# Very long sessions: flag.
sessions = events.groupby('session_id').agg(user_id=('user_id', 'first'), start=('event_time', 'min'),
                                            end=('event_time', 'max'), events=('event_time', 'size'))
sessions['hours'] = (sessions.end - sessions.start).dt.total_seconds() / 3600
print('Session length in hours, quantiles:', sessions.hours.quantile([.5, .9, .99, .999, 1]).round(2).to_dict())

LONG_HOURS = 6.0
long_session_ids = sessions.index[sessions.hours > LONG_HOURS]
events['long_session'] = events.session_id.isin(long_session_ids)
log(f'sessions longer than {LONG_HOURS:.0f} hours', 'flag', events.long_session.sum(), len(events),
    f'{len(long_session_ids)} sessions; limit is close to the 99.9th percentile')

# Very active users: flag.
# "Heavy" = top 0.1% by number of events or by number of products viewed.
user_activity = events.groupby('user_id').agg(events=('event_time', 'size'), products=('product_id', 'nunique'),
                                              sessions=('session_id', 'nunique'))
print('Events per user, quantiles:', user_activity.events.quantile([.5, .9, .99, .999, 1]).to_dict())
print('Distinct products per user, quantiles:', user_activity['products'].quantile([.5, .9, .99, .999, 1]).to_dict())

too_many_events = user_activity.events > user_activity.events.quantile(.999)
too_many_products = user_activity['products'] > user_activity['products'].quantile(.999)
heavy_user_ids = user_activity.index[too_many_events | too_many_products]
events['heavy_user'] = events.user_id.isin(heavy_user_ids)
log('users above the 99.9th percentile of activity', 'flag', events.heavy_user.sum(), len(events),
    f'{len(heavy_user_ids)} users')
""")

md("""
## 3. Order of events

Our outcome is: after the first view of a product in a session, does the same user buy that product
later in the same session? So the order of events matters. Here we count the cases where the order
is not clear.
""")

code("""
# One user looking at one product in one session.
VIEW_KEY = ['user_id', 'session_id', 'product_id']

# First and last time of each event type, per user, session and product.
times = events.groupby(VIEW_KEY + ['event_type']).event_time.agg(['min', 'max']).unstack('event_type')
first_view = times[('min', 'view')]
last_purchase = times[('max', 'purchase')]
first_cart = times[('min', 'cart')]
has_purchase = last_purchase.notna()

event_order = {
    'purchase triples (user, session, product)': int(has_purchase.sum()),
    'purchase with no view in the session': int((has_purchase & first_view.isna()).sum()),
    'purchase at the same second as the first view': int((has_purchase & (last_purchase == first_view)).sum()),
    'purchase before the first view': int((has_purchase & (last_purchase < first_view)).sum()),
    'purchase with no cart event': int((has_purchase & first_cart.isna()).sum()),
    'cart with no view in the session': int((first_cart.notna() & first_view.isna()).sum()),
}
for description, count in event_order.items():
    print(f'{description:<50} {count:>7,}')
print()
print('Rule: a purchase counts only if it comes after the first view of that product in that session.')
print('The cart step is not required, because many purchases have no cart event.')
""")

md("""
## 4. Prices

Each event has the listed price at that moment. We check how much a product's price moves and flag
prices far from the product's usual price (possible errors).
""")

code("""
events['date'] = events.event_time.dt.date

# Prices far from the product's median price: flag.
product_median_price = events.groupby('product_id').price.median().rename('product_median_price')
events = events.join(product_median_price, on='product_id')
events['price_ratio'] = events.price / events.product_median_price
print('Event price divided by the product median price, quantiles:')
print(events.price_ratio.quantile([0, .001, .01, .5, .99, .999, 1]).round(3).to_string())

is_far = (events.price_ratio < 0.75) | (events.price_ratio > 1.25)
events['price_far_from_usual'] = is_far
log('price more than 25% away from product median', 'flag', is_far.sum(), len(events),
    f'{events[is_far].product_id.nunique()} products')

# How often does a product have more than one price on the same day?
product_day_prices = (events.groupby(['product_id', 'date']).price
                      .agg(['min', 'median', 'max', 'nunique', 'size']).reset_index())
share_multi_price = (product_day_prices['nunique'] > 1).mean()
print(f"Product-days with more than one price: {share_multi_price:.1%} of {len(product_day_prices):,}")

# Prices per product over the two months.
product_prices = events.groupby(['product_id', 'brand', 'product_category']).agg(
    events=('price', 'size'), price_min=('price', 'min'), price_median=('price', 'median'),
    price_max=('price', 'max'), n_prices=('price', 'nunique'),
    first_seen=('event_time', 'min'), last_seen=('event_time', 'max')).reset_index()
# (max - min) / median. 0.02 means the price moved by 2%.
product_prices['price_range_pct'] = ((product_prices.price_max - product_prices.price_min)
                                     / product_prices.price_median)

washer_prices = product_prices[product_prices.product_category.eq('washing_machine')]
print()
print('Washing machines, price movement inside a product (max minus min, as a share of the median):')
print(washer_prices.groupby('brand').price_range_pct.describe()[['count', '50%', '75%', 'max']].round(3).to_string())
""")

md("""
## 5. Time coverage

Daily counts show the partial weeks at the start and end, and traffic spikes. Shoppers on spike
days may be different, and views near the end of the data have less time to turn into a purchase.
""")

code("""
# Views, carts and purchases per day for washing machines.
washer_events = events[events.product_category.eq('washing_machine')]
daily = washer_events.groupby(['date', 'event_type']).size().unstack(fill_value=0)
daily['purchase_per_view'] = daily.purchase / daily.view

# Spike day: more than twice the views of the median day.
median_views = daily.view.median()
spike_days = [day for day in daily.index[daily.view > 2 * median_views]]
print(f'Median washing-machine views per day: {median_views:,.0f}. '
      f'Days above twice the median: {[str(day) for day in spike_days]}')

# Chart: views per day (top), purchases per 100 views (bottom).
fig, (ax_views, ax_rate) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, layout='constrained')
ax_views.bar(daily.index, daily.view, color=LIGHT)
ax_views.set_ylabel('Views per day')
for day in spike_days:
    ax_views.bar(day, daily.view[day], color=GOLD)
ax_rate.plot(daily.index, daily.purchase_per_view * 100, color=BLUE, lw=2)
ax_rate.set_ylabel('Purchases per 100 views')
ax_views.grid(axis='y', alpha=.6)
ax_rate.grid(axis='y', alpha=.6)
fig.suptitle('Washing machines: daily traffic and purchase ratio (gold: more than twice the median day)',
             x=.02, ha='left', weight='bold')
savefig(fig, '06_daily_traffic')

# Flag the spike days. Add the calendar week (Monday to Sunday).
events['spike_day'] = events.date.isin(spike_days)
events['week'] = events.event_time.dt.tz_localize(None).dt.to_period('W-SUN').dt.start_time
days_per_week = events.groupby('week').date.nunique()
print('Days observed per calendar week:', {str(week.date()): int(n) for week, n in days_per_week.items()})
""", figure='06_daily_traffic')

md("""
## 6. Analysis table: one row per first view

One row is the first view of one product by one user in one session. Later views of the same
product in the session do not add rows.

Outcomes (all must come after the first view):

- `bought`: the same user buys the same product in the same session.
- `carted`: the same user adds the same product to the cart in the same session.
- `buy_7d`: the same user buys the same product within 7 days, in any session. Only valid for views at least 7 days before the end of the data (`ok_7d`).

The features use only what happened before the first view.
""")

code("""
# Step 1: one row per first view.
events = events.sort_values(['event_time']).reset_index(drop=True)
views = events[events.event_type.eq('view')]

# Earliest view of each user, session and product. Its time is `t`.
KEPT_COLUMNS = VIEW_KEY + ['event_time', 'price', 'brand', 'product_category', 'product_median_price',
                           'long_session', 'heavy_user', 'spike_day', 'week', 'price_far_from_usual']
first_views = (views.sort_values('event_time')
               .drop_duplicates(VIEW_KEY, keep='first')[KEPT_COLUMNS]
               .rename(columns={'event_time': 't'}))

# Total views of the product in the session.
views_per_triple = views.groupby(VIEW_KEY).size().rename('views_of_product_in_session')
first_views = first_views.join(views_per_triple, on=VIEW_KEY)

# Step 2: outcomes in the same session.
purchases = events[events.event_type.eq('purchase')]
carts = events[events.event_type.eq('cart')]
last_purchase_time = purchases.groupby(VIEW_KEY).event_time.max().rename('t_buy')
last_cart_time = carts.groupby(VIEW_KEY).event_time.max().rename('t_cart')
first_views = first_views.join(last_purchase_time, on=VIEW_KEY).join(last_cart_time, on=VIEW_KEY)

# Count the outcome only if it is later than the first view.
first_views['bought'] = first_views.t_buy.gt(first_views.t)
first_views['carted'] = first_views.t_cart.gt(first_views.t)

# Step 3: purchase within 7 days, in any session.
# Views in the last 7 days cannot be followed for 7 days.
window_end = events.event_time.max()
first_views['ok_7d'] = first_views.t.le(window_end - pd.Timedelta(days=7))

# Next purchase of the same product by the same user, at most 7 days later.
purchase_times = (purchases[['user_id', 'product_id', 'event_time']]
                  .rename(columns={'event_time': 't_next_buy'}).sort_values('t_next_buy'))
first_views = pd.merge_asof(first_views.sort_values('t'), purchase_times,
                            left_on='t', right_on='t_next_buy', by=['user_id', 'product_id'],
                            direction='forward', allow_exact_matches=False, tolerance=pd.Timedelta(days=7))
first_views['buy_7d'] = first_views.t_next_buy.notna()
""")

code("""
# Step 4: what happened earlier in the session (all categories).
SESSION_PRODUCT = ['session_id', 'product_id']
first_views = first_views.sort_values(['session_id', 't'])

# Products viewed in the session before this one.
view_rank = first_views.groupby('session_id').t.rank(method='min').astype(int)
first_views['sess_prior_products'] = view_rank - 1

# Brands viewed in the session before this view.
# tb = first time the brand is seen in the session.
brand_first_seen = first_views.groupby(['session_id', 'brand']).t.min().rename('tb').reset_index()
view_brand_pairs = first_views[['session_id', 'product_id', 't']].merge(brand_first_seen, on='session_id')
brands_before = (view_brand_pairs[view_brand_pairs.tb < view_brand_pairs.t]
                 .groupby(SESSION_PRODUCT).size().rename('sess_prior_brands'))
first_views = first_views.join(brands_before, on=SESSION_PRODUCT)

# Is this the first product of its category in the session?
# tc = first time the category is seen in the session.
category_first_seen = (first_views.groupby(['session_id', 'product_category']).t.min()
                       .rename('tc').reset_index())
view_category_pairs = (first_views[['session_id', 'product_id', 't', 'product_category']]
                       .merge(category_first_seen, on=['session_id', 'product_category']))
is_first = view_category_pairs.tc == view_category_pairs.t
first_in_category = view_category_pairs[is_first].set_index(SESSION_PRODUCT).index
first_views['sess_first_in_category'] = first_views.set_index(SESSION_PRODUCT).index.isin(first_in_category)

# No earlier brand means zero.
first_views['sess_prior_brands'] = first_views.sess_prior_brands.fillna(0).astype(int)

# Minutes from the start of the session to this view.
session_start = events.groupby('session_id').event_time.min().rename('sess_start')
first_views = first_views.join(session_start, on='session_id')
first_views['sess_minutes_before'] = (first_views.t - first_views.sess_start).dt.total_seconds() / 60

# Was something already in the cart in this session?
session_first_cart = carts.groupby('session_id').event_time.min().rename('sess_first_cart')
first_views = first_views.join(session_first_cart, on='session_id')
first_views['sess_prior_cart'] = first_views.sess_first_cart.lt(first_views.t)
""")

code("""
# Step 5: what the user did before this session.
# Number of earlier sessions (0 for the first one).
session_starts = (events.groupby(['user_id', 'session_id']).event_time.min()
                  .rename('start').reset_index().sort_values('start'))
session_starts['user_prior_sessions'] = session_starts.groupby('user_id').cumcount()
first_views = first_views.merge(session_starts[['session_id', 'user_prior_sessions']], on='session_id', how='left')

# Purchases (any product) by the user before this view.
purchase_counts = purchase_times.rename(columns={'t_next_buy': 'tp'})[['user_id', 'tp']].sort_values('tp')
purchase_counts['user_prior_purchases'] = purchase_counts.groupby('user_id').cumcount() + 1
first_views = pd.merge_asof(first_views.sort_values('t'), purchase_counts, left_on='t', right_on='tp',
                            by='user_id', direction='backward', allow_exact_matches=False)
first_views['user_prior_purchases'] = first_views.user_prior_purchases.fillna(0).astype(int)

# Did the user view this product in an earlier session?
first_views = first_views.sort_values('t')
first_views['user_viewed_product_before'] = first_views.groupby(['user_id', 'product_id']).cumcount().gt(0)

# Step 6: calendar columns.
first_views['hour'] = first_views.t.dt.hour             # UTC
first_views['weekday'] = first_views.t.dt.dayofweek     # 0 = Monday
first_views['date'] = first_views.t.dt.date

# Remove helper columns.
first_views = first_views.drop(columns=['t_buy', 't_cart', 't_next_buy', 'tp', 'sess_first_cart', 'sess_start'])

# Check: one row per user, session and product.
assert not first_views.duplicated(VIEW_KEY).any()
print(f'First-view table: {len(first_views):,} rows, {first_views.user_id.nunique():,} users, '
      f'{first_views.session_id.nunique():,} sessions, {first_views.product_id.nunique():,} products.')
print(first_views.groupby('product_category').agg(first_views=('bought', 'size'), bought=('bought', 'sum'),
                                                  rate=('bought', 'mean'), carted=('carted', 'mean')).round(4).to_string())
""")

md("""
## 7. Check against the interim numbers

The interim notebook had 32,684 Samsung washing-machine first views and 910 purchases later in the
same session. The only new drop rule is the four two-user sessions, so the numbers should be the
same or very close.
""")

code("""
washer_views = first_views[first_views.product_category.eq('washing_machine')]
samsung = washer_views[washer_views.brand.eq('samsung')]
print(f'Samsung washing machines: {len(samsung):,} first views, {int(samsung.bought.sum()):,} later same-session purchases, rate {samsung.bought.mean():.2%}.')
print('Interim notebook:          32,684 first views, 910 purchases.')
print()

print('By brand (washing machines):')
by_brand = washer_views.groupby('brand').agg(
    products=('product_id', 'nunique'), first_views=('bought', 'size'), users=('user_id', 'nunique'),
    bought=('bought', 'sum'), rate=('bought', 'mean'), cart_rate=('carted', 'mean'),
    long_session=('long_session', 'mean'), heavy_user=('heavy_user', 'mean'), spike=('spike_day', 'mean'))
print(by_brand.round(4).to_string())
print()

# Samsung purchase rate without each group of flagged rows.
print('Does any flag change the Samsung rate?')
any_flag = samsung.long_session | samsung.heavy_user | samsung.spike_day
checks = [('all rows', samsung.bought.notna()),
          ('no long sessions', ~samsung.long_session),
          ('no heavy users', ~samsung.heavy_user),
          ('no spike days', ~samsung.spike_day),
          ('none of the three', ~any_flag)]
for name, keep in checks:
    subset = samsung[keep]
    print(f'  {name:<20} {len(subset):>7,} first views   rate {subset.bought.mean():.2%}')
""")

md("""
## 8. Product table and saved files

One row per product, with traffic and prices. Products with fewer than 30 first views are marked
`low_traffic`. They stay in the data and in the models, but notebook 03 does not use them in the
browsing analysis.
""")

code("""
# One row per product.
products = first_views.groupby(['product_id', 'brand', 'product_category']).agg(
    first_views=('bought', 'size'), users=('user_id', 'nunique'), bought=('bought', 'sum'), carted=('carted', 'sum'),
    fv_price_median=('price', 'median'), fv_price_min=('price', 'min'), fv_price_max=('price', 'max'),
    first_seen=('t', 'min'), last_seen=('t', 'max')).reset_index()
products['low_traffic'] = products.first_views < 30
products = products.merge(product_prices[['product_id', 'n_prices', 'price_range_pct']], on='product_id')

# Share of each brand's views in low-traffic products.
washer_products = products[products.product_category.eq('washing_machine')]

def share_in_low_traffic(views):
    '''Share of a brand's first views in low-traffic products.'''
    is_low = washer_products.loc[views.index, 'low_traffic']
    return views[is_low].sum() / views.sum()

print(washer_products.groupby('brand').agg(products=('product_id', 'size'), low_traffic=('low_traffic', 'sum'),
      share_views_in_low_traffic=('first_views', share_in_low_traffic)).round(4).to_string())

# Save the tables read by notebooks 03 to 05.
events.drop(columns=['date']).to_parquet(CLEAN / 'events_clean.parquet', index=False)
first_views.drop(columns=['date']).to_parquet(CLEAN / 'first_views.parquet', index=False)
products.to_parquet(CLEAN / 'products.parquet', index=False)
product_day_prices.to_parquet(CLEAN / 'product_day_prices.parquet', index=False)
log('events_clean.parquet', 'save', 0, len(events))
log('first_views.parquet', 'save', 0, len(first_views))
log('products.parquet', 'save', 0, len(products))

# Save the cleaning log.
cleaning_log = {'rules': LOG, 'event_order': event_order, 'long_session_hours': LONG_HOURS,
                'spike_days': [str(day) for day in spike_days],
                'samsung_wm': {'first_views': int(len(samsung)), 'bought': int(samsung.bought.sum())}}
(ROOT / 'work' / 'cleaning_log.json').write_text(json.dumps(cleaning_log, indent=2), encoding='utf-8')
print()
print('Columns of first_views.parquet:')
print(', '.join(first_views.drop(columns=['date']).columns))
""")

md("""
## Summary of cleaning decisions

| Issue | Decision | Why |
|---|---|---|
| Exact duplicate rows | Dropped | Same event recorded twice |
| Session shared by two users | Dropped | The session code is not reliable |
| Very long sessions | Flagged | May not be one visit; results checked with and without |
| Very active users | Flagged | Possible bots or resellers; results checked with and without |
| Purchase with no view, or not after the first view | Not counted as an outcome | The order is not clear |
| Purchase with no cart event | Kept | Many purchases have no cart event in this data |
| Price far from the product's usual price | Flagged | Promotion or error; tiers use the median price |
| Traffic spike days | Flagged | Shoppers may differ; models control for week |
| Views in the last 7 days | Left out of the 7-day outcome only | They cannot be followed for 7 days |
| Low-traffic products | Flagged | Kept in the data, not used in the browsing analysis |
""")

if __name__ == "__main__":
    build("02_data_cleaning", "02 Data cleaning")
