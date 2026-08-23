import pickle
import pandas as pd

with open('new_strategies_trades.pkl','rb') as f:
    by_key = pickle.load(f)

for strat, cfg in [('S21',(0.10,1.0)),('S23',(0.075,4.0)),('S24',(0.05,3.0))]:
    entry = by_key[(strat,)+cfg]
    trades = entry['trades'] if isinstance(entry, dict) else entry
    df = pd.DataFrame([{'symbol':t.symbol,'entry_date':pd.Timestamp(t.entry_date),'exit_date':pd.Timestamp(t.exit_date)} for t in trades])
    n_unique_days = df['entry_date'].nunique()
    print(strat, 'n_trades=', len(df), 'n_unique_entry_days=', n_unique_days,
          'avg_per_day=', round(len(df)/n_unique_days,2))
    print('  sample entry_date counts:', df['entry_date'].value_counts().head(5).to_dict())
