import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd


def dashboard(out, title):
    metrics = pd.read_csv(out/'metrics.csv')
    forecast = pd.read_csv(out/'forecast.csv')
    chosen = forecast.model.iloc[0]
    test = metrics[metrics.period == 'Test'].set_index('model').RMSE
    gains = 100*(1-test[chosen]/test.iloc[0]) if test.iloc[0] else None
    data = pd.read_csv(out/'backtest.csv',parse_dates=['date'])
    daily = data[data.fold == 'Test'].groupby('date')[['units',chosen]].sum()
    ink, teal, gray = '#142c43', '#08786e', '#53697a'
    fig = plt.figure(figsize=(11,7),facecolor='#f6f8fa')
    def label(x,y,text,size=11,color=ink,weight='normal'):
        fig.text(x,y,text,fontsize=size,color=color,weight=weight)
    label(.055,.93,title,12,teal,'bold')
    label(.055,.855,'Daily sales forecast',25,ink,'bold')
    label(.055,.805,f'{chosen} selected by cross-validation   /   {len(forecast):,} series   /   Next day {forecast.date.iloc[0]}',12,gray)
    for x,k,v in [(.055,'Next-day units',f'{forecast.predicted_units.sum():,.0f}'),
                  (.36,'Test RMSE per series',f'{test[chosen]:.2f}'),
                  (.68,'RMSE reduction vs. 7-day mean',f'{gains:.1f}%' if gains is not None else 'N/A')]:
        label(x,.725,k,11,gray)
        label(x,.66,v,22,teal,'bold')
    ax = fig.add_axes([.09,.29,.855,.275])
    for col,c,style in [('units',ink,'-'),(chosen,teal,'--')]:
        ax.plot(daily.index,daily[col],style,color=c,lw=2.3)
    label(.055,.595,'28-day test   /   Total units per day',12,ink,'bold')
    label(.65,.595,'━  Actual',11,ink)
    label(.785,.595,'– –  Predicted',11,teal)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=gray,length=0,pad=7)
    ax.grid(axis='y',color='#e4ebee')
    ax.margins(x=.02,y=.15)
    label(.055,.185,'Test RMSE   /   Lower is better',11,gray)
    for x,(name,val) in zip([.055,.36,.68],test.items()):
        label(x,.127,f'{name}   {val:.2f}',12,teal if name==chosen else ink,'bold')
    label(.055,.047,'Each prediction uses prior days only. Errors are measured before adding series together.',10,gray)
    fig.savefig(out/'dashboard.png',dpi=115)
    plt.close(fig)
    print(title, chosen, 'Test RMSE:',test[chosen], 'Reduction (%):', gains)
