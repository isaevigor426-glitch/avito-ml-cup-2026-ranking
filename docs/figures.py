"""Rebuild the README and report figures from the recorded results. Requires matplotlib and numpy."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent
IMG = ROOT / 'img'
IMG.mkdir(exist_ok=True)
ink, grey, grid = '#112942', '#4E657B', '#DFE7EF'
blue, teal, purple, light = '#2258C5', '#007962', '#7352BB', '#99BDF9'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Inter','DejaVu Sans'],
                     'font.size':12,'text.color':ink,'xtick.color':grey,'ytick.color':grey,
                     'axes.labelcolor':grey,'axes.axisbelow':True,'figure.facecolor':'white',
                     'lines.solid_capstyle':'round','axes.unicode_minus':True})

def data(name):
    with (ROOT/'results'/f'{name}.csv').open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def col(rows,key):
    return np.array([float(r[key]) for r in rows])

def frame(title,sub,h=5.1,rect=(.106,.15,.852,.57),axis='y'):
    fig=plt.figure(figsize=(12,h),dpi=160)
    fig.text(.04,1-.42/h,title,fontsize=20.5,weight='bold',va='center')
    fig.text(.04,1-.82/h,sub,fontsize=12.4,color=grey,va='center')
    ax=fig.add_axes(rect)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=9)
    if axis:
        ax.grid(axis=axis,color=grid,lw=1)
    return fig,ax

def save(fig,name):
    fig.savefig(IMG/f'{name}.png',dpi=160,metadata={'Title':fig.texts[0].get_text()})
    plt.close(fig)

def tag(ax,x,y,t,c=ink,dy=10,dx=0,fs=11.4):
    ax.annotate(t,(x,y),xytext=(dx,dy),textcoords='offset points',ha='center',
                va='bottom' if dy>=0 else 'top',color=c,weight='bold',size=fs)

def key(ax):
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.015),borderaxespad=0,
              frameon=False,ncol=3,fontsize=11.5,handlelength=1.8,columnspacing=2)

def curve(ax,x,y,c,label,style='-o'):
    ax.plot(x,y,style,color=c,lw=2.7,ms=9,mec='white',mew=1.6,label=label,zorder=3)

def progress():
    rows=data('submissions')
    x=col(rows,'submission')
    y=col(rows,'public_ndcg')
    f,a=frame('Public leaderboard progress','12 submissions in order of upload   /   Public NDCG',5.35,
              (.104,.146,.85,.58))
    a.set(xlim=(.35,12.65),ylim=(.31,.362),xticks=x,yticks=np.arange(.31,.361,.01))
    a.bar(x,y-.31,bottom=.31,width=.81,color=light,label='Submission',zorder=2)
    a.step(x,np.maximum.accumulate(y),where='post',color=teal,lw=2.7,label='Best so far',zorder=3)
    records=y==np.maximum.accumulate(y)
    a.scatter(x[records],y[records],s=68,c=teal,edgecolor='white',lw=1.4,zorder=4)
    for i in [0,5,7,9,11]:
        tag(a,x[i],y[i],f'{y[i]:.6f}',teal,8,fs=10.6)
    for i in [1,2,3,4,6,8,10]:
        tag(a,x[i],y[i],f'{y[i]:.6f}',ink,-19 if i in (6,8) else -9,fs=9.6)
    key(a)
    save(f,'progress')

def dotplot(name,title,sub,rows,ticks):
    n=len(rows)
    f,a=frame(title,sub,3.8 if n==3 else 5.0,(.289,.18,.55,.49) if n==3 else (.289,.14,.55,.60),'x')
    y=np.arange(n)[::-1]
    vals=col(rows,'ndcg')
    a.set_yticks(y,[r['model'] for r in rows],fontsize=12.1,color=ink)
    a.set_xticks(ticks,[f'{t:.4f}' if n==3 else f'{t:.3f}' for t in ticks])
    a.set(xlim=(min(ticks),max(ticks)),ylim=(-.52,n-.48))
    a.axhspan(-.45,.45,color='#E7F7F1',zorder=0)
    for j,v in zip(y,vals):
        c=teal if j==0 else blue
        a.hlines(j,ticks[0],v,lw=3,color=c,alpha=.4)
        a.scatter(v,j,s=124,color=c,edgecolor='white',lw=1.4,zorder=3)
        a.text(1.038,j,f'{v:.6f}',va='center',color=c,weight='bold',transform=a.get_yaxis_transform())
    save(f,name)

def distributions():
    rows=data('feeds')
    for name,title,sub,keys,labels,upper in [
        ('feed_length','Feed length distribution','Number of candidates per feed at selected quantiles',
         ['min','p10','median','p90','p99','max'],['Minimum','P10','Median','P90','P99','Maximum'],343),
        ('positives','Number of positive listings per feed','Share of feeds by number of relevant listings',
         ['one','two','three_plus'],['One positive','Two positives','Three or more'],86)]:
        f,a=frame(title,sub,4.9,(.098,.145,.865,.565))
        x=np.arange(len(keys))
        a.set_xticks(x,labels)
        a.set_ylim(0,upper)
        a.set_xlim(-.53,len(x)-.47)
        if name=='positives':
            a.set_yticks([0,20,40,60,80],[f'{t}%' for t in range(0,81,20)])
        for k,r in enumerate(rows):
            c=[blue,teal][k]
            pos=x+(k-.5)*.37
            vals=[float(r[q]) for q in keys]
            a.bar(pos,vals,.32,color=c,label=f"{r['split']}  ({int(r['feeds']):,})")
            for i,v in zip(pos,vals):
                tag(a,i,v,f'{v:.2f}%' if name=='positives' else f'{v:.0f}',c,5,fs=11)
        key(a)
        save(f,name)

def errors():
    rows=data('errors')
    f,a=frame('Top-10 retrieval by feed length','Hit@10 for 10,742 validation feeds with exactly one relevant listing',5.25)
    x=np.arange(6)
    a.set_xticks(x,[r['length'] for r in rows])
    a.set_yticks(range(0,101,20),[f'{i}%' for i in range(0,101,20)])
    a.set(xlim=(-.28,5.32),ylim=(-10,115))
    a.set_xlabel('Candidates per feed',labelpad=9)
    for field,c,label,style in [('random_hit10',purple,'Random ranking','--s'),('hit10',teal,'Final ensemble','-o')]:
        v=col(rows,field)
        curve(a,x,v,c,label,style)
        for i in x:
            if i==0 and field=='random_hit10':
                continue
            tag(a,i,v[i],f'{v[i]:.2f}%' if i else '100%',c,8 if field=='hit10' else -8)
    key(a)
    save(f,'hit10')
    f,a=frame('Where missed listings ranked','Distribution of 5,773 top-10 misses by feed length. Each row sums to 100% before rounding.',5.3,(.184,.147,.77,.555),None)
    ranks=list(rows[0])[5:]
    counts=np.array([col(rows,k)[1:] for k in ranks]).T
    assert counts.sum()==5773
    vals=counts/counts.sum(axis=1,keepdims=True)*100
    a.imshow(vals,cmap=LinearSegmentedColormap.from_list('rank',['#F1F6FC','#A2C8F6','#437CDF','#16419B']),vmin=0,vmax=84,aspect='auto')
    a.set_xticks(range(5),ranks)
    a.xaxis.tick_top()
    a.set_yticks(range(5),[r['length'] for r in rows[1:]])
    a.set_ylabel('Candidates per feed',labelpad=11)
    a.set_xlabel('Position of the relevant listing',labelpad=12)
    for t in range(4):
        a.axhline(t+.5,color='white',lw=3)
        a.axvline(t+.5,color='white',lw=3)
    for (i,j),val in np.ndenumerate(vals):
        a.text(j,i,f'{val:.1f}%' if val else '—',va='center',ha='center',color='white' if val>48 else ink,weight='bold')
    save(f,'ranking_errors')

def ablation(rows):
    f,a=frame('Feature engineering and ensemble performance','Full-validation NDCG as the feature set of the YetiRank model changes',5.25)
    x=np.arange(3)
    a.set_xticks(x,['Base9','History15','Context23'])
    a.set(xlim=(-.21,2.21),ylim=(.350,.3668),yticks=np.arange(.35,.367,.004))
    for ids,c,label,style in [([0,3,4],blue,'YetiRank','-s'),([6,7,5],teal,'Three-model ensemble','-o')]:
        y=col(rows,'ndcg')[ids]
        curve(a,x,y,c,label,style)
        for i,v in enumerate(y):
            tag(a,i,v,f'{v:.6f}',c,10 if c==teal else -11)
    key(a)
    save(f,'ablation')

def intervals(segment=False):
    if segment:
        rows=data('segments')
        names=[f"{r['category_count']} of 16   ·   {int(r['feeds']):,} feeds" for r in rows]
        title='NDCG gain from user history by category concentration'
        subtitle='History15 − Base9, grouped by the most frequent category in the last 16 events. Bars show 95% intervals.'
        ticks=[-.01,-.005,0,.005,.01,.015,.02]
        left=.303
    else:
        rows=data('intervals')
        names=[r['comparison'] for r in rows]
        title='Which changes improved ranking quality?'
        subtitle='Mean NDCG difference and paired 95% bootstrap interval across 14,423 validation feeds'
        ticks=np.arange(-.002,.013,.002)
        left=.396
    f,a=frame(title,subtitle,4.55 if segment else 5,(left,.19,.852-left,.54),'x')
    x=col(rows,'delta')
    low,high=col(rows,'low'),col(rows,'high')
    y=np.arange(len(rows))[::-1]
    a.set_yticks(y,names,color=ink,fontsize=11.3)
    a.set_xticks(ticks,[f'{v:.3f}' if abs(v)>1e-8 else '0' for v in ticks],fontsize=10.1)
    a.set_xlim(ticks[0]-.00035,ticks[-1]+.00035)
    a.set_ylim(-.5,len(rows)-.5)
    a.axvline(0,color=ink,lw=1.55)
    a.set_xlabel('Change in NDCG',labelpad=9,fontsize=11)
    for i,j in enumerate(y):
        c=teal if low[i]>0 else grey
        a.errorbar(x[i],j,xerr=[[x[i]-low[i]],[high[i]-x[i]]],color=c,capsize=5,capthick=2,lw=2.4)
        a.scatter(x[i],j,c=c,s=113,edgecolor='white',lw=1.5,zorder=4)
        a.text(1.04,j,f'{x[i]:+.6f}',va='center',weight='bold',color=c,transform=a.get_yaxis_transform(),fontsize=11)
    save(f,'history_segments' if segment else 'confidence_intervals')

def training():
    rows=data('transformer')
    x,y=col(rows,'epoch'),col(rows,'ndcg')
    f,a=frame('History Transformer validation NDCG','315,120 training feeds   /   5,000 validation feeds   /   Checkpoint selected by full-list NDCG',4.8,(.103,.175,.857,.57))
    a.set(xlim=(.62,6.38),ylim=(.3545,.3609),xticks=x,yticks=np.arange(.355,.3605,.001))
    a.set_xlabel('Epoch',labelpad=7)
    a.axvspan(3.72,4.28,color='#E2F6EE')
    curve(a,x,y,blue,'NDCG')
    a.scatter(4,max(y),s=125,c=teal,edgecolors='white',lw=1.6,zorder=4)
    for i,v in zip(x,y):
        tag(a,i,v,('Best  ' if i==4 else '')+f'{v:.6f}',teal if i==4 else blue,10)
    save(f,'transformer_epochs')

def weights():
    rows=data('weights')
    f,a=frame('Selecting the pointwise CatBoost weight','The other two models retain their 70/30 ratio. Only 0% and 10% were checked on the holdout.',4.85)
    a.set(xlim=(-2.8,27.8),ylim=(.3627,.36592),yticks=[.363,.364,.365])
    a.set_xticks([0,10,25],['0%','10%','25%'])
    a.set_xlabel('Pointwise weight',labelpad=7)
    for k,c,lab,style in [('tuning',blue,'Tuning NDCG','-s'),('holdout',teal,'Holdout NDCG','--o')]:
        rs=[r for r in rows if r[k]]
        x,y=col(rs,'pointwise'),col(rs,k)
        curve(a,x,y,c,lab,style)
        for i,v in zip(x,y):
            tag(a,i,v,f'{v:.6f}',c,9)
    key(a)
    save(f,'weights')

def diagram(name,title,subtitle,boxes,arrows,h=4.5,arrow_labels=()):
    f,a=frame(title,subtitle,h,(.035,.04,.93,1-1.25/h),None)
    a.set_axis_off()
    a.set(xlim=(0,100),ylim=(0,100))
    for start,end in arrows:
        a.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=15,
                                   linewidth=1.6,color='#7290AE',shrinkA=2,shrinkB=2))
    for start_end, (label, colour) in zip(arrows, arrow_labels):
        start, end = start_end
        a.annotate(label, ((start[0]+end[0])/2, (start[1]+end[1])/2),
                   xytext=(0, 7), textcoords='offset points', ha='center',
                   va='bottom', color=colour, weight='bold', fontsize=12.3)
    for x,y,w,height,head,desc,c in boxes:
        a.add_patch(FancyBboxPatch((x-w/2,y-height/2),w,height,boxstyle='round,pad=0.1,rounding_size=1.35',
                    facecolor={ink:ink,blue:'#EDF4FF',teal:'#E3F7F1',purple:'#F3EFFC'}[c],
                    edgecolor=c,lw=1.2))
        a.text(x,y+height*.145,head,color='white' if c==ink else c,weight='bold',size=12.3,ha='center',va='center')
        a.text(x,y-height*.175,desc,color='white' if c==ink else ink,size=10.55,ha='center',va='center')
    save(f,name)

def diagrams():
    diagram('ensemble','Final ensemble','Each model scores the same candidates. Standardisation is separate for each model and each feed.',[
        (50,90,80,17,'Candidate listings and user history','Listing features, category IDs, 128-dimensional embeddings and past interactions',ink),
        (16,63,30,20,'YetiRank   ·   63%','23 features, groupwise loss',blue),
        (50,63,30,20,'Transformer   ·   27%','Up to 256 historical events',purple),
        (84,63,30,20,'Pointwise   ·   10%','23 features, binary Logloss',teal),
        (50,36,80,17,'Per-feed z-scores','Centre and scale the three score vectors independently. Constant scores become zero.',ink),
        (50,10,80,17,'Weighted sum and ranking','Sort listings by descending score within each feed to produce 2,904,806 predictions.',teal)
        ], [((x,81.5),(x,73)) for x in (16,50,84)]+[((x,53),(x,44.5)) for x in (16,50,84)]+[((50,27.5),(50,18.5))],6.1)
    diagram('features','From 9 to 23 ranking features','Each step retains the previous features and adds a new source of information.',[
        (14.5,72,28,44,'Base9','Five attributes, category,\ntwo similarity scores and a\nmissing embedding flag',blue),
        (50,72,28,44,'History15','Similarity to past listings,\ncategory share and item\noccurrences in up to 64 events',purple),
        (85.5,72,28,44,'Context23','Seven within-feed ranks\nand the share of listings\nin the same category',teal),
        (50,18,98,26,'Shared features for two CatBoost models','YetiRank learns the order within each feed. Pointwise CatBoost learns the binary target.',ink)
        ],[((28.5,72),(36,72)),((64,72),(71.5,72)),((85.5,50),(85.5,31))],4.6,
        arrow_labels=[('+6', purple), ('+8', teal)])
    diagram('argus','X-split ARGUS history compression','The most recent events keep their individual representations. Older activity is summarised before attention.',[
        (13,71,25,30,'Recent activity','Up to 16 events',blue),
        (13,27,25,30,'Older activity','8 learned tokens',purple),
        (46,49,26,34,'Combined history','Up to 24 positions',ink),
        (82,82,32,28,'Candidates','Listing embeddings',blue),
        (82,49,32,23,'Cross-attention','One query per candidate',teal),
        (82,15,32,23,'Scoring head','One score per listing',ink)
        ],[((25.5,71),(33,56)),((25.5,27),(33,42)),((59,49),(66,49)),((82,68),(82,60.5)),((82,37.5),(82,26.5))],5.05)


def metric_curves():
    ranks=np.arange(1,301)
    discounts=1/np.log2(1+ranks)
    f,a=frame('Moving a single relevant listing up the feed',
              'Full-list NDCG with one positive. Equal distances on the horizontal axis represent equal rank ratios.',
              4.9,(.104,.19,.845,.55))
    a.set_xscale('log')
    a.set(xlim=(.88,240), ylim=(.05,1.08))
    a.set_xticks([1,2,5,10,20,50,100,200],['1','2','5','10','20','50','100','200'])
    a.minorticks_off()
    a.set_yticks([.2,.4,.6,.8,1])
    a.set_xlabel('Rank of the relevant listing  (log scale)',labelpad=9)
    a.plot(ranks[:200],discounts[:200],color=blue,lw=3)
    for t in (1,2,5,10,20,50,100,200):
        v=discounts[t-1]
        a.scatter(t,v,s=80,c=blue,ec='white',zorder=3)
        tag(a,t,v,f'{v:.3f}',blue,8,dx=24 if t==1 else 0)
    save(f,'ndcg_rank')
    f,a=frame('Expected NDCG under a random ordering',
              'One positive per feed. Each curve is computed from the rank discounts, without simulation.',
              5.2,(.09,.17,.86,.54))
    for k,c,lab,ls in [(300,blue,'Full list','-'),(30,teal,'NDCG@30','--'),(10,purple,'NDCG@10',':')]:
        avg=np.cumsum(discounts*(ranks<=k))/ranks
        a.plot(ranks[4:],avg[4:],ls,color=c,lw=3,label=lab)
    a.set(xlim=(0,300),ylim=(0,.61),xticks=[0,50,100,150,200,250,300])
    a.set_xlabel('Candidates per feed',labelpad=8)
    key(a)
    save(f,'random_ndcg')


def search_grid():
    rows=data('yetirank_grid')
    mat=np.array([[float(next(r['ndcg'] for r in rows if float(r['lr'])==lr and int(r['l2'])==reg))
                   for reg in (1,5,20)] for lr in (.07,.15,.4)])
    f,a=frame('YetiRank hyperparameter search',
              'Full-validation NDCG across nine trials with 10,000 training feeds. Darker cells indicate higher scores.',
              4.6,(.155,.21,.785,.51),None)
    a.imshow(mat,cmap=LinearSegmentedColormap.from_list('trials',['#EDF5FC','#A1C5FA','#2258C5']),aspect='auto')
    a.set_xticks(range(3),['1','5','20'])
    a.set_yticks(range(3),['0.07','0.15','0.40'])
    a.set_xlabel('L2 regularisation',labelpad=7)
    a.set_ylabel('Learning rate',labelpad=12)
    for z in (.5,1.5):
        a.axhline(z,c='white',lw=3)
        a.axvline(z,c='white',lw=3)
    for (i,j),v in np.ndenumerate(mat):
        a.text(j,i,f'{v:.6f}',weight='bold',va='center',ha='center',color='white' if v>=.3497 else ink)
    save(f,'yetirank_grid')


def losses():
    rows=data('transformer')
    f=plt.figure(figsize=(12,5.55),dpi=160)
    f.text(.04,.925,'Epoch 4 maximised NDCG while losses kept falling',size=20,weight='bold',va='center')
    f.text(.04,.845,'Six logged epochs on 315,120 training feeds and 5,000 validation feeds. Each panel has its own scale.',color=grey,size=12)
    for j,(k,c,title) in enumerate([('train_loss',blue,'Training loss'),('val_logloss',purple,'Validation Logloss'),('ndcg',teal,'Validation NDCG')]):
        a=f.add_axes([.095+.321*j,.185,.217,.495])
        a.spines[:].set_visible(False)
        a.tick_params(length=0,pad=6,labelsize=10)
        a.grid(axis='y',color=grid)
        x=col(rows,'epoch')
        y=col(rows,k)
        curve(a,x,y,c,title)
        a.axvspan(3.75,4.25,color='#E6F3EF',zorder=0)
        a.set_xticks(x)
        a.set_xlabel('Epoch',labelpad=7,size=11)
        a.set_title(title,pad=13,fontsize=12.4,color=c,weight='bold')
        a.yaxis.set_major_locator(plt.MaxNLocator(5))
        a.ticklabel_format(axis='y',useOffset=False)
        a.margins(.08,.14)
    save(f,'losses')


def misses():
    rows=data('shared_misses')[:3]
    f,a=frame('How closely did the listings match recent history?',
              'Missed positives compared with the mean for top-10 negatives in the same feed. Higher values indicate closer matches.',
              4.95,(.298,.146,.645,.55),'x')
    y=np.arange(3)[::-1]
    a.set_yticks(y,[r['feature'] for r in rows],color=ink)
    a.set(xlim=(0,1.01),ylim=(-.45,2.52))
    low=col(rows,'missed_positive')
    high=col(rows,'top10_negative')
    a.hlines(y,low,high,lw=3,color='#BBD0E7')
    for colr,v,lab,marker in [(purple,low,'Missed positive','o'),(blue,high,'Top-10 negatives','s')]:
        a.scatter(v,y,s=112,c=colr,edgecolor='white',marker=marker,zorder=3,label=lab)
        for t,value in zip(y,v):
            tag(a,value,t,f'{value:.3f}',colr,10)
    key(a)
    save(f,'shared_misses')



if __name__=='__main__':
    rows=data('validation')
    progress()
    dotplot('models','Full-validation NDCG','Individual models and the final ensemble on the same 14,423 feeds',rows[:6],np.arange(.352,.3661,.002))
    distributions()
    errors()
    ablation(rows)
    intervals()
    intervals(True)
    dotplot('neural_history','Neural history representation','10,000 training feeds   /   14,423 validation feeds   /   NDCG after three epochs',data('neural'),np.arange(.325,.3271,.0005))
    training()
    weights()
    diagrams()
    metric_curves()
    search_grid()
    losses()
    misses()
