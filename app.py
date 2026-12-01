from pathlib import Path
from collections import Counter
import re
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
CATS = ['Boots','Sandals','Shoes','Slippers']
COLORS = dict(zip(CATS,['#1F4E79','#E69F00','#009E73','#CC79A7']))
DONGS = ['대현동','청파동','동선동']
LABELS = dict(zip(DONGS,['Ewha (Daehyeon-dong)','Sookmyung (Cheongpa-dong)','Sungshin (Dongseon-dong)']))
DC = dict(zip(LABELS.values(),['#48866F','#5987F5','#C58AB8']))
st.set_page_config(page_title='InSighters · Shoe PCA', page_icon='👟', layout='wide')
st.markdown('''<style>h1,h2,h3 {color:#48866F;} [data-testid="stMetric"] {background:#F0F6F3;padding:14px;border-radius:12px;} </style>''', unsafe_allow_html=True)

def gray(source, crop=False):
    im = ImageOps.exif_transpose(Image.open(source)).convert('RGBA')
    bg = Image.new('RGBA',im.size,'white'); bg.alpha_composite(im)
    im = bg.convert('L')
    if crop: im.thumbnail((800,800))
    g = np.asarray(im,dtype=float)/255
    if not crop and g.shape == (64,64): return g.ravel()
    h,w = g.shape; b=max(1,min(h,w)//50)
    base=np.median(np.concatenate([g[:b].ravel(),g[-b:].ravel(),g[:,:b].ravel(),g[:,-b:].ravel()]))
    if base<.5: g=1-g; base=1-base
    g=np.clip(g/max(base,.05),0,1)
    if crop:
        rows=np.where((g<.85).mean(axis=1)>.01)[0]; cols=np.where((g<.85).mean(axis=0)>.01)[0]
        if len(rows)>2 and len(cols)>2: g=g[rows[0]:rows[-1]+1,cols[0]:cols[-1]+1]
    h,w=g.shape; s=min(62/w,47/h); nh=max(1,round(h*s)); nw=max(1,round(w*s))
    small=np.asarray(Image.fromarray(g.astype('float32')).resize((nw,nh),Image.Resampling.BOX if nh<=h and nw<=w else Image.Resampling.NEAREST))
    canvas=np.ones((64,64)); c=(64-nw)//2; canvas[55-nh:55,c:c+nw]=small
    return canvas.ravel()

@st.cache_resource(show_spinner='Computing PCA from catalogue…')
def load_pca(signature):
    meta=pd.read_csv(ROOT/'shoes_meta.csv'); meta['id']=meta.id.astype(int)
    X=np.stack([gray(ROOT/'shoes'/f'{i:04d}.png') for i in meta.id]); mu=X.mean(0); xc=X-mu
    lam,U=np.linalg.eigh(xc@xc.T); order=np.argsort(lam)[::-1]; lam=np.maximum(lam[order],0); U=U[:,order]
    n=min(200,int((lam>1e-10).sum())); d=np.sqrt(lam[:n]); V=(xc.T@U[:,:n])/d
    signs=np.where(V.sum(0)<0,-1,1); V*=signs
    return meta,X,mu,V,xc@V,lam[:n]/lam.sum()

def search(p,x,k,exclude=None,flip=False):
    meta,X,mu,V,S,var=p
    def one(x):
        z=(x-mu)@V[:,:k]; d=np.linalg.norm(S[:,:k]-z,axis=1)
        if exclude is not None: d[meta.id.to_numpy()==exclude]=np.inf
        idx=np.argsort(d,kind='stable')[:5]; top=meta.iloc[idx][['id','category']].copy(); top['distance']=d[idx]; top.insert(0,'rank',range(1,len(top)+1))
        votes=Counter(top.category); pred=max(top.category,key=votes.get)
        return x,z,idx,top,pred
    a=one(x)
    if flip:
        b=one(x.reshape(64,64)[:,::-1].ravel())
        if b[3].distance.iloc[0]<a[3].distance.iloc[0]: return b
    return a

def picture(v,caption='',div=False):
    a=v.reshape(64,64)
    if div:
        t=np.clip(a/max(np.abs(a).max(),1e-9),-1,1); rgb=1+np.abs(t)[...,None]*(np.where((t<0)[...,None],[.13,.4,.75],[.85,.37,.05])-1); a=rgb
    im=Image.fromarray((np.clip(a,0,1)*255).astype('uint8')).resize((192,192),Image.Resampling.NEAREST)
    st.image(im,caption=caption,width=150)

def rebuild(p,z,k): return p[2]+p[3][:,:k]@z[:k]
def match_panel(p,r,k,truth,key):
    x,z,idx,top,pred=r; a,b=st.columns(2); a.metric('Predicted category',pred); b.metric('Actual category',truth or 'Unknown')
    if truth: (st.success if pred==truth else st.error)('Right' if pred==truth else 'Wrong')
    rec=rebuild(p,z,k)
    for c,v,t in zip(st.columns(4),[x,p[1][idx[0]],p[2],rec],['Your photo',f'Best match #{top.id.iloc[0]:04d}','Average shoe',f'Rebuilt K={k} · RMSE {np.sqrt(np.mean((rec-x)**2)):.3f}']):
        with c: picture(v,t)
    st.subheader('Top 5 most similar shoes')
    for c,i,row in zip(st.columns(5),idx,top.itertuples()):
        with c: picture(p[1][i],f'#{row.id:04d} · {row.category} · {row.distance:.3f}')
    st.dataframe(top,hide_index=True); st.download_button('Top 5 CSV',top.to_csv(index=False).encode('utf-8-sig'),'top5.csv',key=key)

@st.cache_data(show_spinner='Calculating accuracy…')
def accuracy(S,truth,k):
    truth=np.asarray(truth); n=len(truth); cats=np.unique(truth); cumulative=np.zeros((n,n)); out=[]
    for j in range(k):
        d=(S[:,j,None]-S[None,:,j])**2; cumulative+=d
        for typ,dist in [('Cumulative',cumulative),('Individual',d)]:
            dist=dist.copy(); np.fill_diagonal(dist,np.inf); idx=np.argsort(dist,axis=1,kind='stable')[:,:5]; labels=truth[idx]; weights=1/(np.sqrt(np.take_along_axis(dist,idx,axis=1))+1e-8)
            for method,w in [('KNN',np.ones_like(weights)),('Weighted KNN',weights)]:
                votes=np.stack([((labels==c)*w).sum(1) for c in cats],axis=1); pred=cats[votes.argmax(1)]
                for c in cats: out.append((j+1,typ,method,c,100*np.mean(pred[truth==c]==c)))
    return pd.DataFrame(out,columns=['PC','type','method','category','accuracy'])

@st.cache_data(show_spinner=False)
def loo(S,truth,k):
    truth=np.asarray(truth); n=len(truth); D=np.zeros((n,n)); result=[]
    for j in range(k):
        D+=(S[:,j,None]-S[None,:,j])**2; np.fill_diagonal(D,np.inf)
        idx=np.argpartition(D,4,axis=1)[:,:5]; idx=np.take_along_axis(idx,np.argsort(np.take_along_axis(D,idx,axis=1),axis=1),axis=1)
        pred=[max(row,key=Counter(row).get) for row in truth[idx]]; result.append(100*np.mean(np.asarray(pred)==truth))
    return result

def chart(fig): st.plotly_chart(fig,use_container_width=True)
def images(folder): return sorted(p for p in folder.glob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png'))

def shoe_tabs(p,tabs):
    meta,X,mu,V,S,var=p; maxk=min(100,V.shape[1]); k=st.sidebar.slider('Number of PCs (K)',1,maxk,min(30,maxk))
    r=None; truth=None
    with tabs[0]:
        st.header('Shoe Search'); mode=st.radio('Choose a photo',['Catalogue ID','Self-check','Upload'],horizontal=True); x=None; exclude=None; flip=False
        try:
            if mode=='Catalogue ID':
                i=st.selectbox('Catalogue ID',meta.id.tolist(),format_func=lambda i:f'{i:04d}'); pos=np.flatnonzero(meta.id.to_numpy()==i)[0]; x=X[pos]; truth=meta.category.iloc[pos]; exclude=i
            elif mode=='Self-check':
                fs=images(ROOT/'selfcheck')
                if fs:
                    f=st.selectbox('Practice photo',fs,format_func=lambda p:p.name); x=gray(f); lp=ROOT/'selfcheck'/'labels.csv'
                    if lp.exists():
                        lab=pd.read_csv(lp,encoding='utf-8-sig'); lab.columns=lab.columns.str.strip().str.lower(); m=lab[lab.photo.str.strip().str.lower().map(lambda s:Path(s).name)==f.name.lower()]; truth=str(m.category.iloc[0]).strip() if len(m) else None
                else: st.info('Add the selfcheck folder.')
            else:
                f=st.file_uploader('Upload JPG or PNG',type=['jpg','jpeg','png']); crop=st.checkbox('Remove background · auto-crop',True); flip=st.checkbox('Auto-match left/right orientation',True); truth=st.selectbox('True category (if known)',['Unknown']+CATS); truth=None if truth=='Unknown' else truth
                if f: x=gray(f,crop)
            if x is not None: r=search(p,x,k,exclude,flip); match_panel(p,r,k,truth,'search_csv')
        except Exception as e: st.error(f'Photo error: {e}')
        st.subheader('PC classification accuracy')
        if st.button('Calculate Accuracy'): st.session_state['accuracy_result']=accuracy(S,meta.category.to_numpy(),k)
        if 'accuracy_result' in st.session_state:
            a=st.session_state['accuracy_result']; st.caption(f'Evaluated through PC {a.PC.max()} · 5 neighbors · 25% random baseline')
            for typ in ['Cumulative','Individual']:
                d=a[(a.type==typ)&(a.method=='KNN')]; fig=px.line(d,x='PC',y='accuracy',color='category',markers=True,color_discrete_map=COLORS,title=f'{typ} PC Accuracy by Category') if typ=='Cumulative' else px.bar(d,x='PC',y='accuracy',color='category',facet_col='category',facet_col_wrap=2,color_discrete_map=COLORS,title='Individual PC Accuracy by Category'); fig.add_hline(y=25,line_dash='dash'); fig.update_yaxes(range=[0,100]); chart(fig)
                d=a[a.type==typ]; fig=px.line(d,x='PC',y='accuracy',color='method',facet_col='category',facet_col_wrap=2,markers=True,title=f'{typ} PC: KNN vs. Weighted KNN') if typ=='Cumulative' else px.bar(d,x='PC',y='accuracy',color='method',facet_col='category',facet_col_wrap=2,barmode='group',title='Individual PC: KNN vs. Weighted KNN'); fig.add_hline(y=25,line_dash='dash'); fig.update_yaxes(range=[0,100]); chart(fig)
    with tabs[1]:
        st.header('Explain PCA')
        if r is None: st.info('Choose a photo in Shoe Search first.')
        else:
            x,z,idx,top,pred=r; st.caption(f'Explaining selected photo · K = {k}')
            step=st.radio('Step',['Average shoe','Photo − average','Score map','Eigenshoes','Scores','Rebuild','More: how good is K?'],horizontal=True)
            if step=='Average shoe': st.latex(r'\bar{x}=\frac{1}{n}\sum_i x_i'); picture(mu,'Average shoe'); st.write('PCA analyzes how each photo differs from this average.')
            elif step=='Photo − average':
                st.latex(r'x-\bar{x}'); st.write('Orange = brighter; blue = darker; white = little or no difference.')
                for c,v,t,d in zip(st.columns(3),[x,mu,x-mu],['Photo','Average','Difference'],[False,False,True]):
                    with c: picture(v,t,d)
            elif step=='Score map':
                cats=st.multiselect('Show categories',CATS,CATS); df=meta.assign(PC1=S[:,0],PC2=S[:,1]); fig=px.scatter(df[df.category.isin(cats)],x='PC1',y='PC2',color='category',hover_data=['id'],color_discrete_map=COLORS); q=(x-mu)@V[:,:2]; fig.add_scatter(x=[q[0]],y=[q[1]],mode='markers',marker=dict(symbol='star',size=18,color='black'),name='Selected photo'); chart(fig)
            elif step=='Eigenshoes':
                n=st.slider('Number of PCs to display',1,min(32,len(var)),min(12,len(var)))
                for start in range(0,n,4):
                    for c,j in zip(st.columns(4),range(start,min(start+4,n))):
                        with c: picture(V[:,j],f'PC{j+1} · {var[j]:.1%}',True)
                fig=go.Figure(go.Bar(x=np.arange(1,n+1),y=100*var[:n],name='Explained variance')); fig.add_scatter(x=np.arange(1,n+1),y=100*np.cumsum(var[:n]),name='Cumulative',yaxis='y2'); fig.update_layout(yaxis2=dict(overlaying='y',side='right',title='Cumulative (%)')); chart(fig)
            elif step=='Scores':
                df=pd.DataFrame({'PC':np.arange(1,k+1),'Selected':z,'Best match':S[idx[0],:k]}); chart(px.bar(df,x='PC',y=['Selected','Best match'],barmode='group')); st.dataframe(df,hide_index=True)
            elif step=='Rebuild':
                zz=(x-mu)@V; ks=sorted(set([1,min(5,maxk),min(10,maxk),k,maxk]));
                for c,j in zip(st.columns(len(ks)),ks):
                    with c: picture(rebuild(p,zz,j),f'K = {j}')
                errors=[np.sqrt(np.mean((rebuild(p,zz,j)-x)**2)) for j in range(1,maxk+1)]; chart(px.line(x=range(1,maxk+1),y=errors,labels={'x':'K','y':'RMSE'}))
            else:
                st.write('Leave-one-out Top-5 vote accuracy: each catalogue shoe is excluded from its own search.')
                if st.button('Calculate LOO accuracy'): st.session_state['loo']=loo(S,meta.category.to_numpy(),maxk)
                if 'loo' in st.session_state: chart(px.line(x=range(1,len(st.session_state['loo'])+1),y=st.session_state['loo'],labels={'x':'K','y':'Accuracy (%)'}))
    with tabs[2]:
        st.header('Our Shoes'); rows=[]
        for f in images(ROOT/'our_shoes'):
            m=re.fullmatch(r'([^_]+)_([A-Za-z]+)_(\d+)',f.stem)
            if m:
                cat=next((c for c in CATS if c.lower().rstrip('s')==m[2].lower().rstrip('s')),None); rows.append((f,m[1],cat))
            else: st.warning(f'Skipped: {f.name}')
        if not rows: st.info('Add Name_Category_n.jpg photos to our_shoes/.')
        else:
            member=st.selectbox('Member',['All']+sorted(set(r[1] for r in rows))); cat=st.selectbox('Category',['All']+CATS); rows=[r for r in rows if (member=='All' or r[1]==member) and (cat=='All' or r[2]==cat)]
            for start in range(0,len(rows),5):
                for c,row in zip(st.columns(5),rows[start:start+5]):
                    with c: st.image(str(row[0]),caption=f'{row[1]} · {row[2]}',width=120)
            if rows:
                row=st.selectbox('Choose a shoe',rows,format_func=lambda r:r[0].name); match_panel(p,search(p,gray(row[0],True),k,flip=True),k,row[2],'ours_csv')

@st.cache_data
def load_events(path,mtime):
    df=pd.read_csv(path,encoding='utf-8-sig',dtype=str,usecols=['행정동','업태구분명','인허가일자','폐업일자']).rename(columns={'행정동':'dong','업태구분명':'industry','인허가일자':'open','폐업일자':'close'})
    for c in ['dong','industry']: df[c]=df[c].str.strip()
    for c in ['open','close']: df[c]=pd.to_datetime(df[c].str.strip(),format='%Y-%m-%d',errors='coerce')
    return df

@st.cache_data
def yearly(ev,years):
    rows=[]
    for d in DONGS:
        s=ev[ev.dong==d]
        for y in years:
            jan=pd.Timestamp(y,1,1); start=((s.open<jan)&(s.close.isna()|(s.close>=jan))).sum(); o=(s.open.dt.year==y).sum(); c=(s.close.dt.year==y).sum(); base=start+o
            rows.append((LABELS[d],y,start,o,c,o-c,o/base if base else np.nan,c/base if base else np.nan))
    return pd.DataFrame(rows,columns=['District','Year','start_n','open_n','close_n','net_n','open_rate','close_rate'])

def data_tab():
    st.header('Data 1 · Commercial district comparison'); path=ROOT/'data1'/'data1.csv'
    if not path.exists(): path=ROOT/'data1.csv'
    if not path.exists(): st.warning('Dataset Not Connected: add data1/data1.csv.'); return
    ev=load_events(str(path),path.stat().st_mtime_ns); cutoff=max(ev.open.max(),ev.close.max()); years=list(range(2015,cutoff.year+1)); industries=sorted(ev.industry.dropna().unique())
    st.caption(f'2015–{cutoff.year} · Last recorded date: {cutoff.date()} · Rates use start-of-year active stores plus openings as denominator.')
    def reset():
        st.session_state['districts']=list(LABELS.values()); st.session_state['years']=(years[0],years[-1]); st.session_state['industry']=industries
    st.button('Reset filters',on_click=reset)
    a,b,c=st.columns(3); districts=a.multiselect('University (district)',list(LABELS.values()),list(LABELS.values()),key='districts'); yr=b.slider('Year range',years[0],years[-1],(years[0],years[-1]),key='years'); ind=c.multiselect('Business type',industries,industries,key='industry')
    if not districts or not ind: st.warning('Select at least one district and business type.'); return
    d=yearly(ev[ev.industry.isin(ind)],years); d=d[d.District.isin(districts)&d.Year.between(*yr)]
    g=d.groupby('District',sort=False).agg(Years=('open_rate','count'),avg_open=('open_rate','mean'),median_open=('open_rate','median'),avg_close=('close_rate','mean'),median_close=('close_rate','median'),total_open=('open_n','sum'),total_close=('close_n','sum'),net=('net_n','sum')).reset_index()
    for col,row in zip(st.columns(len(g)),g.itertuples()):
        col.metric(row.District,f'{row.net:+,}'); col.caption(f'Avg. opening {row.avg_open:.2%} · closure {row.avg_close:.2%}')
    a,b=st.columns(2)
    for col,m,title in [(a,'open_rate','1. Opening Rate Comparison'),(b,'close_rate','2. Closure Rate Comparison')]:
        with col:
            fig=px.line(d,x='Year',y=m,color='District',markers=True,color_discrete_map=DC,title=title); fig.update_yaxes(tickformat='.0%'); chart(fig)
    a,b=st.columns(2)
    with a:
        fig=px.bar(g,x='District',y=['avg_open','avg_close'],barmode='group',title='3. Average Opening vs. Closure Rate',color_discrete_sequence=['#2A9D8F','#E76F51']); fig.update_yaxes(tickformat='.0%'); chart(fig)
    with b: chart(px.bar(g,x='District',y='net',color='District',color_discrete_map=DC,title='5. Cumulative Net Change Comparison'))
    chart(px.bar(d,x='Year',y='net_n',color='District',barmode='group',color_discrete_map=DC,title='4. Net Change (Openings − Closures)'))
    st.subheader('Group summary table'); st.dataframe(g.style.format({c:'{:.2%}' for c in ['avg_open','median_open','avg_close','median_close']}),hide_index=True); st.download_button('CSV',g.to_csv(index=False).encode('utf-8-sig'),'data1_summary.csv')
    st.subheader('Descriptive findings'); st.markdown('**Did the Ewha district decline faster?**')
    st.write('Question: Did the Ewha district decline faster than the other two districts? Compare opening and closure rates, and openings minus closures. Counts are affected by district size.')
    st.write('Why it matters: Falling opening rates or rising closure rates may indicate decline. Differences may motivate investigation of rent, foot traffic or policy; these descriptive results do not establish causation.')
    st.write('Next analysis: Identify negative net-change years and large rate gaps as reference years for road-view image analysis.')
    st.caption('The original research question mentions 2008–2026, but the original configuration starts in 2015. This app retains the configured start year.')


def ai_tab():
    st.header("AI · Responsible AI use")
    st.subheader("Ethics statement")
    st.write('We understand the rules on data and AI use for this project, including following the license and privacy rules of every dataset we used, understanding all of our code, and knowing that presenting AI output as our own work may be academic misconduct. We certify that we have followed all of them. Any violation is our responsibility, and we agree to receive an F in this course if we have not.')
    st.caption("Original R project signatures (not new consent for this conversion).")
    st.dataframe(pd.DataFrame({'Member': ['강민경', '구가현', '김지유', '서은서', '조가희'], 'Original status': ['Pending', 'Pending', 'Signed', 'Signed', 'Signed']}),hide_index=True)
    st.subheader("What AI did and what we did")
    st.dataframe(pd.DataFrame({'Tab': ['Shoe Search', 'Explain PCA', 'Our Shoes', 'Data 1'], 'What AI did': ['Claude (Anthropic) drafted the R code: image preprocessing, PCA via eigen-decomposition, projection, top-5 search and the result UI.', 'Claude drafted the six-step visualisation code (mean image, difference map, score map, eigenshoes, scores, rebuild) and the LOO-accuracy plot.', 'Claude drafted the gallery / filter / result code and the file-name parser.', 'Claude built the data-loading structure, R-based calculations and statistics, dashboard layout, column mapping, and preprocessing.'], 'What we did': ['TODO', 'Reviewed and refined the PCA visualisations, removed unnecessary and redundant elements, and improved the step-by-step explanations and layout.', 'TODO', 'We proposed which values to use, reviewed the visualizations produced by the R code, and suggested more meaningful statistical approaches based on what we saw. We then connected our dataset to our research questions and interpreted the results. We also discussed how these findings could be applied in future research.']}),hide_index=True)
    st.info("ChatGPT converted the supplied R Shiny code into Python Streamlit. Team verification is pending.")
    st.subheader("Reflection")
    for name,reflection in [('강민경', 'TODO'), ('구가현', 'TODO'), ('김지유', 'AI was most helpful with the implementation side of our project. \n                                                              Claude quickly wrote the code and completed the data-loading structure, configuration, calculations, and UI. \n                                                              Without Claude, we would not have been able to build a website of this quality within the limited time. \n                                                              Our role was mostly to review the code written by the AI, suggest better directions, and analyze the results.AI also had clear limitations. \n                                                              In places where it judged itself to be uncertain, it added validation code that was actually unnecessary, so we ended up removing it to keep the app simple. \n                                                              In addition, AI did not understand the larger context our work fit into. \n                                                              We had to connect our dataset to our research questions ourselves, interpret the results, and think about how those results could be used in future research. \n                                                              What I learned is that AI is a powerful tool for building things and speeding up the work, but the judgment about what to measure and what the results mean is still up to us.'), ('서은서', 'My role was to review and improve the Explain PCA tab. \n                                Since I was new to R Shiny, it took me a long time to understand and change the code. \n                                When I did not know how to write or change some parts of the code, AI helped me by explaining the code and showing me how to modify it. \n                                Through this process, I realized that AI was much better at coding than I had expected.\n\n                                However, AI was not always good at deciding what information was useful.\n                                For example, the Explain PCA tab used 0.05 as a threshold without a clear reason, so I removed that part.\n                                I also removed some unnecessary graphs and improved the explanations.\n                                Through this experience, I learned that AI is good at writing code, but we still need to check its work and make our own decisions.'), ('조가희', 'I used AI mainly for three things: working with Git and GitHub (branching, pulling the latest main, resolving merge conflicts, and opening pull requests), writing and modifying R Shiny code for the Data 1 tab, and drafting and translating the analysis text into English. It was most helpful for Git, which I was not familiar with. It explained what each command and error message meant, so I could get my work onto the right branch instead of getting stuck.\n\nHowever, AI also made mistakes that I would have missed if I had trusted it blindly. When drafting my pull request, it filled in test results it had never actually run, and it added its own interpretation of the analysis that I had not asked for. This taught me that AI output is a draft, not a result. From now on, I will run any code it suggests myself, check the output in the app, and only write down results I have verified.')]:
        with st.expander(name): st.write(reflection)


st.title("👟 InSighters")
tabs=st.tabs(["Shoe Search","Explain PCA","Our Shoes","Data 1","AI"])
try:
    meta_path=ROOT/'shoes_meta.csv'
    if not meta_path.exists(): raise FileNotFoundError('shoes_meta.csv')
    if not (ROOT/'shoes').is_dir(): raise FileNotFoundError('shoes/ folder')
    signature=(meta_path.stat().st_mtime_ns,tuple((f.name,f.stat().st_mtime_ns) for f in sorted((ROOT/'shoes').glob('*.png'))))
    p=load_pca(signature)
except Exception as e:
    for tab in tabs[:3]:
        with tab: st.warning(f'Could not load shoe data: {e}. Place shoes/ and shoes_meta.csv next to app.py.')
else:
    shoe_tabs(p,tabs)
with tabs[3]:
    try: data_tab()
    except Exception as e: st.error(f'Data 1 error: {e}')
with tabs[4]: ai_tab()
