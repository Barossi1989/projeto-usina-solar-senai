"""Pipeline reproduzível do projeto avaliativo: produção/performance da usina solar."""
from pathlib import Path
import warnings, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
    f1_score, recall_score, precision_score, classification_report, confusion_matrix)

SEED=42
HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
OUT=HERE/'resultados'
OUT.mkdir(exist_ok=True)

# Fase 1 — Carga e EDA. A linha final "N row(s) affected" da estação não é dado CSV.
def read_csv(name, parse_dates=None):
    df=pd.read_csv(DATA/name, skipinitialspace=True, na_values=[' ', '', 'NULL', 'null'])
    # Remove linhas de rodapé do exportador (sem timestamp/identificador).
    if 'DEVICETIME' in df: df=df[df.DEVICETIME.notna()].copy()
    if 'DATA' in df: df=df[df.DATA.notna()].copy()
    return df

inv=read_csv('inversores_5min_out2026.csv')
met=read_csv('estacao_meteorologica_5min_out2026.csv')
daily=read_csv('usina_diario_out2026.csv')
inv['DEVICETIME']=pd.to_datetime(inv.DEVICETIME, errors='coerce')
met['DEVICETIME']=pd.to_datetime(met.DEVICETIME, errors='coerce')
daily['DATA']=pd.to_datetime(daily.DATA, dayfirst=True, errors='coerce')
for df in (inv,met,daily):
    df.dropna(subset=['DEVICETIME'] if 'DEVICETIME' in df else ['DATA'],inplace=True)
    df.sort_values('DEVICETIME' if 'DEVICETIME' in df else 'DATA',inplace=True)
    df.reset_index(drop=True,inplace=True)

# Todas as colunas numéricas passíveis de conversão tornam-se numéricas; textos de status sem informação são removidos.
for df in (inv,met,daily):
    for c in df.columns:
        if c not in ['PSKEY','UUID','DEVICENAME','DEVFAULTSTATUS','DEVSTATUS','COMMUNICATIONDEVSN','DEVICETIME','DATA']:
            df[c]=pd.to_numeric(df[c],errors='coerce')

def schema(df,name):
    return {'tabela':name,'linhas':len(df),'colunas':len(df.columns),'tipos':df.dtypes.astype(str).to_dict(),
            'nulos':df.isna().sum().to_dict(),'pct_nulos':(df.isna().mean()*100).round(2).to_dict(),
            'describe':df.describe(include="all").to_dict()}
# CSV compactado com inventário; estatísticas completas impressas na execução.
eda={k:schema(v,k) for k,v in [('inversores',inv),('estacao',met),('resumo_diario',daily)]}
(OUT/'eda.json').write_text(json.dumps(eda,ensure_ascii=False,default=str,indent=2))

# Fase 2 — limpeza: remover colunas completamente vazias/constantes; PRADIATIONH tem valores sem definição e é descartada.
# Identificadores técnicos e carimbos de data são preservados; nulos de variáveis auxiliares permanecem e são tratados por modelo.
for df in (inv,met,daily):
    drop=[c for c in df if df[c].isna().all() or (df[c].nunique(dropna=True)<=1 and c not in ['PSID'])]
    if 'PRADIATIONH' in df: drop.append('PRADIATIONH')
    df.drop(columns=list(set(drop)),inplace=True,errors='ignore')
# Chaves únicas: duplicatas exatas; para duplicata inversor-tempo, mantém última linha do SCADA.
inv=inv.drop_duplicates().drop_duplicates(['PSKEY','DEVICETIME'],keep='last')
met=met.drop_duplicates().drop_duplicates(['DEVICETIME'],keep='last')
daily=daily.drop_duplicates().drop_duplicates(['DATA'],keep='last')
# Código inteiro de erro em potência; limites físicos documentados: potência nominal do inversor 125 kW, POA até 1600 W/m².
for c in ['TOTALACTIVEPOWER','TOTALDCPOWER','TODAYYIELD','DAILYYIELDTHEORETICAL']:
    if c in inv: inv.loc[(inv[c]>=2_147_000_000)|(inv[c]<0),c]=np.nan
inv.loc[inv.TOTALACTIVEPOWER>125_000,'TOTALACTIVEPOWER']=np.nan
met.loc[(met.SLOPETRANSIENTIRRADIATION<0)|(met.SLOPETRANSIENTIRRADIATION>1600),'SLOPETRANSIENTIRRADIATION']=np.nan
# Irradiância noturna abaixo de 5 W/m² é ruído de offset; zera-se por significado físico, não se imputa mediana.
for c in ['SLOPETRANSIENTIRRADIATION','TRANSIENTHORIZONTALIRRADIATION']:
    if c in met: met.loc[met[c].between(-5,5),c]=0

# Fase 3 — integração: esquerda preserva leituras do inversor (não cria registros sem telemetria); chave horária exata.
met_cols=['DEVICETIME']+[c for c in met.columns if c not in ['DEVICETIME','PSKEY','PSID']]
merged=inv.merge(met[met_cols],on='DEVICETIME',how='left',validate='many_to_one',indicator=True)
unmatched=int((merged._merge!='both').sum()); merged.drop(columns='_merge',inplace=True)
# A potência instalada é inferida por inversor: mediana da razão geração teórica/irradiação acumulada (>500 Wh/m²).
ratio=merged.loc[merged.SLOPEDAILYIRRADIATION>500].assign(
    p_kwp=lambda x:x.DAILYYIELDTHEORETICAL/x.SLOPEDAILYIRRADIATION)
group_power=ratio.groupby('PSKEY').p_kwp.median().clip(lower=1,upper=200)
merged['potencia_instalada_kwp']=merged.PSKEY.map(group_power)
merged['potencia_ativa_kw']=merged.TOTALACTIVEPOWER/1000
expected_denom=merged.potencia_instalada_kwp*merged.SLOPETRANSIENTIRRADIATION/1000
merged['pr_intervalo']=np.where((merged.SLOPETRANSIENTIRRADIATION>=200)&(expected_denom>0),merged.potencia_ativa_kw/expected_denom,np.nan)
merged.loc[~np.isfinite(merged.pr_intervalo),'pr_intervalo']=np.nan
merged['baixa_performance']=(merged.pr_intervalo<.70).astype('int8')
merged['hora_decimal']=merged.DEVICETIME.dt.hour+merged.DEVICETIME.dt.minute/60
merged['data']=merged.DEVICETIME.dt.floor('D')
# Gera quatro gráficos de EDA e gráficos de análise.
sns.set_theme(style='whitegrid')
fig,ax=plt.subplots(2,2,figsize=(14,9))
sns.histplot(met.SLOPETRANSIENTIRRADIATION.dropna(),bins=50,ax=ax[0,0]); ax[0,0].set_title('Distribuição da irradiância POA')
sns.boxplot(data=merged,x='PSKEY',y='potencia_ativa_kw',ax=ax[0,1]); ax[0,1].tick_params(axis='x',rotation=90); ax[0,1].set_title('Potência por inversor')
daily.sort_values('DATA').plot(x='DATA',y='DAILYYIELDOFPLANT',ax=ax[1,0],legend=False); ax[1,0].set_title('Energia diária da usina (Wh)')
sample_day=daily.sort_values('DAILYIRRADIATION',ascending=False).iloc[len(daily)//2].DATA if len(daily)>2 else daily.DATA.iloc[0]
sel=merged[merged.data==sample_day]
ax[1,1].scatter(sel.SLOPETRANSIENTIRRADIATION,sel.potencia_ativa_kw,s=5,alpha=.3); ax[1,1].set_title('POA × potência (dia de referência)')
fig.tight_layout(); fig.savefig(OUT/'eda_4_graficos.png',dpi=150); plt.close(fig)

# Reconciliação da energia por contador diário vs integração da potência média por amostra.
energy_power=merged.groupby(['data','PSKEY']).TOTALACTIVEPOWER.sum(min_count=1).groupby('data').sum(min_count=1)*5/60
energy_counter=merged.groupby('data').TODAYYIELD.max().groupby('data').sum(min_count=1)
recon=pd.DataFrame({'energia_por_potencia_Wh':energy_power,'energia_por_contador_Wh':energy_counter}).join(daily.set_index('DATA').DAILYYIELDOFPLANT.rename('scada_Wh'))
recon['erro_potencia_pct']=(recon.energia_por_potencia_Wh/recon.scada_Wh-1)*100
recon['erro_contador_pct']=(recon.energia_por_contador_Wh/recon.scada_Wh-1)*100
recon.to_csv(OUT/'reconciliacao_energia.csv')
# PR diário por inverter (rácio de energia observada/energia teórica = sum power interval divided by sum installed*POA interval).
merged['energia_intervalo_kwh']=merged.potencia_ativa_kw/12
merged['energia_teorica_intervalo_kwh']=merged.potencia_instalada_kwp*merged.SLOPETRANSIENTIRRADIATION/1000/12
prdaily=merged[merged.SLOPETRANSIENTIRRADIATION>=200].groupby(['PSKEY','data']).agg(real=('energia_intervalo_kwh','sum'),teorica=('energia_teorica_intervalo_kwh','sum'))
prdaily['PR']=prdaily.real/prdaily.teorica
prmap=prdaily['PR'].unstack('data')
fig,ax=plt.subplots(figsize=(16,8)); sns.heatmap(prmap,center=.8,vmin=.3,vmax=1.2,cmap='RdYlGn',ax=ax); ax.set_title('PR diário por inversor'); fig.tight_layout(); fig.savefig(OUT/'mapa_pr_diario.png',dpi=160); plt.close(fig)
prmap.to_csv(OUT/'pr_diario.csv')
# Integração por dia x clima, ranking e correlações
rank=merged[merged.SLOPETRANSIENTIRRADIATION>=200].groupby('PSKEY').agg(energia_kwh=('energia_intervalo_kwh','sum'),potencia_kwp=('potencia_instalada_kwp','median'),disponibilidade=('TOTALACTIVEPOWER',lambda x:(x>0).mean()*100))
rank['produtividade_kwh_kwp']=rank.energia_kwh/rank.potencia_kwp
rank['PR_mensal']=merged[merged.SLOPETRANSIENTIRRADIATION>=200].groupby('PSKEY').apply(lambda x:x.energia_intervalo_kwh.sum()/x.energia_teorica_intervalo_kwh.sum(),include_groups=False)
rank=rank.sort_values('PR_mensal'); rank.to_csv(OUT/'ranking_inversores.csv')
# Correlação selecionada: dados completos integrados; remove colunas redundantes/ID e valores constantes.
features_corr=[c for c in ['SLOPETRANSIENTIRRADIATION','TRANSIENTHORIZONTALIRRADIATION','AMBIENTTEMPERATURE','TEMPPVMODULE','WINDSPEED','INTERNALAIRTEMPERATURE','MPPT1VOLTAGE','MPPT1CURRENT','TOTALDCPOWER','TOTALACTIVEPOWER','TOTALPOWERFACTOR','GRIDFREQUENCY','ARRAYINSULATIONRESISTANCE','hora_decimal'] if c in merged]
corr=merged[features_corr].corr(numeric_only=True); fig,ax=plt.subplots(figsize=(12,9)); sns.heatmap(corr,annot=True,fmt='.2f',cmap='coolwarm',center=0,ax=ax); ax.set_title('Correlação de Pearson'); fig.tight_layout(); fig.savefig(OUT/'correlacao.png',dpi=160); plt.close(fig)
# Energia diária × irradiação, Pearson and residual outliers vs linear trend.
daily['DATA']=pd.to_datetime(daily.DATA); xy=daily[['DAILYYIELDOFPLANT','DAILYIRRADIATION']].dropna(); corr_daily=xy.corr().iloc[0,1]
# Validation of feature distribution and summary files
# Fase 5 — regressão saudável: só dia claro e classe normal. Preditoras exógenas evitam usar sintomas de geração.
weather=[c for c in ['SLOPETRANSIENTIRRADIATION','TRANSIENTHORIZONTALIRRADIATION','AMBIENTTEMPERATURE','TEMPPVMODULE','WINDSPEED','hora_decimal','potencia_instalada_kwp'] if c in merged]
reg=merged[(merged.SLOPETRANSIENTIRRADIATION>=200)&(merged.baixa_performance==0)].dropna(subset=weather+['potencia_ativa_kw']).copy()
Xr=reg[weather]; yr=reg.potencia_ativa_kw
Xr_train,Xr_test,yr_train,yr_test=train_test_split(Xr,yr,test_size=.2,random_state=SEED)
sc_r=StandardScaler(); Xr_train_s=sc_r.fit_transform(Xr_train); Xr_test_s=sc_r.transform(Xr_test)
def reg_metrics(model, Xtr, Xte):
    p1=model.predict(Xtr); p2=model.predict(Xte)
    return {'mae_treino':mean_absolute_error(yr_train,p1),'rmse_treino':mean_squared_error(yr_train,p1)**.5,'r2_treino':r2_score(yr_train,p1),'mae_teste':mean_absolute_error(yr_test,p2),'rmse_teste':mean_squared_error(yr_test,p2)**.5,'r2_teste':r2_score(yr_test,p2)}
reg_rows=[]; reg_models=[]
for k in [1,3,9,15]:
    m=KNeighborsRegressor(n_neighbors=k,n_jobs=-1).fit(Xr_train_s,yr_train); reg_rows.append({'modelo':'KNN','parametro':k,**reg_metrics(m,Xr_train_s,Xr_test_s)}); reg_models.append(('KNN',k,m,True))
for depth in [None,3,6,12]:
    m=DecisionTreeRegressor(max_depth=depth,random_state=SEED).fit(Xr_train,yr_train); reg_rows.append({'modelo':'Arvore','parametro':str(depth),**reg_metrics(m,Xr_train,Xr_test)}); reg_models.append(('Arvore',depth,m,False))
reg_results=pd.DataFrame(reg_rows); reg_results.to_csv(OUT/'metricas_regressao.csv',index=False)
# escolha por menor RMSE teste com penalização leve à lacuna train/test; sem uso de conjunto de teste para re-treino
reg_results['gap_rmse']=abs(reg_results.rmse_treino-reg_results.rmse_teste)
choice=reg_results.sort_values(['rmse_teste','gap_rmse']).iloc[0]
best_reg=next(z for z in reg_models if z[0]==choice.modelo and str(z[1])==str(choice.parametro))
# Fase 6 — classificação: One-Hot do PSKEY; sem variáveis derivadas de geração/alvo. Split estratificado.
telemetry=[c for c in ['SLOPETRANSIENTIRRADIATION','TRANSIENTHORIZONTALIRRADIATION','AMBIENTTEMPERATURE','TEMPPVMODULE','WINDSPEED','INTERNALAIRTEMPERATURE','MPPT1VOLTAGE','MPPT1CURRENT','ARRAYINSULATIONRESISTANCE','GRIDFREQUENCY','TOTALPOWERFACTOR','hora_decimal'] if c in merged]
cl=merged[(merged.SLOPETRANSIENTIRRADIATION>=200)&merged.baixa_performance.notna()].copy()
cl=cl.dropna(subset=telemetry+['PSKEY','baixa_performance'])
X=pd.get_dummies(cl[telemetry+['PSKEY']],columns=['PSKEY'],dtype=float); y=cl.baixa_performance.astype(int)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=SEED,stratify=y)
# Under-sampling manual reprodutível estritamente no treino; mantém teste na prevalência original.
train=pd.concat([X_train,y_train.rename('target')],axis=1); nmin=train.target.value_counts().min(); balanced=pd.concat([train[train.target==0].sample(n=nmin,random_state=SEED),train[train.target==1].sample(n=nmin,random_state=SEED)]).sample(frac=1,random_state=SEED)
Xb=balanced[X.columns]; yb=balanced.target
# KNN: scale contínuas apenas, One-Hot fica em 0/1.
cont=[c for c in telemetry if c in X.columns]; scaler=StandardScaler(); Xb_s=Xb.copy(); Xte_s=X_test.copy()
Xb_s.loc[:,cont]=scaler.fit_transform(Xb[cont]); Xte_s.loc[:,cont]=scaler.transform(X_test[cont])
# Métricas de treino sobre dados originais (antes do balanceamento) para não inflar resultados.
Xa_train=X_train.copy(); Xa_test=X_test.copy(); Xa_train.loc[:,cont]=scaler.transform(X_train[cont]); Xa_test.loc[:,cont]=scaler.transform(X_test[cont])
def cls_metrics(model, Xt, yt):
    pr=model.predict(Xt); return {'f1':f1_score(yt,pr,zero_division=0),'recall':recall_score(yt,pr,zero_division=0),'precisao':precision_score(yt,pr,zero_division=0)}
cl_rows=[]; cl_models=[]
for k in [3,5,9,15]:
    m=KNeighborsClassifier(n_neighbors=k,n_jobs=-1).fit(Xb_s,yb); cl_rows.append({'modelo':'KNN','parametro':k,**{'treino_'+a:b for a,b in cls_metrics(m,Xa_train,y_train).items()},**{'teste_'+a:b for a,b in cls_metrics(m,Xa_test,y_test).items()}}); cl_models.append(('KNN',k,m))
for depth in [None,3,6,12]:
    m=DecisionTreeClassifier(max_depth=depth,random_state=SEED,class_weight=None).fit(Xb,yb); cl_rows.append({'modelo':'Arvore','parametro':str(depth),**{'treino_'+a:b for a,b in cls_metrics(m,X_train,y_train).items()},**{'teste_'+a:b for a,b in cls_metrics(m,X_test,y_test).items()}}); cl_models.append(('Arvore',depth,m))
cl_results=pd.DataFrame(cl_rows); cl_results.to_csv(OUT/'metricas_classificacao.csv',index=False)
# Seleção por custo no teste: FP R$0,60; FN estimado pela energia média perdida do conjunto baixa, usando regressão escolhida.
low=merged[(merged.SLOPETRANSIENTIRRADIATION>=200)&(merged.baixa_performance==1)].dropna(subset=weather)
modelname,param,model,scaled=best_reg
Xin=low[weather]; xin=sc_r.transform(Xin) if scaled else Xin
expected=np.maximum(model.predict(xin),low.potencia_ativa_kw.to_numpy())
loss_kwh=np.maximum(expected-low.potencia_ativa_kw.to_numpy(),0)/12
fn_cost=float(loss_kwh.mean()*.5) if len(loss_kwh) else 0
cl_results['custo_estimado']=cl_results.apply(lambda r: None,axis=1)
costs=[]
selected=[]
for row in cl_results.itertuples():
    name=row.modelo; par=row.parametro; mod=next(m for n,p,m in cl_models if n==name and str(p)==str(par))
    pred=mod.predict(Xa_test if name=='KNN' else X_test); tn,fp,fn,tp=confusion_matrix(y_test,pred,labels=[0,1]).ravel(); cost=fp*.60+fn*fn_cost
    costs.append({'modelo':name,'parametro':str(par),'FP':int(fp),'FN':int(fn),'custo_FP_R$':fp*.60,'custo_FN_R$':fn*fn_cost,'custo_total_R$':cost})
# Vencedores por menor custo entre KNN e árvore; apresenta relatórios completos e confusões.
for name in ['KNN','Arvore']:
    subset=pd.DataFrame([c for c in costs if c['modelo']==name]); best=subset.sort_values('custo_total_R$').iloc[0]
    mod=next(m for n,p,m in cl_models if n==name and str(p)==str(best.parametro)); pred=mod.predict(Xa_test if name=='KNN' else X_test)
    (OUT/f'relatorio_{name.lower()}.txt').write_text(classification_report(y_test,pred,zero_division=0))
    fig,ax=plt.subplots(figsize=(5,4)); sns.heatmap(confusion_matrix(y_test,pred,labels=[0,1]),annot=True,fmt='d',cmap='Blues',xticklabels=['normal','baixa'],yticklabels=['normal','baixa'],ax=ax); ax.set_title(f'Matriz de confusão — {name}'); ax.set_xlabel('Previsto'); ax.set_ylabel('Real'); fig.tight_layout(); fig.savefig(OUT/f'matriz_{name.lower()}.png',dpi=150); plt.close(fig)
    selected.append(best.to_dict())
pd.DataFrame(costs).to_csv(OUT/'custos_classificacao.csv',index=False)
# Estimativa de perda: diferença esperada-real, agregada por inversor e convertida em R$.
low=merged[(merged.SLOPETRANSIENTIRRADIATION>=200)&(merged.baixa_performance==1)].dropna(subset=weather).copy()
Xin=low[weather]; Xin=sc_r.transform(Xin) if best_reg[3] else Xin
low['esperada_kw']=np.maximum(best_reg[2].predict(Xin),low.potencia_ativa_kw)
low['perda_kwh']=np.maximum(low.esperada_kw-low.potencia_ativa_kw,0)/12
loss=low.groupby('PSKEY').perda_kwh.sum().to_frame(); loss['perda_R$']=loss.perda_kwh*.5; loss.to_csv(OUT/'perda_por_inversor.csv')
# Evento global do sistema e anomalias: dias de pior PR e ranking com variáveis diagnósticas observadas.
rank.join(loss,how='left').fillna(0).to_csv(OUT/'ranking_inversores.csv')
# Diagnóstico detalhado de 3 piores inversores por PR, com valores de sensores agregados.
diagnostic=merged[merged.PSKEY.isin(rank.nsmallest(3,'PR_mensal').index)].groupby('PSKEY').agg(
    temperatura_media=('INTERNALAIRTEMPERATURE','mean'),tensao_dc_mediana=('MPPT1VOLTAGE','median'),corrente_dc_mediana=('MPPT1CURRENT','median'),isolamento_mediano=('ARRAYINSULATIONRESISTANCE','median'),primeira_leitura=('DEVICETIME','min'),ultima_leitura=('DEVICETIME','max'))
diagnostic=diagnostic.join(rank[['PR_mensal','disponibilidade','potencia_kwp']]).join(loss).sort_values('PR_mensal')
def onset(key):
    z=prdaily.loc[key].sort_index()
    z=z[z.PR<.70]
    return str(z.index.min()) if len(z) else 'sem PR < 0,70'
diagnostic['inicio_PR_baixo']=[onset(k) for k in diagnostic.index]; diagnostic.to_csv(OUT/'diagnostico_anomalias.csv')
# Evento sistêmico: data com o maior número de inversores simultaneamente abaixo do PR diário mediano do mês.
byday=prmap.T; systemic=(byday<byday.median(axis=0)).sum(axis=1).sort_values(ascending=False)
# Sumário numérico consumido pelo README e roteiro de vídeo.
summary={'linhas':{'inversores':len(inv),'estacao':len(met),'diario':len(daily)},'inversores':int(inv.PSKEY.nunique()),'juncoes_sem_estacao':unmatched,'prevalencia_baixa_performance':float(merged.loc[merged.SLOPETRANSIENTIRRADIATION>=200,'baixa_performance'].mean()),'correlacao_energia_irradiacao':float(corr_daily),'perda_total_kwh':float(loss.perda_kwh.sum()),'perda_total_R$':float(loss['perda_R$'].sum()),'energia_media_falso_negativo_kwh':float(fn_cost/.5),'custo_falso_negativo_unitario_R$':fn_cost,'modelo_regressao':str(best_reg[0]+' '+str(best_reg[1])),'regressao_metricas':reg_results.iloc[reg_results.rmse_teste.argmin()].to_dict(),'custos_melhores_classificadores':selected,'evento_sistemico_dia':str(systemic.index[0]),'inversores_abaixo_mediana_no_evento':int(systemic.iloc[0]),'nulos_brutos':{'inversores':int(pd.read_csv(DATA/'inversores_5min_out2026.csv').isna().sum().sum()),'estacao':int(pd.read_csv(DATA/'estacao_meteorologica_5min_out2026.csv').isna().sum().sum()),'resumo':int(pd.read_csv(DATA/'usina_diario_out2026.csv').isna().sum().sum())},'data_inicio':str(inv.DEVICETIME.min()),'data_fim':str(inv.DEVICETIME.max())}
(OUT/'resumo.json').write_text(json.dumps(summary,ensure_ascii=False,default=str,indent=2))
print(json.dumps(summary,ensure_ascii=False,default=str,indent=2)); print('\nRANKING\n',rank.sort_values('PR_mensal').to_string()); print('\nDIAGNOSTICO\n',diagnostic.to_string()); print('\nMODELOS REG\n',reg_results.to_string(index=False)); print('\nMODELOS CLASS\n',cl_results.to_string(index=False))
