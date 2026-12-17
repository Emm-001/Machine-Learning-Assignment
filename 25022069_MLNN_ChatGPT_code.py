import argparse, os, json, warnings, time
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV, cross_validate
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
 roc_auc_score, average_precision_score, confusion_matrix, ConfusionMatrixDisplay,
 RocCurveDisplay, PrecisionRecallDisplay, roc_curve, precision_recall_curve, log_loss)
from sklearn.inspection import permutation_importance
from sklearn.base import clone
from scipy.stats import randint, uniform, loguniform
import joblib, sklearn, matplotlib, scipy
warnings.filterwarnings("ignore")
FEATURES=['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age']
TARGET='Outcome'
SEEDS=[42,7,21]
SPLITS=[0.2,0.3]
SCORING={'accuracy':'accuracy','precision':'precision','recall':'recall','f1':'f1','roc_auc':'roc_auc','average_precision':'average_precision'}
def load_clean(path):
    d=pd.read_csv(path)
    return d[FEATURES], d[TARGET].astype(int)
def metric_dict(y, pred, prob):
    return {'accuracy':accuracy_score(y,pred),'precision':precision_score(y,pred,zero_division=0),
      'recall':recall_score(y,pred,zero_division=0),'f1':f1_score(y,pred,zero_division=0),
      'roc_auc':roc_auc_score(y,prob),'average_precision':average_precision_score(y,prob),
      'tn':int(confusion_matrix(y,pred,labels=[0,1])[0,0]),'fp':int(confusion_matrix(y,pred,labels=[0,1])[0,1]),
      'fn':int(confusion_matrix(y,pred,labels=[0,1])[1,0]),'tp':int(confusion_matrix(y,pred,labels=[0,1])[1,1])}
def pipe(est):
    return Pipeline([('imputer',SimpleImputer(strategy='median',add_indicator=True)),('model',est)])
def plot_cm(y,pred,title,path):
    fig,ax=plt.subplots(figsize=(5,4)); ConfusionMatrixDisplay.from_predictions(y,pred,labels=[0,1],display_labels=['No diabetes','Diabetes'],cmap='Blues',ax=ax,colorbar=False)
    ax.set_title(title); fig.tight_layout(); fig.savefig(path,dpi=160); plt.close(fig)
def plot_roc_pr(y,prob,title,folder,tag):
    fig,ax=plt.subplots(figsize=(5,4)); RocCurveDisplay.from_predictions(y,prob,ax=ax); ax.set_title(title+' - ROC'); fig.tight_layout(); fig.savefig(os.path.join(folder,tag+'_roc.png'),dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(5,4)); PrecisionRecallDisplay.from_predictions(y,prob,ax=ax); ax.set_title(title+' - Precision-Recall'); fig.tight_layout(); fig.savefig(os.path.join(folder,tag+'_pr.png'),dpi=160); plt.close(fig)
def run(model_name, data_path, outdir=None):
    X,y=load_clean(data_path); outdir=outdir or ('ChatGPT_RF_Charts' if model_name=='rf' else 'ChatGPT_XGB_Charts'); os.makedirs(outdir,exist_ok=True)
    log=[]; perf=[]; best_primary={}; rf_tuning=[]
    for test_size in SPLITS:
      for seed in SEEDS:
        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test_size,random_state=seed,stratify=y)
        cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=seed)
        if model_name=='rf':
          base_est=RandomForestClassifier(n_estimators=300,random_state=seed)
          space={'model__n_estimators':randint(50,151),'model__max_depth':[None,3,5,7,10,15,20,30],
            'model__min_samples_split':randint(2,21),'model__min_samples_leaf':randint(1,16),
            'model__max_features':['sqrt','log2',None,0.5,0.75],'model__class_weight':[None,'balanced','balanced_subsample'],
            'model__criterion':['gini','entropy','log_loss'],'model__bootstrap':[True,False],
            'model__ccp_alpha':loguniform(1e-6,1e-1)}
        else:
          from xgboost import XGBClassifier
          base_est=XGBClassifier(random_state=seed, n_jobs=1)
          pos=float((ytr==0).sum()/max(1,(ytr==1).sum()))
          space={'model__n_estimators':randint(50,201),'model__learning_rate':loguniform(0.005,0.3),
            'model__max_depth':randint(2,9),'model__min_child_weight':loguniform(0.1,20),
            'model__gamma':uniform(0,5),'model__subsample':uniform(0.5,0.5),
            'model__colsample_bytree':uniform(0.5,0.5),'model__reg_alpha':loguniform(1e-5,10),
            'model__reg_lambda':loguniform(1e-3,100),'model__scale_pos_weight':uniform(max(0.1,pos*0.5),max(0.1,pos*1.5))}
        for kind in ['baseline','tuned']:
          tag=f'{model_name}_{kind}_s{int((1-test_size)*100)}_seed{seed}'
          if kind=='baseline':
            est=pipe(clone(base_est)); est.fit(Xtr,ytr); fitted=est
            cvres=cross_validate(est,Xtr,ytr,cv=cv,scoring=SCORING,n_jobs=1,return_train_score=False)
            params=est.named_steps['model'].get_params()
          else:
            search=RandomizedSearchCV(pipe(clone(base_est)),space,n_iter=40,scoring=SCORING,refit='roc_auc',
               cv=cv,random_state=seed,n_jobs=1,return_train_score=True,error_score='raise')
            search.fit(Xtr,ytr); fitted=search.best_estimator_; params=search.best_params_
            cvres=search.cv_results_
            if model_name=='rf' and seed==42 and test_size==0.2:
              vals=[]
              for i,par in enumerate(search.cv_results_['params']):
                row={'candidate':i,'mean_cv_roc_auc':search.cv_results_['mean_test_roc_auc']}
                vals.append({'candidate':i,'mean_cv_roc_auc':float(search.cv_results_['mean_test_roc_auc'][i]),**par})
              rf_tuning=vals
          pred=fitted.predict(Xte); prob=fitted.predict_proba(Xte)[:,1]; met=metric_dict(yte,pred,prob)
          row={'model':model_name.upper(),'kind':kind,'test_fraction':test_size,'train_fraction':1-test_size,'seed':seed,**met}
          perf.append(row)
          cv_summary={}
          if kind=='baseline':
            for k in SCORING: cv_summary['cv_'+k+'_mean']=float(np.mean(cvres['test_'+k]))
          else:
            for k in SCORING: cv_summary['cv_'+k+'_mean']=float(search.cv_results_['mean_test_'+k][search.best_index_])
          log.append({**row,**cv_summary,'parameters':json.dumps(params,default=str)})
          if seed==42:
            plot_cm(yte,pred,f'{model_name.upper()} {kind} {int((1-test_size)*100)}:{int(test_size*100)}',os.path.join(outdir,tag+'_cm.png'))
            plot_roc_pr(yte,prob,f'{model_name.upper()} {kind} {int((1-test_size)*100)}:{int(test_size*100)}',outdir,tag)
            if kind=='tuned':
              best_primary[(test_size,kind)]=(fitted,Xtr,Xte,ytr,yte,prob,pred,tag,params)
              imp=fitted.named_steps['model'].feature_importances_
              names=FEATURES+[f'{f}_missing' for f in FEATURES if Xtr[f].isna().any()]
              names=names[:len(imp)]
              fig,ax=plt.subplots(figsize=(8,5)); pd.Series(imp,index=names).sort_values().plot.barh(ax=ax); ax.set_title(f'{model_name.upper()} model feature importance (test split seed 42, {int((1-test_size)*100)}: {int(test_size*100)})'); ax.set_xlabel('Importance'); fig.tight_layout(); fig.savefig(os.path.join(outdir,tag+'_model_importance.png'),dpi=160); plt.close(fig)
              pi=permutation_importance(fitted,Xte,yte,n_repeats=20,random_state=42,scoring='roc_auc',n_jobs=1)
              fig,ax=plt.subplots(figsize=(8,5)); pd.Series(pi.importances_mean,index=FEATURES).sort_values().plot.barh(ax=ax); ax.set_title(f'{model_name.upper()} permutation importance (test ROC-AUC)'); ax.set_xlabel('Mean decrease in ROC-AUC'); fig.tight_layout(); fig.savefig(os.path.join(outdir,tag+'_permutation_importance.png'),dpi=160); plt.close(fig)
              if model_name=='xgb':
                Xa,Xv,ya,yv=train_test_split(Xtr,ytr,test_size=0.2,random_state=42,stratify=ytr)
                med=SimpleImputer(strategy='median',add_indicator=True)
                from xgboost import XGBClassifier
                xx=clone(fitted.named_steps['model'])
                xx.set_params(n_estimators=500, eval_metric=['logloss','auc'], early_stopping_rounds=30)
                curve_pipe=Pipeline([('imputer',med),('model',xx)])
                Xa_i=curve_pipe.named_steps['imputer'].fit_transform(Xa); Xv_i=curve_pipe.named_steps['imputer'].transform(Xv)
                curve_pipe.named_steps['model'].fit(Xa_i,ya,eval_set=[(Xa_i,ya),(Xv_i,yv)],verbose=False)
                ev=curve_pipe.named_steps['model'].evals_result()
                for metric in ['logloss','auc']:
                  fig,ax=plt.subplots(figsize=(6,4)); ax.plot(ev['validation_0'][metric],label='Training'); ax.plot(ev['validation_1'][metric],label='Validation'); ax.set_title(f'XGBoost {metric} by boosting round'); ax.set_xlabel('Boosting round'); ax.set_ylabel(metric); ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(outdir,f'xgb_{metric}_learning_curve.png'),dpi=160); plt.close(fig)
    perfdf=pd.DataFrame(perf); logdf=pd.DataFrame(log)
    prefix='chatgpt_rf' if model_name=='rf' else 'chatgpt_xgb'
    perfdf.to_csv(prefix+'_performance.csv',index=False); logdf.to_csv(prefix+'_experiment_log.csv',index=False)
    item=best_primary.get((0.2,'tuned'))
    if item:
      fitted,Xtr,Xte,ytr,yte,prob,pred,tag,params=item
      joblib.dump(fitted,'chatgpt_random_forest_model.joblib' if model_name=='rf' else 'chatgpt_xgboost_model.joblib')
      with open(prefix+'_parameters.json','w') as f: json.dump(params,f,indent=2,default=str)
      med=fitted.named_steps['imputer']
      expected=Xtr.median().to_numpy(dtype=float)
      actual=med.statistics_
      assert np.allclose(actual,expected,equal_nan=True), 'Imputer medians do not match training medians'
      fresh=joblib.load('chatgpt_random_forest_model.joblib' if model_name=='rf' else 'chatgpt_xgboost_model.joblib')
      p2=fresh.predict(Xte); q2=fresh.predict_proba(Xte)[:,1]
      cm=confusion_matrix(yte,p2,labels=[0,1]); tn,fp,fn,tp=cm.ravel(); total=tn+fp+fn+tp
      precision=tp/(tp+fp) if tp+fp else 0.0; recall=tp/(tp+fn) if tp+fn else 0.0
      f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
      m2={'accuracy':(tp+tn)/total,'precision':precision,'recall':recall,'f1':f1,
          'roc_auc':roc_auc_score(yte,q2),'average_precision':average_precision_score(yte,q2)}
      saved=perfdf[(perfdf.kind=='tuned')&(perfdf.seed==42)&(perfdf.test_fraction==0.2)].iloc[0]
      for k in ['accuracy','precision','recall','f1','roc_auc','average_precision']:
        assert np.isclose(m2[k],saved[k]), f'Metric mismatch {k}'
      assert len(Xtr.index.intersection(Xte.index))==0
      verification={'train_test_overlap_rows':int(len(Xtr.index.intersection(Xte.index))),
        'imputer_medians_match_training_medians':True,'fresh_prediction_metrics_match_saved_metrics':True,
        'recomputed_metrics':{k:float(m2[k]) for k in ['accuracy','precision','recall','f1','roc_auc','average_precision']}}
      with open(prefix+'_verification.json','w') as f: json.dump(verification,f,indent=2)
    if model_name=='rf' and rf_tuning:
      pd.DataFrame(rf_tuning).to_csv('chatgpt_rf_hyperparameter_cv.csv',index=False)
      tdf=pd.DataFrame(rf_tuning)
      for col in [c for c in tdf if c.startswith('model__')]:
        fig,ax=plt.subplots(figsize=(6,4)); label=col.replace('model__','')
        xx=pd.to_numeric(tdf[col],errors='coerce')
        if xx.notna().sum()>1 and xx.nunique()>1:
          ax.scatter(xx,tdf['mean_cv_roc_auc']); ax.set_xlabel(label); ax.set_ylabel('5-fold CV ROC-AUC')
        else:
          cats=tdf[col].astype(str); groups=[tdf.loc[cats==v,'mean_cv_roc_auc'].values for v in cats.unique()]
          ax.boxplot(groups,labels=list(cats.unique())); ax.set_xlabel(label); ax.set_ylabel('5-fold CV ROC-AUC'); ax.tick_params(axis='x',rotation=25)
        ax.set_title('RF validation ROC-AUC vs '+label); fig.tight_layout(); fig.savefig(os.path.join(outdir,'rf_tuning_'+label+'.png'),dpi=140); plt.close(fig)
    for metric in ['accuracy','precision','recall','f1','roc_auc','average_precision']:
      sub=perfdf[perfdf.seed==42]
      pivot=sub.pivot_table(index='test_fraction',columns='kind',values=metric)
      ax=pivot.plot(kind='bar',figsize=(6,4)); ax.set_title(f'{model_name.upper()} baseline vs tuned: {metric} (seed 42)'); ax.set_xlabel('Test fraction'); ax.set_ylabel(metric); ax.legend(title='Model'); plt.tight_layout(); plt.savefig(os.path.join(outdir,f'{metric}_baseline_vs_tuned.png'),dpi=150); plt.close()
      summ=perfdf[perfdf.kind=='tuned'].groupby('test_fraction')[metric].agg(['mean','std'])
      fig,ax=plt.subplots(figsize=(6,4)); ax.bar([str(int((1-x)*100))+':'+str(int(x*100)) for x in summ.index],summ['mean'],yerr=summ['std'],capsize=5); ax.set_title(f'{model_name.upper()} tuned split comparison: {metric}'); ax.set_xlabel('Train:test ratio'); ax.set_ylabel(metric+' (mean ± SD over seeds)'); fig.tight_layout(); fig.savefig(os.path.join(outdir,f'{metric}_split_ratio_comparison.png'),dpi=150); plt.close(fig)
    print(f'\n{model_name.upper()} performance saved to {prefix}_performance.csv')
    print(perfdf.to_string(index=False))
    if item: print('VERIFICATION:',json.dumps(verification,indent=2))
    print('Versions:',json.dumps({'python':__import__('sys').version.split()[0],'pandas':pd.__version__,'numpy':np.__version__,'scikit_learn':sklearn.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__,'xgboost':__import__('xgboost').__version__ if model_name=='xgb' else None}))
    return perfdf


"""Repair the uploaded clinical spreadsheet and write a model-ready CSV."""
import argparse, re
import numpy as np
import pandas as pd

FEATURES = ['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age']
ALIASES = {
 'pregnancies':'Pregnancies','glucose_level (mg/dl)':'Glucose','glucose':'Glucose',
 'blood pressure':'BloodPressure','bloodpressure':'BloodPressure','skin_thickness':'SkinThickness',
 'skin thickness':'SkinThickness','insulin (mu u/ml)':'Insulin','insulin':'Insulin','bmi':'BMI',
 'diabetes_pedigree_func':'DiabetesPedigreeFunction','diabetespedigreefunction':'DiabetesPedigreeFunction',
 'age':'Age','outcome / target':'Outcome','outcome':'Outcome','target':'Outcome'}
PLACEHOLDERS = {'','?','na','n/a','nan','none','null','missing','not available','zero'}

def parse_numeric(value):
    if pd.isna(value): return np.nan
    s = str(value).strip().lower().replace('"','').replace("'",'').replace(' ','')
    if s in PLACEHOLDERS: return np.nan
    s = s.replace(',', '.')
    match = re.search(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?', s)
    if not match: return np.nan
    try: return float(match.group())
    except ValueError: return np.nan

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',required=True); ap.add_argument('--output',default='chatgpt_cleaned_dataset.csv'); args=ap.parse_args()
    raw=pd.read_excel(args.data,header=None)
    header_idx=None
    for i,row in raw.iterrows():
        vals=[str(x).strip().lower() for x in row.tolist()]
        if 'pregnancies' in vals and any('outcome' in x for x in vals): header_idx=i; break
    if header_idx is None: raise ValueError('Could not identify the non-first-row header.')
    d=raw.iloc[header_idx+1:].copy(); d.columns=[str(x).strip() for x in raw.iloc[header_idx].tolist()]; d=d.dropna(how='all')
    d=d.rename(columns={c:ALIASES.get(str(c).strip().lower(),c) for c in d.columns})
    expected=FEATURES+['Outcome']; missing=[c for c in expected if c not in d.columns]
    if missing: raise ValueError(f'Missing required columns: {missing}')
    d=d[expected].copy(); source_rows=len(d); rawcopy=d.copy(); audit=[]
    unit_re=re.compile(r'(mg\s*/\s*dl|mmhg|kg\s*/\s*m2|mu\s*u\s*/\s*ml)',re.I)
    for c in FEATURES:
        vals=rawcopy[c]
        strings=vals.map(lambda x:isinstance(x,str))
        rawstr=vals.fillna('').astype(str)
        numeric_text=strings & vals.map(lambda x:pd.notna(parse_numeric(x)) if isinstance(x,str) else False)
        audit.append({'column':c,'issue':'numeric values stored as text','count':int(numeric_text.sum()),'action':'parsed to numeric'})
        audit.append({'column':c,'issue':'all text-formatted cells','count':int(strings.sum()),'action':'parsed valid numbers and converted placeholders to missing'})
        audit.append({'column':c,'issue':'units embedded in cells','count':int(rawstr.map(lambda x:bool(unit_re.search(x))).sum()),'action':'removed unit text; retained numeric value'})
        audit.append({'column':c,'issue':'decimal comma','count':int(rawstr.str.contains(',',regex=False).sum()),'action':'converted comma decimal to dot'})
        audit.append({'column':c,'issue':'stray quotes','count':int(rawstr.str.contains(r'["\']',regex=True).sum()),'action':'removed quotes'})
        audit.append({'column':c,'issue':'placeholder words/tokens','count':int(rawstr.str.strip().str.lower().isin(PLACEHOLDERS).sum()),'action':'converted to missing'})
        d[c]=vals.map(parse_numeric)
    bounds={'Pregnancies':(0,25),'Glucose':(0,600),'BloodPressure':(0,250),'SkinThickness':(0,100),'Insulin':(0,1500),'BMI':(0,100),'DiabetesPedigreeFunction':(0,20),'Age':(1,120)}
    for c,(lo,hi) in bounds.items():
        bad=d[c].notna() & ((d[c]<lo)|(d[c]>hi)); n=int(bad.sum()); d.loc[bad,c]=np.nan
        audit.append({'column':c,'issue':f'outside plausible range [{lo},{hi}]','count':n,'action':'set missing; row retained'})
    for c in ['Glucose','BloodPressure','SkinThickness','Insulin','BMI','Age']:
        zero=d[c].eq(0); n=int(zero.sum()); d.loc[zero,c]=np.nan
        audit.append({'column':c,'issue':'physiologically impossible zero','count':n,'action':'set missing; row retained'})
    def parse_outcome(v):
        if pd.isna(v): return np.nan
        s=str(v).strip().lower().replace('"','').replace("'",'')
        if s in {'1','1.0','yes','y','true','positive','pos','diabetic','diabetes'}: return 1
        if s in {'0','0.0','no','n','false','negative','neg','non-diabetic','nondiabetic'}: return 0
        return np.nan
    raw_label_values=[repr(v) for v in rawcopy['Outcome'].dropna().unique()]
    raw_labels=rawcopy['Outcome'].astype(str).str.strip().str.lower().value_counts().to_dict()
    d['Outcome']=rawcopy['Outcome'].map(parse_outcome)
    invalid=int(d['Outcome'].isna().sum()); d=d.dropna(subset=['Outcome']); d['Outcome']=d['Outcome'].astype(int)
    pre_dedup=len(d); d=d.drop_duplicates().reset_index(drop=True); duplicates=pre_dedup-len(d)
    d.to_csv(args.output,index=False)
    audit += [{'column':'Outcome','issue':'inconsistent outcome labels','count':len(raw_label_values),'action':'mapped supported spellings to binary 0/1: '+', '.join(raw_label_values)},
              {'column':'Outcome','issue':'missing/unrecognized outcome','count':invalid,'action':'removed rows because target is unavailable'},
              {'column':'all columns','issue':'exact duplicate rows','count':duplicates,'action':'removed exact duplicate rows'}]
    pd.DataFrame(audit).to_csv('chatgpt_cleaning_audit.csv',index=False)
    print(f'Rows before repair: {source_rows}; rows after outcome filtering and exact deduplication: {len(d)}')
    print('\nMissing values per column:'); print(d.isna().sum().to_string())
    print('\nClass counts:'); print(d.Outcome.value_counts().sort_index().rename(index={0:'0 (no diabetes)',1:'1 (diabetes)'}).to_string())
    print(f'\nRows removed for missing/unrecognized outcome: {invalid}; exact duplicate rows removed: {duplicates}')
    print('\nRepair audit saved to chatgpt_cleaning_audit.csv (text, units, decimal commas, quotes, placeholders, range violations, zeros, labels, duplicates).')
if __name__=='__main__': main()


import argparse, os
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
FEATURES=['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age']
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--data',required=True); ap.add_argument('--outdir',default='ChatGPT_EDA_Charts'); a=ap.parse_args()
 d=pd.read_csv(a.data); os.makedirs(a.outdir,exist_ok=True)
 fig,ax=plt.subplots(figsize=(5,4)); counts=d.Outcome.value_counts().sort_index(); ax.bar(['No diabetes (0)','Diabetes (1)'],[counts.get(0,0),counts.get(1,0)],label='Rows'); ax.set_title('Class balance'); ax.set_xlabel('Outcome'); ax.set_ylabel('Number of rows'); ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(a.outdir,'01_class_balance.png'),dpi=160); plt.close(fig)
 fig,axs=plt.subplots(2,4,figsize=(15,7))
 for c,ax in zip(FEATURES,axs.ravel()):
  for cl,label in [(0,'No diabetes'),(1,'Diabetes')]: ax.hist(d.loc[d.Outcome==cl,c].dropna(),bins=20,alpha=.5,label=label)
  ax.set_title(c); ax.set_xlabel(c); ax.set_ylabel('Frequency'); ax.legend(fontsize=7)
 fig.suptitle('Clinical feature distributions by outcome'); fig.tight_layout(); fig.savefig(os.path.join(a.outdir,'02_feature_distributions.png'),dpi=160); plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,7)); sns.heatmap(d[FEATURES+['Outcome']].corr(),annot=True,fmt='.2f',cmap='coolwarm',center=0,ax=ax); ax.set_title('Correlation heatmap'); fig.tight_layout(); fig.savefig(os.path.join(a.outdir,'03_correlation_heatmap.png'),dpi=160); plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,4)); sns.heatmap(d.isna().astype(int),cbar=True,cbar_kws={'label':'Missing (1 = yes)'},yticklabels=False,cmap='magma',ax=ax); ax.set_title('Missing-value map'); ax.set_xlabel('Columns'); ax.set_ylabel('Rows'); fig.tight_layout(); fig.savefig(os.path.join(a.outdir,'04_missing_values.png'),dpi=160); plt.close(fig)
 print('Interpretations:')
 print('Class balance: The bar heights show the observed number of positive and negative cases and whether the target is imbalanced.')
 print('Feature distributions: Histograms show skew, spread, and overlap between outcome classes; substantial overlap limits simple one-feature separation.')
 print('Correlation heatmap: Correlations are pairwise linear associations and should not be interpreted as causal effects.')
 print('Missing values: The map shows where clinical measurements are absent after repair; imputation is therefore required.')
 print('Charts saved in',a.outdir)
if __name__=='__main__': main()


import argparse
from chatgpt_ml_common import run
if __name__=='__main__':
 p=argparse.ArgumentParser(description='Random Forest experiment workflow'); p.add_argument('--data',required=True); a=p.parse_args(); run('rf',a.data)


import argparse
from chatgpt_ml_common import run
if __name__=='__main__':
 p=argparse.ArgumentParser(description='XGBoost experiment workflow'); p.add_argument('--data',required=True); a=p.parse_args(); run('xgb',a.data)


import argparse, pandas as pd, numpy as np
def main():
 p=argparse.ArgumentParser(); p.add_argument('--data',required=True,help='Cleaned CSV (retained for one-command consistency)'); p.add_argument('--rf',default='chatgpt_rf_performance.csv'); p.add_argument('--xgb',default='chatgpt_xgb_performance.csv'); a=p.parse_args()
 rf=pd.read_csv(a.rf); x=pd.read_csv(a.xgb)
 t=rf[rf.kind=='tuned'].merge(x[x.kind=='tuned'],on=['test_fraction','seed'],suffixes=('_rf','_xgb'))
 rows=[]
 for split,g in t.groupby('test_fraction'):
  for m in ['accuracy','precision','recall','f1','roc_auc','average_precision']:
   diffs=g[m+'_rf']-g[m+'_xgb']
   rows.append({'test_fraction':split,'train_test_ratio':f'{int((1-split)*100)}:{int(split*100)}','metric':m,
     'RF_mean':g[m+'_rf'].mean(),'RF_sd':g[m+'_rf'].std(ddof=1),'XGB_mean':g[m+'_xgb'].mean(),'XGB_sd':g[m+'_xgb'].std(ddof=1),
     'paired_difference_RF_minus_XGB_mean':diffs.mean(),'paired_difference_SD':diffs.std(ddof=1),
     'paired_differences_by_seed':';'.join(f'{int(s)}:{v:.8f}' for s,v in zip(g.seed,diffs))})
 out=pd.DataFrame(rows); out.to_csv('chatgpt_rf_vs_xgb_comparison.csv',index=False)
 print(out.to_string(index=False))
 print('\nInterpretation: positive paired differences favor Random Forest; negative differences favor XGBoost. Compare the paired differences with their across-seed SD; three seeds provide only a limited stability estimate.')
if __name__=='__main__': main()
