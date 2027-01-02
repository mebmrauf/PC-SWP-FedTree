"""
LaTeX source of Supplementary Tables S23 to S25 (KB20), printed to stdout.

  python src/missing_experiments_comparison.py       # first: writes the CSV tables read here
  python src/build_supplement_kb20_tables.py > s23_s25.tex
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

T=Path(__file__).resolve().parents[1]/'results'
r=lambda n:pd.read_csv(T/f'paper_tables_v5/table_{n}.csv',dtype={'alpha':str})
k=pd.concat([pd.read_json(T/f'metrics_v2/{f}.jsonl',lines=True,dtype={'alpha':object}) for f in('kb20a_ablations_local_rules_6_original_datasets','kb20b_ablations_local_rules_4_added_datasets')],ignore_index=True);k['alpha']=k.alpha.astype(str)
NM={'edgeiiot':'Edge-IIoTset','cicids2017':'CICIDS2017','toniot_network':'ToN-IoT','ciciot2023':'CICIoT2023','unswnb15':'UNSW-NB15','botiot':'BoT-IoT','xiiotid':'X-IIoTID','iotid20':'IoTID20','wustl_iiot_2021':'WUSTL-IIoT-2021','csecicids2018':'CSE-CIC-IDS2018'}
tt=lambda s:r'\texttt{'+s+'}'
pc=lambda x,d=1:f'{100*x:.{d}f}'+r'\%'
sg=lambda x,d=3:('$+' if x>=0 else '$-')+f'{abs(x):.{d}f}$'
o=[]
# ---- S23
a=r('ablation_ladder').set_index(['alpha','weights','lam'])
V=[('mean','Plain average (\\texttt{Equal Avg})'),('holders','Equal weight for every holder of a class'),('holders_guarded','The same with single-class masking'),('size','Size term only'),('reliability','Reliability term only'),('size_reliability','Size and reliability (Eq.~(4) of the main paper)')]
o+=[r'''
\clearpage
\section*{25. Table S23: Ablation One Step at a Time}\label{s25}
\noindent All variants use the same client models, 10 benchmarks, and 3 seeds. $\lambda=0$ is without prior calibration, $\lambda=0.5$ with it. Entries are mean 8-class Macro-F1 and benign FPR. Prior calibration also sets the classes that a client does not hold to zero, so this support masking is part of every $\lambda=0.5$ entry. Column normalization is part of every row except the first. ``Single-class masking'' ignores a client with one class on every class that a client with several classes holds; it is not the \texttt{IsolationForest} guard of the ablation table in the main paper.
\begin{center}\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{$\alpha=0.5$} & \multicolumn{2}{c}{$\alpha=0.1$} & \multicolumn{2}{c}{Capture days} \\
Pooling weights & $\lambda=0$ & $\lambda=0.5$ & $\lambda=0$ & $\lambda=0.5$ & $\lambda=0$ & $\lambda=0.5$ \\
\midrule''']
for w,n in V:
    o.append(n+' & '+' & '.join(f"{a.loc[(al,w,l),'macro_f1_8cls']:.4f} ({pc(a.loc[(al,w,l),'benign_fpr'])})" for al in('0.5','0.1','natural_day') for l in(0.0,.5))+r' \\')
o.append(r'''\bottomrule
\end{tabular}}
\end{center}
\noindent\textbf{Tests.} Each row adds one step to the one before; the last row adds calibration to the full weights. We fixed these tests before the run. They are secondary, paired over ten benchmarks, and Holm-corrected over the five rows of a skew level. ``Share'' is the part of the whole gain over \texttt{Equal Avg}.
\begin{center}\small
\begin{tabular}{llccccc}
\toprule
$\alpha$ & Step & Mean gain & HL [95\% CI] & Wins & Holm $p$ & Share \\
\midrule''')
L={'calibration alone':'Prior calibration alone','+ column normalization':'+ column normalization','+ single-class guard':'+ single-class masking','+ size and reliability':'+ size and reliability weights','calibration on top of the weights':'Calibration on top of the full weights'}
t=r('ablation_tests')
for i,(al,g) in enumerate(t.groupby('alpha',sort=False)):
    if i:o.append(r'\midrule')
    for x in g.itertuples():
        ci='--' if np.isnan(x.ci95_low) else f'{sg(x.hodges_lehmann)} [{sg(x.ci95_low)}, {sg(x.ci95_high)}]'
        o.append(f'{al} & {L[x.comparison]} & {sg(x.mean_delta,4)} & {ci} & {x.wins}/10 & {x.holm_p:.4f} & {pc(x.share_of_total_gain,0)}'+r' \\')
o.append(r'''\bottomrule
\end{tabular}
\end{center}
\noindent\textbf{Reading.} At $\alpha=0.5$ prior calibration alone gives about half of the gain, at $\alpha=0.1$ column normalization does. The shares depend on the order of the steps: added last, calibration gives 22\% and 4\%. Single-class masking changes nothing at $\alpha=0.5$ (no such client occurs) and hardly anything at $\alpha=0.1$. Of the two weight terms, size alone comes within 0.5 and 0.6 points of the full weights; we did not test this difference. The last row at $\alpha=0.5$ has uncorrected $p=0.0195$: it is significant in this family of five ($0.0391$) but not in the ablation family of the main paper ($0.0586$), so we treat it as unresolved. On capture days calibration lowers the mean of every variant that normalizes; the reliability term carries nearly all of the gain over equal holder weights there. We ran no test on that split.
''')
# ---- S24
l=k[k.part=='local_only'].copy();l=l[(l['view']=='global_test')|(l.n_rows>=30)]
m=r('local_only').set_index(['alpha','view','method']);ts=r('local_only_tests');sh=r('local_only_shares').set_index(['alpha','view'])
o.append(r'''
\clearpage
\section*{26. Table S24: Each Gateway's Own Model Against the Pooled Model}\label{s26}
\noindent\textbf{Setup.} Every gateway answers once with its own XGBoost model and once with \texttt{RC-FedTree}. We average over the gateways of a run, then over seeds and benchmarks. \textbf{All traffic} is the common test set. \textbf{Own mix} is the gateway's share of the hold-out rows, which has the class mix of its training rows; it counts only with at least 30 rows, which leaves 431 of 450 gateways at $\alpha=0.5$ and 385 of 446 at $\alpha=0.1$ (four others receive no hold-out row). ``Own prior'' sets the target prior of the pooled model to the gateway's own class shares instead of the global ones. A gateway with one class always answers with it. Present-class F1 covers the classes in the rows tested.
\begin{center}\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccccc}
\toprule
 & & \multicolumn{4}{c}{All traffic} & \multicolumn{2}{c}{Own mix} \\
Split & Model & 8-class F1 & Benign FPR & Accuracy & Unseen attacks flagged & Present-class F1 & Accuracy \\
\midrule''')
for i,(al,n) in enumerate((('0.5',r'$\alpha=0.5$'),('0.1',r'$\alpha=0.1$'),('natural_day','Capture days'))):
    if i:o.append(r'\midrule')
    for me,nn in(('local_only','Own model'),('rc_fedtree','\\texttt{RC-FedTree}'),('rc_fedtree_own_prior','\\texttt{RC-FedTree}, own prior')):
        g,w=m.loc[(al,'global_test',me)],m.loc[(al,'own_mix',me)]
        o.append(f"{n} & {nn} & {g.macro_f1_8cls:.4f} & {pc(g.benign_fpr)} & {pc(g.accuracy)} & {pc(g.unseen_attack_flagged)} & {w.macro_f1_present:.4f} & {pc(w.accuracy)}"+r' \\')
x=l[(l['view']=='global_test')&(l.method=='local_only')&(l.alpha=='0.1')]
assert len(x)==450 and (x.benign_fpr>=.99).sum()==177 and (x.benign_fpr<.1).sum()==213,(len(x),(x.benign_fpr>=.99).sum(),(x.benign_fpr<.1).sum())
lo,pl=(l[(l['view']=='global_test')&(l.method==me)&(l.alpha=='0.1')].set_index(['ds','seed','client']).unseen_attack_flagged for me in('local_only','rc_fedtree'))
few=x.set_index(['ds','seed','client']).benign_fpr<.1
o.append(r'''\bottomrule
\end{tabular}}
\end{center}
\noindent ``Unseen attacks flagged'' is the share of attack flows from classes missing in the gateway's training rows that get any attack label. The own models reach it only with many false alarms. At $\alpha=0.1$, 177 of 450 flag at least 99\% of benign flows, and the 213 with a benign FPR below 10\% flag '''+pc(lo[few].mean(),0)+r''' of these attacks (pooled model on the same gateways: '''+pc(pl[few].mean(),0)+r''').

\noindent\textbf{Own mix in detail} (computed after the run, $p$ uncorrected, over ten benchmarks). Each row compares a pooled variant with the own model. False alarms count only gateways with benign hold-out rows (420 at $\alpha=0.5$, 264 at $\alpha=0.1$).
\begin{center}\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{lllccccccc}
\toprule
 & & & \multicolumn{2}{c}{Mean} & \multicolumn{3}{c}{Gateways (pooled $-$ own)} & Benchmarks & \\
Split & Target prior & Metric & Own & Pooled & Higher & Lower & Median & higher & $p$ \\
\midrule''')
om=r('local_only_own_mix').set_index(['alpha','method','metric'])
for i,(al,n) in enumerate((('0.5',r'$\alpha=0.5$'),('0.1',r'$\alpha=0.1$'),('natural_day','Capture days'))):
    if i:o.append(r'\midrule')
    for me,nn in(('rc_fedtree','global'),('rc_fedtree_own_prior','own')):
        for c_,cn in(('macro_f1_present','Present-class F1'),('accuracy','Accuracy'),('benign_fpr','Benign FPR')):
            z=om.loc[(al,me,c_)];nat=al=='natural_day'
            o.append(f'{n} & {nn} & {cn} & {pc(z.own_model)} & {pc(z.pooled_model)} & {pc(z.gateways_higher,0)} & {pc(z.gateways_lower,0)} & {'0.0' if abs(z.median_gateway_difference)<5e-4 else sg(100*z.median_gateway_difference,1)} & '+('-- & --' if nat else f'{int(z.benchmarks_higher)}/10 & {z.wilcoxon_p:.3f}')+r' \\')
o.append(r'''\bottomrule
\end{tabular}}
\end{center}
\noindent The median is in percentage points; on many gateways both models score the same.

\noindent\textbf{Per benchmark} (3-seed means over gateways; 8-class F1 on all traffic, present-class F1 on the own mix, there with own prior).
\begin{center}\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccccc}
\toprule
 & \multicolumn{4}{c}{$\alpha=0.5$} & \multicolumn{4}{c}{$\alpha=0.1$} \\
 & \multicolumn{2}{c}{All traffic} & \multicolumn{2}{c}{Own mix} & \multicolumn{2}{c}{All traffic} & \multicolumn{2}{c}{Own mix} \\
Benchmark & Own & Pooled & Own & Pooled & Own & Pooled & Own & Pooled \\
\midrule''')
c=l.groupby(['ds','seed','alpha','view','method'])[['macro_f1_8cls','macro_f1_present']].mean().groupby(['ds','alpha','view','method']).mean()
for d,n in NM.items():
    o.append(tt(n)+' & '+' & '.join(f"{c.loc[(d,al,v,me),col]:.4f}" for al in('0.5','0.1') for v,col,ms in(('global_test','macro_f1_8cls',('local_only','rc_fedtree')),('own_mix','macro_f1_present',('local_only','rc_fedtree_own_prior'))) for me in ms)+r' \\')
def q(al,i):
    x=ts[ts.alpha==al].iloc[i];return f'{sg(x.hodges_lehmann)} [{sg(x.ci95_low)}, {sg(x.ci95_high)}]'
b=lambda al:sh.loc[(al,'global_test'),'best_single_gateway_f1_8cls']
o.append(r'''\bottomrule
\end{tabular}}
\end{center}
\noindent\textbf{Tests} (fixed before the run; two per skew level, Holm-corrected). Pooled against own model on all traffic: HL '''+q('0.5',0)+r''' at $\alpha=0.5$ and '''+q('0.1',0)+r''' at $\alpha=0.1$. On the own mix, with own prior: '''+q('0.5',1)+r''' and '''+q('0.1',1)+r'''. All four hold on 10 of 10 benchmarks (Holm $p=0.0039$).

\noindent\textbf{Reading.} The benefit of federating is large on traffic that a gateway has not seen and mixed on its own. The own model mislabels attacks of missing classes and raises far more false alarms. On the own mix the pooled model has the higher present-class F1 on average, but not for every gateway: it is better for 67\%, equal for 7\%, and worse for 26\% of them at $\alpha=0.5$, and 50\%, 10\%, and 40\% at $\alpha=0.1$. Its accuracy there is lower at both levels, slightly with the own prior and by 2 to 5 points with the deployed global prior. With that prior its F1 is better for only 58\% and 41\% of the gateways and worse for 37\% and 52\%. Its mean benign FPR on the own mix is lower at both levels, but this comes from a part of the gateways. The best single gateway of each run, chosen on the test set itself, reaches '''+f"{b('0.5'):.4f}"+r''' at $\alpha=0.5$, close to the pooled model, and '''+f"{b('0.1'):.4f}"+r''' at $\alpha=0.1$. \textbf{Capture days:} on the traffic of its own day the own model is clearly better, 0.8932 against 0.7482. Most of the gap comes from two days on which the pooled model scores 0.35 and 0.40 and the own model 1.00. A capture day holds only Benign and one attack class, which makes the local task easy. On the traffic of all days the own models reach 0.1652 against 0.5469. We ran no test on this split.
''')
# ---- S25
s=k[k.part=='rules'].copy();s['v']=s.benign_fpr>s.alpha_soc;s['be']=s.cost_per_benign-10*s.benign_fpr
esc=s[s.method=='escalate_all'].groupby(['ds','alpha']).soc_cost.mean()
ru=r('skew_rules').set_index(['alpha','method','alpha_soc'])
o.append(r'''
\section*{27. Table S25: Rule Lists, Conformal Gates, and Calibration Attacks Under Severe Skew}\label{s27}
\noindent The main paper reports these experiments at $\alpha=0.5$. Here the same code ran at both skew levels (10 benchmarks, 3 seeds). The repeated half at $\alpha=0.5$ gives exactly the logged values. ``Above'' counts runs of 30 whose benign FPR exceeds the target, ``Empty'' runs that block nothing, ``Cheaper'' benchmarks on which the list costs less than escalating every flow on the test set, and ``Pays off'' the attack shares between which it is cheaper on average than both clearing and escalating every flow.
\begin{center}\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccccccccc}
\toprule
$\alpha$ & Method (target) & F1 & FPR & Above & Empty & AB TPR & Esc. & Ben.\ esc. & Missed & Cost (cheaper) & Pays off \\
\midrule''')
R=[('crc_rl_federated_conformal_score',q_,f'\\texttt{{CRC-RL}} ({n})') for q_,n in((.001,r'0.1\%'),(.005,r'0.5\%'),(.01,r'1\%'),(.05,r'5\%'))]+[('cost_aware_federated',.01,r'Cost-aware (1\%)'),('crc_rl_federated_ltt_bonferroni',.01,r'\texttt{LTT} (1\%)'),('hybrid_split_alpha',.01,r'\texttt{Hybrid} (1\%)'),('teacher_crc_soc',.01,r'Teacher (1\%)'),('uncertified_federated',0.0,'Our rules, uncertified')]
for i,al in enumerate(('0.5','0.1')):
    if i:o.append(r'\midrule')
    for me,q_,n in R:
        x=s[(s.method==me)&(s.alpha_soc==q_)&(s.alpha==al)];assert len(x)==30,(me,q_,len(x))
        ch=int((x.groupby('ds').soc_cost.mean()<esc.xs(al,level='alpha')).sum());u=ru.loc[(al,me,q_)]
        f='--' if x.macro_f1_present.isna().all() else f'{x.macro_f1_present.mean():.4f}'
        if me=='teacher_crc_soc':f={'0.5':'0.8595','0.1':'0.8441'}[al]
        pay='never' if np.isnan(u.pays_off_from_attack_share) else f'{pc(u.pays_off_from_attack_share)} to {pc(u.pays_off_to_attack_share,0)}'
        ab='--' if q_==0 else int(x.v.sum())
        o.append(f'{al} & {n} & {f} & {pc(x.benign_fpr.mean(),2)} & {ab} & {int((x.auto_block_tpr==0).sum())} & {pc(x.auto_block_tpr.mean())} & {pc(x.total_esc_rate.mean())} & {pc(x.be.mean())} & {pc(1-x.total_caught_tpr.mean())} & {x.soc_cost.mean():.3f} ({ch}) & {pay}'+r' \\')
o.append(r'''\bottomrule
\end{tabular}}
\end{center}
\noindent F1 is present-class Macro-F1. At $\alpha=0.1$ a list has 10.9 rules on average (11.3 at $\alpha=0.5$), and growing it costs the busiest client 43~KiB (68~KiB).

\noindent\textbf{Thresholds, attacks, and synthetic drift} at the 1\% target. The attack columns use two of 15 clients and a budget of 0.16.
\begin{center}\small
\begin{tabular}{llcccc}
\toprule
 & & \multicolumn{2}{c}{$\alpha=0.5$} & \multicolumn{2}{c}{$\alpha=0.1$} \\
Experiment & Variant & FPR & AB TPR & FPR & AB TPR \\
\midrule''')
ft=r('skew_fed_threshold').set_index(['alpha','method','alpha_soc']);sk=r('skew_sketch_attack');ac=r('skew_aci').set_index(['alpha','shift'])
def two(f):return ' & '.join(f'{pc(f(al)[0],2)} & {pc(f(al)[1])}' for al in('0.5','0.1'))
for me,n in(('crc_soc_sketch','Pooled sketch'),('fedcp_qq_published','\\texttt{FedCP-QQ}')):
    o.append(f'Threshold & {n} & '+two(lambda al:ft.loc[(al,me,.01)][['emp_fpr','ab_tpr']].tolist())+r' \\')
o.append(r'\midrule')
def S_(al,at,b_,g):
    x=sk[(sk.alpha==al)&(sk.attack==at)&(sk.guard==g)&(sk.l1_budget.isna() if b_ is None else sk.l1_budget==b_)];assert len(x)==1;return x.iloc[0][['emp_fpr','ab_tpr']].tolist()
G=(('none','no guard'),('count_cap_only','count cap'),('l1_median','$L_1$ screen'),('rob_fcp','\\texttt{Rob-FCP}'))
for at,b_,n in(('clean',None,'No attack'),('high_blind',.16,'Tail blinding'),('low_fpr_flood',.16,'Low-score flood')):
    for g,gn in G:o.append(f'{n} & {gn} & '+two(lambda al:S_(al,at,b_,g))+r' \\')
    o.append(r'\midrule')
o.append(r'Drift $+0.25$ & static & '+two(lambda al:ac.loc[(al,.25)][['static_fpr_post','static_ab_tpr']].tolist())+r' \\')
o.append(r'Drift $+0.25$ & \texttt{ACI}, whole stream & '+two(lambda al:ac.loc[(al,.25)][['aci_fpr_post','aci_ab_tpr_mean']].tolist())+r' \\')
o.append(r'Drift $+0.25$ & \texttt{ACI}, end of stream & '+' & '.join('-- & '+pc(ac.loc[(al,.25),'aci_ab_tpr_end']) for al in('0.5','0.1'))+r' \\')
fl=k[(k.part=='sketch_attack')&(k.attack=='low_fpr_flood')&(k.l1_budget==.16)&(k.guard=='count_cap_only')]
ex={al:int((g.emp_fpr>g.thm4_bound).sum()) for al,g in fl.groupby('alpha')};assert fl.groupby('alpha').size().eq(30).all()
bd={al:sk[(sk.alpha==al)&(sk.attack=='low_fpr_flood')&(sk.l1_budget==.16)&(sk.guard=='count_cap_only')].thm4_bound.iloc[0] for al in('0.5','0.1')}
o.append(r'''\bottomrule
\end{tabular}
\end{center}
\noindent The drift test shifts only the scores of benign flows. The bound of Theorem~4 for the flood row with the count cap is '''+pc(bd['0.5'],2)+r''' at $\alpha=0.5$ and '''+pc(bd['0.1'],2)+r''' at $\alpha=0.1$ on average; '''+f"{ex['0.5']} and {ex['0.1']}"+r''' of 30 runs exceed the bound of their run. The bound is marginal, and the cap also acts on honest clients.

\noindent\textbf{Reading.} The certificate behaves the same way under severe skew: mean FPR stays below every target, and 4 of 120 runs exceed theirs (11 of 120 at $\alpha=0.5$). The list blocks somewhat less, sends more benign flows to analysts, and loses 28 F1 points against its teacher, as at $\alpha=0.5$. The cost-aware variant clears almost no benign flow: it sends 99.9\% of them to analysts and blocks nothing in 18 of 30 runs. On the attack-heavy test sets it still costs slightly less than the plain list. Tail blinding is more damaging than at $\alpha=0.5$ for the count cap and the $L_1$ screen, which then block nothing and are worse than no guard at both levels. Both guards also lower the AB TPR without an attack at $\alpha=0.1$. After the synthetic shift \texttt{ACI} again holds the target by blocking fewer attacks. We ran no significance test on this table.
''')
sys.stdout.reconfigure(encoding='utf8',newline='\n')
print('\n'.join(o).strip('\n'))
