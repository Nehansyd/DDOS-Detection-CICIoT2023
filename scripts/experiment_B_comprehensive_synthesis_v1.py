#!/usr/bin/env python3
"""Synthesize saved Experiment B artifacts without rerunning models or scoring."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
B = ROOT/'results/experiment_B'
OUT = B/'comprehensive_comparison_v1'
OUT.mkdir(parents=True, exist_ok=True)

def j(path): return json.loads(path.read_text())
def csv(path): return pd.read_csv(path)
def dump_json(path, obj): path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')

metrics = {
 'Isolation Forest': j(B/'isolation_forest_final_test/isolation_forest_final_metrics.json'),
 'HNSW-based Approximate LOF': j(B/'lof_final_test/lof_final_metrics.json'),
 'RFF + SGD Approximate OCSVM': j(B/'ocsvm_final_test/ocsvm_final_metrics.json'),
}
rows=[]
for name,m in metrics.items():
 rows.append({'Model':name,'Features':m.get('Features',39),'Threshold':m['Threshold'],'Validation_FPR':m['Actual_Validation_FPR'],'Test_Records':m['Test_Records'],'Accuracy':m['Accuracy'],'Precision':m['Precision'],'Recall':m['Recall'],'F1':m.get('F1_Score'),'Test_FPR':m['FPR'],'ROC_AUC':m['ROC_AUC'],'PR_AUC':m['PR_AUC'],'TN':m['TN'],'FP':m['FP'],'FN':m['FN'],'TP':m['TP']})
baseline=pd.DataFrame(rows); baseline.to_csv(OUT/'full_feature_baseline_metrics.csv',index=False)
# Long form per-category recall from each model's saved final artifact.
cat=[]
for name,folder in [('Isolation Forest','isolation_forest_final_test'),('HNSW-based Approximate LOF','lof_final_test'),('RFF + SGD Approximate OCSVM','ocsvm_final_test')]:
 d=csv(B/folder/'category_wise_metrics.csv')
 if 'Benign_Final' in set(d['Attack_Category']): d=d[d.Attack_Category!='Benign_Final']
 for _,r in d.iterrows():
  cat.append({'Model':name,'Attack_Category':r['Attack_Category'],'Records':int(r.get('Records',r.get('Total_Records'))),'Detected':int(r.get('Detected',r.get('TP'))),'Missed':int(r.get('Missed',r.get('FN'))),'Recall':float(r['Recall'])})
category=pd.DataFrame(cat); category.to_csv(OUT/'recall_by_attack_category.csv',index=False)
# Matrices in model, actual, predicted, count form.
cm=[]
for name,folder in [('Isolation Forest','isolation_forest_final_test'),('HNSW-based Approximate LOF','lof_final_test')]:
 d=csv(B/folder/'confusion_matrix.csv');
 for _,r in d.iterrows():
  for pred in ['Predicted_Benign','Predicted_Attack']:
   cm.append({'Model':name,'Actual':'Benign' if r.iloc[0]=='Actual_Benign' else 'Attack','Predicted':'Benign' if pred.endswith('Benign') else 'Attack','Count':int(r[pred])})
# OCSVM long form
for _,r in csv(B/'ocsvm_final_test/confusion_matrix.csv').iterrows(): cm.append({'Model':'RFF + SGD Approximate OCSVM','Actual':r['Actual'],'Predicted':r['Predicted'],'Count':int(r['Count'])})
pd.DataFrame(cm).to_csv(OUT/'full_feature_confusion_matrices.csv',index=False)
red=csv(B/'reduced_feature_comparison_v4/combined_reduced_model_results.csv'); red.to_csv(OUT/'reduced_feature_metrics.csv',index=False)
rank=csv(B/'reduced_feature_comparison_v4/combined_feature_ranking.csv'); rank.to_csv(OUT/'combined_feature_ranking.csv',index=False)
eff=j(B/'efficiency_assessment_v1/efficiency_assessment.json'); pd.DataFrame(eff['models']).to_csv(OUT/'efficiency_summary.csv',index=False)
# OCSVM sensitivity, LOF robustness and zero-distance audit are preserved as concise tables.
gamma=csv(B/'ocsvm_gamma_sensitivity_v1/summary.csv'); gamma.to_csv(OUT/'ocsvm_gamma_sensitivity.csv',index=False)
lofrob=csv(B/'lof_full_feature_robustness_v1/summary.csv'); lofrob.to_csv(OUT/'lof_k_ef_search_sensitivity.csv',index=False)
zero=csv(B/'reduced_lof_zero_distance_sensitivity_v1/combined_sensitivity_results.csv'); zero.to_csv(OUT/'reduced_lof_zero_distance_sensitivity.csv',index=False)

# Sources and split audit
split=j(ROOT/'results/experiment_B_verification/experiment_B_detailed_verification.json')
parity=j(B/'lof_scoring_parity_audit_v1/audit_summary.json')
analytic=j(B/'ocsvm_analytic_shap_full_validation_v2/analytic_shap_summary.json')
perm=j(B/'permutation_shap_convergence_v2/convergence_summary.json')
lofattr=j(B/'lof_feature_attribution_v2/lof_feature_attribution_summary.json')
lines=[]
def add(s=''): lines.append(s)
add('# Experiment B: comprehensive comparison of DDoS anomaly detectors')
add(); add('**Version:** 1.0  |  **Evaluation:** full saved validation and test splits  |  **Features:** 39 baseline features'); add()
add('## Abstract'); add()
add('This report synthesizes completed Experiment B artifacts for Isolation Forest, HNSW-based Approximate Local Outlier Factor (LOF), and Random Fourier Feature (RFF) plus incremental SGD One-Class SVM (OCSVM). All three production configurations were evaluated on all 23,005,957 test rows after thresholds were calibrated from benign validation scores to a nominal 1% false-positive rate. Test recall was 0.9102 for Isolation Forest, 0.9744 for Approximate LOF, and 0.9775 for Approximate OCSVM; precision was approximately 0.9999 for all. OCSVM had the highest recall and F1 among these saved baselines, while LOF had slightly lower test FPR than Isolation Forest and OCSVM. These are metric-specific observations under this split, not evidence of a universal winner. The split is a random row split with source-file overlap, so it does not establish generalization to unseen capture files.'); add()
add('## Study scope and split'); add()
add(f"The verified data contain {split['Output_Records']:,} rows from {split['Source_File_Count']} source files and 33 attack categories. Split sizes were {split['Split_Record_Counts']['train']:,} benign-only training rows, {split['Split_Record_Counts']['validation']:,} validation rows, and {split['Split_Record_Counts']['test']:,} test rows. Each full-data evaluation used all validation and test records; the saved summaries mark sampling as false.")
add('Source-file overlap between splits is intentional in Experiment B. Consequently, the reported results assess row-level holdout performance within this dataset construction. Do not claim unseen-capture, unseen-source, or deployment generalization from these numbers. A source-disjoint evaluation is needed for that claim.'); add()
add('## Full 39-feature baseline results'); add()
add('| Model | Test recall | F1 | Precision | Test FPR | ROC AUC | PR AUC | Validation FPR | TP / FN | FP / TN |'); add('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for _,r in baseline.iterrows(): add(f"| {r.Model} | {r.Recall:.6f} | {r.F1:.6f} | {r.Precision:.6f} | {r.Test_FPR:.6f} | {r.ROC_AUC:.6f} | {r.PR_AUC:.6f} | {r.Validation_FPR:.6f} | {int(r.TP):,} / {int(r.FN):,} | {int(r.FP):,} / {int(r.TN):,} |")
add(); add('Each test set contains 22,841,088 attack rows and 164,869 benign rows. The calibrated threshold is the 99th percentile of benign validation scores (nominal target FPR 0.01); observed validation FPR is 0.0100018929 for all three saved production baselines. The validation threshold is selected using benign labels only. Test FPR differs slightly across models.'); add()
add('### Confusion matrices'); add(); add('Counts are also supplied in `full_feature_confusion_matrices.csv` in tidy form.'); add()
for name, folder in [('Isolation Forest','isolation_forest_final_test'),('HNSW-based Approximate LOF','lof_final_test')]:
 d=csv(B/folder/'confusion_matrix.csv'); add(f'**{name}** (rows actual benign/attack; columns predicted benign/attack):'); add(''); add('| Actual | Predicted benign | Predicted attack |'); add('|---|---:|---:|')
 for _,r in d.iterrows(): add(f"| {'Benign' if r.iloc[0]=='Actual_Benign' else 'Attack'} | {int(r.Predicted_Benign):,} | {int(r.Predicted_Attack):,} |")
 add()
add('**RFF + SGD Approximate OCSVM:** TN=163,288, FP=1,581, FN=514,130, TP=22,326,958.'); add()
add('### Recall across all attack categories'); add(); add('The complete 33-category, three-model table (99 rows) is in `recall_by_attack_category.csv`, including category counts, detected and missed rows, and recall. Category supports vary substantially, so macro or rare-category conclusions should not be inferred from the aggregate metrics. The three saved sources agree on 33 attack categories; the OCSVM category file also contains a benign summary row, excluded from this attack-only table.'); add()
add('| Attack category | Support | Isolation Forest recall | Approximate LOF recall | Approximate OCSVM recall |'); add('|---|---:|---:|---:|---:|')
wide=category.pivot(index='Attack_Category',columns='Model',values='Recall')
support=category[category.Model=='Isolation Forest'].set_index('Attack_Category')['Records']
for attack in sorted(wide.index): add(f"| {attack} | {int(support.loc[attack]):,} | {wide.loc[attack,'Isolation Forest']:.4f} | {wide.loc[attack,'HNSW-based Approximate LOF']:.4f} | {wide.loc[attack,'RFF + SGD Approximate OCSVM']:.4f} |")
add()
add('## Reduced-feature analysis and feature selection'); add(); add('The reduced runs use 5, 10, 15, and 20 features, based on a combined rank formed by averaging the model-specific global feature ranks from unified permutation SHAP. The source ranking table is retained as `combined_feature_ranking.csv`. Number ranked first in both methods; ack_count, Header_Length, syn_flag_number, and Tot sum completed the top five combined ranks. Feature ranking and the reduced-run comparison use test results after the feature set was formed; interpret reduced-set performance as a study comparison, not a fresh independent feature-selection validation unless the original workflow documentation establishes otherwise.'); add()
add('| Feature count | OCSVM recall | OCSVM F1 | OCSVM ROC AUC | LOF recall | LOF F1 | LOF ROC AUC |'); add('|---:|---:|---:|---:|---:|---:|---:|')
for n in [5,10,15,20]:
 for model in ['Approximate_OCSVM','Approximate_LOF']:
  rr=red[(red.Model==model)&(red.Feature_Count==n)].iloc[0]
  if model.endswith('OCSVM'): o=rr
  else: l=rr
 add(f"| {n} | {o.Recall:.6f} | {o.F1:.6f} | {o.ROC_AUC:.6f} | {l.Recall:.6f} | {l.F1:.6f} | {l.ROC_AUC:.6f} |")
add(); add('OCSVM reduced-feature recall remains within roughly 0.001 of its full-feature baseline across 5–20 features. LOF at 10–20 features is close to its full-feature operating point. Five-feature LOF is a material failure: production-epsilon test recall is only 0.1569, F1=0.2713, ROC AUC=0.9135, despite PR AUC=0.9988. The high PR AUC reflects the extreme attack prevalence and does not rescue poor thresholded recall.'); add()
add('### Five-feature LOF instability'); add(); add('With five features, 275,689 of 769,553 training rows (35.8%) have zero K-distance; 275,622 training LRD values are capped under the production 1e-12 floor. This creates enormous and fragile LOF scores and a threshold of 106,470,957,056. A sensitivity calculation using the 0.1st/1st percentile of positive training mean reachability as the floor improves recall to about 0.686, but this changes the scoring rule and is a diagnostic sensitivity result, not the production result. It must not be represented as a validated replacement model. At 10, 15, and 20 features, the numbers of zero K-distance rows are 1,603, 862, and 618, respectively; sensitivity to the selected floor is much smaller. See `reduced_lof_zero_distance_sensitivity.csv`.'); add()
add('## Explainability: methods and interpretation'); add(); add('The explanation outputs are not interchangeable and should be named precisely.'); add()
add('1. **Unified sample-based permutation SHAP:** SHAP PermutationExplainer, 39 features, 50-row background, 102 validation instances covering three instances from each of the 33 attack categories, with 5- and 10-permutation settings. It provides comparable model-specific local attributions on the selected sample, not full-validation explanations. Ranking stability is reported in the convergence artifacts.'); add()
add('2. **OCSVM full-validation analytic integrated-gradients-style attribution:** cosine RFF path contributions integrated analytically, averaged over ten random background draws per validation record from the benign training population. It processed all 23,001,190 validation rows and saved a 23,001,190 × 39 float32 attribution matrix. Completeness audit MAE was 4.10e-8, but the full-population background expectation was approximated with ten draws per record. These are not exhaustive exact Shapley values; refer to them as analytic integrated-gradient-style attributions, not SHAP.'); add()
add('3. **LOF neighbor-distance decomposition:** full-validation fixed-neighbor Euclidean distance decomposition over K=20 neighbors. It is not SHAP. All validation rows were processed and reconstruction checks passed; maximum relative reconstruction error was 5.63e-7. This describes feature contributions to the observed neighbor distances under a fixed neighbor set, not feature contribution to a globally additive model output.'); add()
add('These distinctions matter: the first is a sample-based Shapley approximation, the second is a full-validation path attribution for the RFF model, and the third is a geometric decomposition of LOF neighbor distances. Their rankings should not be pooled as if they measured the same quantity.'); add()
add('## Robustness, sensitivity, and reproducibility'); add(); add('### LOF K and HNSW ef_search'); add(); add('Saved full-feature sensitivity runs cover K=10, 20, 40 and, at K=20, ef_search=50, 100, 200. Across these configurations, test recall ranges about 0.9738–0.9746 and F1 about 0.9867–0.9871; K=20/ef=200 has the best recorded recall/F1 in this small sensitivity grid, while K=20/ef=50 has the lowest FPR. These are sensitivity observations, not a broad tuning guarantee. Index-search approximation and K/ef settings affect neighbor sets.'); add()
add('### LOF scoring parity and implementation caveats'); add(); add('The saved production full-feature test scores reproduce under the faithful scorer to a maximum relative difference of 2.19e-7, and the confusion matrix matches its metadata. However, an alternate expanded-neighbor implementation has a large raw score discrepancy (maximum absolute difference 231.496) because hnswlib query output semantics and K versus K+1 retrieval/self-exclusion differ. Neighbor IDs differ even when distances match; K-versus-K+1 set match is only 89.3% for sampled full-feature rows. Sampled threshold predictions did not flip in the full-feature parity audit. At five features, score magnitudes are ill-conditioned and the parity audit notes an extreme absolute difference despite small relative error; this reinforces numeric instability.'); add()
add('An uploaded resume script has a labels/distances assignment bug: hnswlib returns labels then distances, while that script binds them in the reverse order. The audit confirms this uploaded script is not the generator for saved v4 reduced references; v4 uses the correct assignment. Do not use the faulty resume script to claim reproducibility or to regenerate results. The saved v4 scorer/references passed their sampled parity checks.'); add()
add('LOF formulas also differ at the zero-distance boundary: full-feature query LRD uses 1/(mean reachability + 1e-12); reduced runs use 1/max(mean reachability, 1e-12). Training self-neighbor exclusion and test threshold comparison semantics are documented in the parity audit. Preserve these details when reproducing or comparing scores.'); add()
add('### OCSVM gamma sensitivity'); add(); add('For gamma from 0.00641 to 0.10256 (0.25× to 4× the production gamma), test recall drops sharply at 2× and 4×, from around 0.9775 at 0.25×–1× to 0.8368 and 0.5678. The 0.5× setting has the highest recorded recall/F1 in the grid (0.977740 / 0.988709), while 0.25× has the highest ROC AUC (0.991241). This indicates operating-threshold classification is materially gamma-sensitive beyond the lower three tested values. It does not establish an optimum beyond the tested grid.'); add()
add('## Computational efficiency'); add(); add('The saved efficiency assessment measured fresh scorer calls on every row of validation and test using saved production artifacts, 20,000-row batches, and separate processes. Throughput excludes parquet decoding, data conversion, checkpoint writes, metric calculations, and model/index load. Peak RSS is measured process high-water RSS and includes imports, artifact loading, and scorer allocations. Hardware was Apple M1 arm64, 8 logical CPUs, 8 GiB RAM; software versions are detailed in `efficiency_assessment_v1/hardware_software_context.json`.'); add()
add('| Model | Full training rows | Historical fit time (s) | Validation scoring (s; rows/s) | Test scoring (s; rows/s) | Peak RSS validation/test (MiB) |'); add('|---|---:|---:|---:|---:|---:|')
for m in eff['models']:
 v=m['validation_records']; t=m['test_records']; vr=m['validation_model_call_seconds']; tr=m['test_model_call_seconds']; rssv=m['validation_process_peak_rss_bytes_measured']/1048576; rsst=m['test_process_peak_rss_bytes_measured']/1048576
 fit='not recorded' if m['fit_time_seconds'] is None else f"{m['fit_time_seconds']:.3f}"
 add(f"| {m['model']} | {m['training_records']:,} | {fit} | {vr:.2f}; {v/vr:,.0f} | {tr:.2f}; {t/tr:,.0f} | {rssv:.0f} / {rsst:.0f} |")
add(); add('LOF HNSW index construction and initial training-neighbor search times were not recorded. The reported 0.081 s is only the LRD calculation from already saved neighbor arrays, not LOF fit time. Isolation Forest historical validation timing (7,267.925 s in tuning) conflicts sharply with the fresh scorer-only 62.04 s measurement; preserve both as differently scoped or unexplained values, and do not average them. Historical test/validation wall times for the models include differing amounts of loading, IO, or metric work; see the original efficiency report for detail. Fit times are historical measurements, not a controlled same-process benchmark. No efficiency winner is claimed.'); add()
add('## Full-data evaluation scope and limitations'); add(); add('- All three 39-feature final evaluations cover the full test split; reduced-feature and sensitivity artifacts report full test row counts as well. No models were retrained and no new full-data rescoring was performed for this synthesis.'); add('- Random row split with source-file overlap limits claims of generalization to independent captures or deployments.'); add('- Approximate methods have method-specific limitations: LOF depends on HNSW neighbor retrieval and density regularization; OCSVM depends on finite random Fourier features and incremental SGD. Saved runs do not quantify uncertainty across model seeds.'); add('- Metrics are strongly affected by the 99.3% attack prevalence in validation/test; precision and PR AUC should be interpreted with prevalence and the split design in view.'); add('- Reduced-feature score thresholds and LOF zero-distance regularization are feature-count-specific; raw score magnitudes are not comparable across models or feature sets.'); add('- Some legacy CSV fields are missing or NaN (for example reduced OCSVM validation FPR and LOF benign/attack counts). We preserve these missing values; shared counts are available in the final baseline summaries.'); add('- Category-specific comparisons inherit uneven category sizes and should be accompanied by supports.'); add('- The explanation methods have different semantics and coverage; they do not support a single unified importance scale.'); add()
add('## Paper-ready summary'); add(); add('On the Experiment B random row split, all three full-feature detectors achieved approximately 0.9999 precision at thresholds calibrated to a 1% benign-validation false-positive rate. Approximate OCSVM produced the highest observed test recall (0.9775) and F1 (0.9886), followed by Approximate LOF (0.9744; 0.9870) and Isolation Forest (0.9102; 0.9530). Test FPRs were 0.00959, 0.00958, and 0.00980, respectively. These results characterize this split and operating point; because rows from source files overlap across partitions, they do not establish performance on unseen capture files. OCSVM retained near-baseline recall in the tested 5–20-feature runs. LOF was comparable at 10–20 features but failed sharply at five features because zero neighbor distances affected a substantial fraction of its training density estimates. Therefore reduced-feature results require algorithm-specific robustness checks, and five-feature LOF should not be presented as successful compression. The study used approximate RFF and HNSW components, and saved runtime measurements have nonuniform scopes; direct efficiency ranking is not warranted.'); add()
add('## Reproducibility and files'); add(); add(f"Synthesis script: `{ROOT}/scripts/experiment_B_comprehensive_synthesis_v1.py`. Rebuild this report and its CSV/JSON summaries on macOS with:"); add(); add('```sh'); add('cd <project-root>'); add('python3 scripts/experiment_B_comprehensive_synthesis_v1.py'); add('```'); add(); add('This script reads saved summaries and writes only under `results/experiment_B/comprehensive_comparison_v1/`; it does not load models, retrain, or score data. Principal outputs: detailed Markdown report, JSON and CSV metric summaries, tidy full-feature confusion matrices, all 33 category recalls per model, reduced-feature metrics, feature ranks, efficiency measurements, sensitivity tables, and parity/zero-distance source artifacts.'); add()
report='\n'.join(lines)+'\n'; (OUT/'comprehensive_comparison.md').write_text(report)
summary={'title':'Experiment B comprehensive model comparison','version':'1.0','scope':'Synthesis of saved outputs; no training or scoring performed','full_feature_baselines':rows,'split':split,'attack_categories':33,'all_baseline_test_rows':23005957,'files':{'category_recall':'recall_by_attack_category.csv','confusion_matrices':'full_feature_confusion_matrices.csv','reduced_feature_metrics':'reduced_feature_metrics.csv','feature_ranking':'combined_feature_ranking.csv','efficiency':'efficiency_summary.csv','gamma_sensitivity':'ocsvm_gamma_sensitivity.csv','lof_k_ef_sensitivity':'lof_k_ef_search_sensitivity.csv','zero_distance_sensitivity':'reduced_lof_zero_distance_sensitivity.csv'},'key_caveats':['Source-file overlap across random row splits; no unseen-capture claim','Five-feature LOF unstable: 275689/769553 train records have zero K-distance','LOF index-construction and initial training-neighbor-search times missing','Historic Isolation Forest validation timer conflicts with scorer-only timing','Unified sample permutation SHAP, OCSVM analytic path attributions, and LOF distance decomposition are distinct methods','Uploaded LOF resume script has labels/distances assignment bug; saved v4 reference generator correct']}
dump_json(OUT/'comprehensive_comparison.json',summary)
print('Wrote',OUT)
