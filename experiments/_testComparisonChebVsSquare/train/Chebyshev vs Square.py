#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json, csv
from pathlib import Path
import matplotlib.pyplot as plt

SQUARE_JSON = Path("experiments/_testC/result/c_optimized_results.json")
CHEB_JSON = Path("experiments/_testCheb1/result/ckks_eval/cheb1_ckks_results.json")
OUT_ROOT = Path("experiments/_testComparisonChebVsSquare/result/comparison_cheb_vs_square")

def _load(p):
    with p.open("r", encoding="utf-8") as f: return json.load(f)
def _overall(r): return r.get("encrypted_subset_results", {}).get("overall", {})
def _subsets(r): return r.get("encrypted_subset_results", {}).get("subsets", {})
def _difficulty(r): return r.get("encrypted_subset_results", {}).get("difficulty_groups", {})

def _line_compare(x, y1, y2, path, ylabel):
    plt.figure(figsize=(8,5)); plt.plot(x,y1,linewidth=2,label="Square"); plt.plot(x,y2,linewidth=2,label="Chebyshev"); plt.xlabel("Group"); plt.ylabel(ylabel); plt.legend(); plt.grid(True,alpha=0.3); plt.tight_layout(); plt.savefig(path,dpi=300); plt.close()

def main():
    sq = _load(SQUARE_JSON); ch = _load(CHEB_JSON)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    en = OUT_ROOT / "figures_en"; zh = OUT_ROOT / "figures_zh"; en.mkdir(parents=True, exist_ok=True); zh.mkdir(parents=True, exist_ok=True)
    sq_o=_overall(sq); ch_o=_overall(ch); sq_s=_subsets(sq); ch_s=_subsets(ch); sq_d=_difficulty(sq); ch_d=_difficulty(ch)

    with (OUT_ROOT / "overall_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        w=csv.writer(f); w.writerow(["metric","square","chebyshev","delta_cheb_minus_square"])
        metrics=sorted(set(sq_o.keys())|set(ch_o.keys()))
        for m in metrics:
            sv=sq_o.get(m,0.0); cv=ch_o.get(m,0.0)
            try: d=float(cv)-float(sv)
            except Exception: d=""
            w.writerow([m,sv,cv,d])

    with (OUT_ROOT / "subset_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        w=csv.writer(f); w.writerow(["subset_size","metric","square","chebyshev","delta_cheb_minus_square"])
        sizes=sorted(set(sq_s.keys())|set(ch_s.keys()), key=lambda x:int(x)); metrics=["within_tolerance_rate","avg_rmse","avg_pipeline_time_per_sample_seconds"]
        for s in sizes:
            for m in metrics:
                sv=sq_s.get(s,{}).get(m,0.0); cv=ch_s.get(s,{}).get(m,0.0); w.writerow([s,m,sv,cv,float(cv)-float(sv)])

    with (OUT_ROOT / "difficulty_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        w=csv.writer(f); w.writerow(["difficulty","metric","square","chebyshev","delta_cheb_minus_square"])
        levels=["easy","medium","hard"]; metrics=["within_tolerance_rate","avg_rmse","avg_confidence_drop"]
        for d in levels:
            for m in metrics:
                sv=sq_d.get(d,{}).get(m,0.0); cv=ch_d.get(d,{}).get(m,0.0); w.writerow([d,m,sv,cv,float(cv)-float(sv)])

    rates=["encrypted_accuracy","prediction_match_rate","within_tolerance_rate"]; _line_compare(rates,[sq_o.get(k,0.0) for k in rates],[ch_o.get(k,0.0) for k in rates],en/"overall_rates_en.png","Rate"); _line_compare(rates,[sq_o.get(k,0.0) for k in rates],[ch_o.get(k,0.0) for k in rates],zh/"overall_rates_zh.png","Rate")
    errs=["avg_max_abs_diff","avg_mean_abs_diff","avg_rmse"]; _line_compare(errs,[sq_o.get(k,0.0) for k in errs],[ch_o.get(k,0.0) for k in errs],en/"overall_errors_en.png","Error"); _line_compare(errs,[sq_o.get(k,0.0) for k in errs],[ch_o.get(k,0.0) for k in errs],zh/"overall_errors_zh.png","Error")
    times=["avg_pipeline_time_per_sample_seconds","avg_encryption_time_seconds","avg_encrypted_conv_stage_time_seconds"]; _line_compare(times,[sq_o.get(k,0.0) for k in times],[ch_o.get(k,0.0) for k in times],en/"overall_times_en.png","Time (s)"); _line_compare(times,[sq_o.get(k,0.0) for k in times],[ch_o.get(k,0.0) for k in times],zh/"overall_times_zh.png","Time (s)")
    lv=["easy","medium","hard"]
    _line_compare(lv,[sq_d.get(d,{}).get("within_tolerance_rate",0.0) for d in lv],[ch_d.get(d,{}).get("within_tolerance_rate",0.0) for d in lv],en/"difficulty_within_tolerance_en.png","Rate"); _line_compare(lv,[sq_d.get(d,{}).get("within_tolerance_rate",0.0) for d in lv],[ch_d.get(d,{}).get("within_tolerance_rate",0.0) for d in lv],zh/"difficulty_within_tolerance_zh.png","Rate")
    _line_compare(lv,[sq_d.get(d,{}).get("avg_rmse",0.0) for d in lv],[ch_d.get(d,{}).get("avg_rmse",0.0) for d in lv],en/"difficulty_rmse_en.png","RMSE"); _line_compare(lv,[sq_d.get(d,{}).get("avg_rmse",0.0) for d in lv],[ch_d.get(d,{}).get("avg_rmse",0.0) for d in lv],zh/"difficulty_rmse_zh.png","RMSE")
    _line_compare(lv,[sq_d.get(d,{}).get("avg_confidence_drop",0.0) for d in lv],[ch_d.get(d,{}).get("avg_confidence_drop",0.0) for d in lv],en/"difficulty_confidence_drop_en.png","Confidence Drop"); _line_compare(lv,[sq_d.get(d,{}).get("avg_confidence_drop",0.0) for d in lv],[ch_d.get(d,{}).get("avg_confidence_drop",0.0) for d in lv],zh/"difficulty_confidence_drop_zh.png","Confidence Drop")
    sizes=sorted(set(sq_s.keys())|set(ch_s.keys()), key=lambda x:int(x))
    _line_compare(sizes,[sq_s.get(s,{}).get("within_tolerance_rate",0.0) for s in sizes],[ch_s.get(s,{}).get("within_tolerance_rate",0.0) for s in sizes],en/"subset_within_tolerance_en.png","Rate"); _line_compare(sizes,[sq_s.get(s,{}).get("within_tolerance_rate",0.0) for s in sizes],[ch_s.get(s,{}).get("within_tolerance_rate",0.0) for s in sizes],zh/"subset_within_tolerance_zh.png","Rate")
    _line_compare(sizes,[sq_s.get(s,{}).get("avg_rmse",0.0) for s in sizes],[ch_s.get(s,{}).get("avg_rmse",0.0) for s in sizes],en/"subset_rmse_en.png","RMSE"); _line_compare(sizes,[sq_s.get(s,{}).get("avg_rmse",0.0) for s in sizes],[ch_s.get(s,{}).get("avg_rmse",0.0) for s in sizes],zh/"subset_rmse_zh.png","RMSE")
    _line_compare(sizes,[sq_s.get(s,{}).get("avg_pipeline_time_per_sample_seconds",0.0) for s in sizes],[ch_s.get(s,{}).get("avg_pipeline_time_per_sample_seconds",0.0) for s in sizes],en/"subset_time_en.png","Time (s/sample)"); _line_compare(sizes,[sq_s.get(s,{}).get("avg_pipeline_time_per_sample_seconds",0.0) for s in sizes],[ch_s.get(s,{}).get("avg_pipeline_time_per_sample_seconds",0.0) for s in sizes],zh/"subset_time_zh.png","Time (s/sample)")

if __name__ == "__main__":
    main()
