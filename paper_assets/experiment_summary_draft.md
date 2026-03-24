# 实验总结草稿

生成时间：2026-03-23T17:05:00

## 数据覆盖
- run_rows: 81
- mechanism_entries: 1
- robustness_points: 5

## 主结果要点
- `mosi/iid` (`MAE`): best=`ditto` score=1.1166 (n=4)
- `mosi/label_skew` (`MAE`): best=`reliability_weighted_fedavg` score=1.0438 (n=3)
- `mosi/modality_skew` (`MAE`): best=`fedprox` score=0.9310 (n=3)

## 消融要点
- `mosi/iid` (`MAE`): best ablation=`e_replace_admm_with_rel_weighted_fedavg` score=1.2310 (n=1)

## 效率与成本要点
- `mosi/iid`: fastest=`reliability-weighted FedAvg` (0.7551s), best-perf=`personalized baseline` (1.1166)

## 产物清单
- `paper_assets/tables/tab_main_results.tex`
- `paper_assets/tables/tab_ablation_results.tex`
- `paper_assets/tables/tab_efficiency_results.tex`
- `paper_assets/figures/fig_robustness__missing_rate__mosi__average_test_metric.png`
- `paper_assets/figures/fig_mechanism_analysis.png`
- `paper_assets/figures/fig_efficiency_tradeoff__mosi__iid__mae.png`

## Warnings
- efficiency_context_no_valid_points: dataset=mosi,partition=label_skew
- efficiency_context_no_valid_points: dataset=mosi,partition=modality_skew

## 论文撰写提示
- 将主结果表与效率表直接插入正文，鲁棒性/机制图放实验章节。
- 复核主指标方向（越大越好或越小越好）后，再写最终结论措辞。
- 若 warning 中存在缺失实验，建议补跑后重新导出。
