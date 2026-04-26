#!/bin/bash
# 集成测试脚本 - 完整流程验证
# 执行路径: followup-compliance-predictor/

set -e

echo "=========================================="
echo "集成测试: 出院随访依从性预测系统"
echo "=========================================="

# 1. 生成模拟数据
echo ""
echo "[1/5] 生成模拟数据..."
python -m src.cli.main --generate-data --output-dir ./data
echo "✓ 数据生成完成"

# 2. 训练模型
echo ""
echo "[2/5] 训练模型..."
python -m src.cli.main --train --data-dir ./data --output-dir ./output
echo "✓ 模型训练完成"

# 3. 预测（注意：model.pkl 而非 model.txt）
echo ""
echo "[3/5] 预测失访风险..."
python -m src.cli.main --predict --data-dir ./data --model-path ./output/model.pkl --output-dir ./output
echo "✓ 预测完成"

# 4. 完整流程
echo ""
echo "[4/5] 执行完整流程..."
python -m src.cli.main --full --data-dir ./data --output-dir ./output
echo "✓ 完整流程执行完成"

# 5. CLI 汇总验证
echo ""
echo "[5/5] CLI 汇总验证..."
npx ts-node cli/index.ts summary --data-dir ./output
echo "✓ CLI 汇总验证完成"

echo ""
echo "=========================================="
echo "集成测试完成!"
echo "=========================================="
echo ""
echo "预期输出文件:"
echo "  - output/report.html           (HTML 风险报告)"
echo "  - output/high_risk_patients.csv (高风险患者清单)"
echo "  - output/risk_report.csv       (完整风险报告)"
echo "  - output/risk_summary.json     (风险汇总)"
echo "  - output/feature_importance.svg (特征重要性)"
echo "  - output/roc_curve.svg        (ROC 曲线)"
echo "  - output/precision_recall_curve.svg (PR 曲线)"
echo "  - output/model.pkl            (训练模型)"
echo "  - output/model_features.json  (特征列表)"