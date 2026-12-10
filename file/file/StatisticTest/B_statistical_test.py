import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


# =========================================================
# 1. 路径配置
# =========================================================

ROOT_DIR = r"D:\pythoncase\cervical_PTV"
METRIC_DIR = os.path.join(ROOT_DIR, "metrics")

metric_files = {
    "UNet": os.path.join(METRIC_DIR, "metrics_unet.csv"),
    "Attention U-Net": os.path.join(METRIC_DIR, "metrics_attention_unet.csv"),
    "UNet++": os.path.join(METRIC_DIR, "metrics_unetpp.csv"),
    "SegResNet": os.path.join(METRIC_DIR, "metrics_segresnet.csv"),
    "UNETR": os.path.join(METRIC_DIR, "metrics_unetr.csv"),
    "SwinUNETR": os.path.join(METRIC_DIR, "metrics_swinunetr.csv"),
    "Oursv2": os.path.join(METRIC_DIR, "metrics_oursv2.csv"),
}

OURS_NAME = "Oursv2"

METRICS = [
    "dice",
    "hd95",
    "surface_distance",
]


# =========================================================
# 2. 工具函数
# =========================================================

def holm_bonferroni(p_values):
    """
    Holm-Bonferroni 多重比较校正。
    """

    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)

    order = np.argsort(p_values)
    adjusted = np.empty(n, dtype=float)

    prev = 0.0

    for rank, idx in enumerate(order):
        adj_p = (n - rank) * p_values[idx]
        adj_p = min(adj_p, 1.0)
        adj_p = max(adj_p, prev)

        adjusted[idx] = adj_p
        prev = adj_p

    return adjusted


def p_to_star(p):
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    else:
        return "ns"


def format_p(p):
    if p < 0.001:
        return "<0.001"
    else:
        return f"{p:.4f}"


# =========================================================
# 3. 读取 csv
# =========================================================

def load_metrics(metric_files):
    data = {}

    for model_name, file_path in metric_files.items():
        if not os.path.exists(file_path):
            raise FileNotFoundError(
                f"\n找不到 {model_name} 的指标文件:\n"
                f"{file_path}\n\n"
                f"请先运行 01_save_metrics_csv.py 生成逐病例 csv。"
            )

        df = pd.read_csv(file_path)

        required_cols = ["case_id"] + METRICS

        for col in required_cols:
            if col not in df.columns:
                raise ValueError(
                    f"{file_path} 缺少列: {col}\n"
                    f"当前列名: {list(df.columns)}"
                )

        df = df[required_cols].copy()
        df["case_id"] = df["case_id"].astype(str)

        # 去掉 nan / inf
        for metric in METRICS:
            df[metric] = pd.to_numeric(df[metric], errors="coerce")

        data[model_name] = df

    return data


# =========================================================
# 4. 生成描述性统计结果
# =========================================================

def summarize_metrics(data):
    rows = []

    for model_name, df in data.items():
        row = {"model": model_name}

        for metric in METRICS:
            values = df[metric].replace([np.inf, -np.inf], np.nan).dropna().values

            row[f"{metric}_mean"] = np.mean(values)
            row[f"{metric}_std"] = np.std(values, ddof=1)

        rows.append(row)

    summary_df = pd.DataFrame(rows)
    return summary_df


# =========================================================
# 5. Wilcoxon 配对检验
# =========================================================

def compare_with_ours(data, ours_name="Oursv2"):
    if ours_name not in data:
        raise ValueError(f"找不到 {ours_name}")

    ours_df = data[ours_name]

    all_results = []

    for metric in METRICS:
        metric_results = []

        for model_name, model_df in data.items():
            if model_name == ours_name:
                continue

            merged = pd.merge(
                ours_df[["case_id", metric]],
                model_df[["case_id", metric]],
                on="case_id",
                suffixes=("_ours", "_base"),
                how="inner",
            )

            merged = merged.replace([np.inf, -np.inf], np.nan)
            merged = merged.dropna()

            if len(merged) == 0:
                raise ValueError(f"{ours_name} 和 {model_name} 在 {metric} 上没有可比较病例")

            ours_values = merged[f"{metric}_ours"].values
            base_values = merged[f"{metric}_base"].values

            try:
                stat, p_value = wilcoxon(
                    ours_values,
                    base_values,
                    alternative="two-sided",
                    zero_method="wilcox",
                )
            except ValueError:
                stat = np.nan
                p_value = 1.0

            if metric == "dice":
                # Dice 越大越好
                improvement = np.mean(ours_values - base_values)
            else:
                # HD95 / Surface Distance 越小越好
                improvement = np.mean(base_values - ours_values)

            metric_results.append({
                "metric": metric,
                "comparison": f"{ours_name} vs {model_name}",
                "n_cases": len(merged),
                "ours_mean": np.mean(ours_values),
                "base_mean": np.mean(base_values),
                "mean_improvement": improvement,
                "p_value": p_value,
            })

        # 同一个指标下，Oursv2 和多个模型比较，做 Holm 校正
        p_values = [r["p_value"] for r in metric_results]
        p_holm_values = holm_bonferroni(p_values)

        for r, p_holm in zip(metric_results, p_holm_values):
            r["p_holm"] = p_holm
            r["p_value_text"] = format_p(r["p_value"])
            r["p_holm_text"] = format_p(p_holm)
            r["significance"] = p_to_star(p_holm)

            all_results.append(r)

    result_df = pd.DataFrame(all_results)
    return result_df


# =========================================================
# 6. 主函数
# =========================================================

def main():
    print("=" * 100)
    print("读取逐病例指标 csv")
    print("=" * 100)

    data = load_metrics(metric_files)

    print("读取完成，模型包括:")
    for name in data.keys():
        print(" -", name)

    summary_df = summarize_metrics(data)

    summary_save_path = os.path.join(METRIC_DIR, "summary_mean_std.csv")
    summary_df.to_csv(summary_save_path, index=False, encoding="utf-8-sig")

    print("\n")
    print("=" * 100)
    print("各模型 mean ± std")
    print("=" * 100)
    print(summary_df)

    result_df = compare_with_ours(data, ours_name=OURS_NAME)

    result_save_path = os.path.join(METRIC_DIR, "wilcoxon_results.csv")
    result_df.to_csv(result_save_path, index=False, encoding="utf-8-sig")

    print("\n")
    print("=" * 100)
    print("Wilcoxon signed-rank test results")
    print("=" * 100)
    print(result_df)

    print("\n保存完成:")
    print("1.", summary_save_path)
    print("2.", result_save_path)


if __name__ == "__main__":
    main()