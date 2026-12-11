"""Build the MarketOracle report's PNG gallery from the checked-in result files."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import dates as mdates, pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
ANALYSIS = REPORTS / "analysis"
FOLDS = ["2024H1", "2024H2", "2025H1", "2025H2", "2026H1", "2026H2"]
INK, MUTED, GRID = "#161616", "#595959", "#e2e2e2"
NAVY, TEAL, BRICK = "#454545", "#12666b", "#954127"


@lru_cache
def csv(name):
    path = ANALYSIS / name
    if not path.exists():
        path = ROOT / name
    return pd.read_csv(path)


FIGURE_TITLES_ZH = {
    'walk_forward': '六段滾動驗證設計',
    'market_benchmarks': '開盤前基準模型成績',
    'market_walkforward': '各測試期的開盤前基準成績',
    'strong_news_ablation': '固定行情後的新聞增量',
    'cash_news_pair': '控制現貨特徵的新聞消融',
    'rank_by_fold': '各期的個股相對排序表現',
    'news_fold_heatmap': '各種新聞輸入的逐段效果',
    'placebos': '篇數、錯配與舊聞對照',
    'sector_content_control': '同產業文字交換對照',
    'headline_types': '新聞類型與覆蓋率',
    'headline_cutoff': '新聞截止時間敏感度',
    'outlier_sensitivity': '排除高影響交易日的敏感度',
    'bootstrap_blocks': '信賴區間對區塊長度的敏感度',
    'historical_population': '不同股票群組的歷史排序增量',
    'market_regimes': '不同期貨市場狀態的新聞增量',
    'probability_scores': '方向預測的機率分數',
    'direction_offsets': '固定行情分類器後追加新聞修正',
    'realized_horizon_ic': '原收盤報酬模型在不同時距的表現',
    'retrained_horizons': '分開預測跳空與盤中報酬',
    'fresh_scores': '新期間的回歸與方向分類',
    'fresh_rank_intervals': '同 12 檔股票的歷史與新期間排序',
    'fresh_daily_rank': '新期間的每日排序差值',
    'case_examples': '六個新聞修正案例',
    'learner_rank_comparison': '不同方法的個股排序增量',
    'pca_representation': '訓練期 PCA 與固定隨機投影',
    'volatility_scaled': '以波動率標準化個股殘差',
    'year_stability': '各年度的 MSE 降幅',
    'r10_seed_boxplots': 'r10 的多次隨機種子驗證',
    'legacy_validation_pairs': '早期模型設定的驗證增益',
    'legacy_r10_test': '原始 r10 的逐段測試增益',
    'legacy_news_decay': '新聞時間加權的驗證探針',
}


def setup():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 9,
        "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.labelsize": 9, "axes.titlesize": 9, "axes.titleweight": "normal",
        "axes.unicode_minus": False, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": .65,
        "xtick.color": INK, "ytick.color": INK,
        "xtick.major.width": .65, "ytick.major.width": .65,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.direction": "out", "ytick.direction": "out",
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": "white",
    })


class Gallery:
    def __init__(self, out, pdf):
        self.out = out
        self.pdf = pdf
        self.items = []
        out.mkdir(parents=True, exist_ok=True)

    def new(self, title, subtitle, cols=1):
        width = 7.6 if cols == 2 else 6.4
        fig, axes = plt.subplots(1, cols, figsize=(width, 3.15), layout="constrained",
                                squeeze=False)
        fig.get_layout_engine().set(w_pad=.06, h_pad=.07, wspace=.055)
        fig._caption = (title, subtitle)
        return fig, axes[0]

    def save(self, fig, slug, section, caption, *sources):
        number = len(self.items) + 1
        stem = f"{number:02d}_{slug}"
        title, subtitle = fig._caption
        if len(fig.axes) == 2 and slug != "news_fold_heatmap":
            left, right = fig.axes
            labels = [tick.get_text() for tick in left.get_yticklabels()]
            if labels and labels == [tick.get_text() for tick in right.get_yticklabels()]:
                right.tick_params(labelleft=False, length=0, axis="y")
                if left.get_ylabel() == right.get_ylabel():
                    right.set_ylabel("")
            a, b = left.get_legend(), right.get_legend()
            if a and b and [x.get_text() for x in a.get_texts()] == [x.get_text() for x in b.get_texts()]:
                b.remove()
            for tag, ax in zip(("(a)", "(b)"), (left, right)):
                heading = ax.get_title(loc="left")
                ax.set_title(f"{tag}   {heading}" if heading else tag, loc="left", pad=7)
        if slug in {"walk_forward", "news_fold_heatmap", "historical_population",
                    "strong_news_ablation", "case_examples"}:
            fig.set_figheight(3.75)
        if slug == "fresh_daily_rank":
            fig.set_figwidth(7.6)
        subject = f"Figure {number}. {title}"
        # Native vector rendering retains glyphs and linework in the PDF.
        if self.pdf is not None:
            self.pdf.savefig(fig)
            fig.savefig(self.out / f"{stem}.svg", metadata={"Title": subject, "Description": subtitle}, bbox_inches="tight", pad_inches=.045)
            fig.savefig(self.out / f"{stem}.png", dpi=400, bbox_inches="tight", pad_inches=.045)
        elif not all((self.out / f"{stem}.{ext}").is_file() for ext in ("png", "svg")):
            raise FileNotFoundError(f"Generate {stem} before updating its index.")
        plt.close(fig)
        self.items.append((number, section, FIGURE_TITLES_ZH[slug], caption, stem, sources))

    def index(self, path):
        lead = """# MarketOracle 論文圖表集

[實驗總表](ANALYSIS.md) · [新聞證據與方法](NEWS_EVIDENCE.md) · [歷史實驗詳表](ANALYSIS_HISTORY.md) · [向量 PDF 圖集](../output/pdf/MarketOracle_Figures.pdf)

本頁收錄 31 張論文圖件的中文圖說與資料來源。每張圖另附可編輯的向量 SVG 與 400 dpi PNG。圖內標籤、圖例與座標軸使用英文。

MSE 為預測 log 報酬的均方誤差。方向準確率排除實際零報酬。Rank IC 為每日個股預測與實際報酬的 Spearman 等級相關，再對日期取平均。pp 代表個百分點。
"""
        primary = [
            (4, "控制行情後的新聞增量"), (6, "歷史六段的個股排序"),
            (9, "同產業的文字交換對照"), (19, "隔夜與盤中報酬"),
            (21, "新期間的排序驗證"),
        ]
        primary_links = " · ".join(f"[圖 {n}　{title}](#figure-{n})" for n, title in primary)
        chunks = [lead, "## 正文建議圖件\n\n" + primary_links]
        groups = list(dict.fromkeys(row[1] for row in self.items))
        chunks.append("## 圖表索引\n\n" + " · ".join(
            f"[{name}](#group-{i})" for i, name in enumerate(groups, 1)
        ))
        prefix = self.out.relative_to(path.parent).as_posix()
        for i, name in enumerate(groups, 1):
            chunks.append(f'<a id="group-{i}"></a>\n\n## {name}')
            for number, section, title, caption, stem, sources in self.items:
                if section == name:
                    links = " · ".join(f"[{source}]({source})" for source in sources)
                    url = f"{prefix}/{stem}"
                    chunks.append(
                        f'<a id="figure-{number}"></a>\n\n### 圖 {number}　{title}\n\n'
                        f'{caption}\n\n[![{title}]({url}.png)]({url}.png)\n\n'
                        f'[SVG]({url}.svg) · [PNG]({url}.png) · {links}'
                    )
        chunks.append("""## 重繪方式

在 MarketOracle 根目錄使用已安裝 pandas、NumPy 和 Matplotlib 的 Python 執行。

```bash
python scripts/analysis/plot_report_gallery.py
```
""")
        path.write_text("\n\n".join(chunks) + "\n", encoding="utf-8")


def decor(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, linewidth=.5)
    ax.tick_params(axis="both", length=2.5, pad=3)


def trend(ax, data, label, color=TEAL):
    ax.plot(data.index, data.to_numpy(), color=color, marker="s" if color == NAVY else "o",
            linestyle="--" if color == NAVY else "-", lw=1.35, markersize=3.5, label=label)


def legend(ax, loc="best"):
    ax.legend(loc=loc, frameon=False, fontsize=8, handlelength=1.6)


def bars(ax, labels, values, axis_label, fmt=".2f", colors=None):
    artist = ax.barh(np.arange(len(labels)), values, color=colors or TEAL, height=.60)
    ax.invert_yaxis()
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel(axis_label)
    ax.margins(x=.19)
    ax.bar_label(artist, padding=3, fmt=f"%{fmt}", fontsize=8)
    ax.axvline(0, color=NAVY, linewidth=.85, zorder=1)
    decor(ax, "x")


def forest(ax, data, labels, center, low, high, xlabel, digits=3):
    x = data[center].to_numpy()
    lo, hi = data[low].to_numpy(), data[high].to_numpy()
    for i, value in enumerate(x):
        color = TEAL if value >= 0 else BRICK
        ax.hlines(i, lo[i], hi[i], color=color, linewidth=1.2)
        ax.vlines([lo[i], hi[i]], i-.07, i+.07, color=color, linewidth=.85)
        ax.plot(value, i, marker="o", markersize=4, color=color)
        ax.text(1.012, i, f"{value:+.{digits}f}", transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=8, color=color)
    ax.text(1.012, 1.025, "Estimate", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=7.5, color=MUTED)
    lo_bound = min(0, np.min(lo), np.min(x))
    hi_bound = max(0, np.max(hi), np.max(x))
    pad = max(hi_bound - lo_bound, .001)
    ax.set_xlim(lo_bound - .08 * pad, hi_bound + .055 * pad)
    ax.set_ylim(len(x) - .45, -.55)
    ax.set_yticks(np.arange(len(x)), labels)
    ax.set_xlabel(xlabel)
    ax.axvline(0, color=NAVY, linewidth=.7, linestyle="--")
    decor(ax, "x")


def pairs(ax, labels, before, after, xlabel, digits=3):
    x = np.arange(len(labels))
    for i, (l, r) in enumerate(zip(before, after)):
        ax.plot([l, r], [i, i], linewidth=1.15, color="#9b9b9b", zorder=2)
    ax.scatter(before, x, color=NAVY, marker="s", s=22, label='No news', zorder=3)
    ax.scatter(after, x, color=TEAL, s=24, label='With news', zorder=4)
    for i, (l, r) in enumerate(zip(before, after)):
        ax.annotate(f"{l:.{digits}f}", (l, i), xytext=(0, 6),
                    textcoords="offset points", ha="center", color=NAVY, fontsize=8)
        ax.annotate(f"{r:.{digits}f}", (r, i), xytext=(0, -6),
                    textcoords="offset points", ha="center", va="top", color=TEAL, fontsize=8)
    ax.set_yticks(x, labels)
    ax.set_ylim(len(x) - .42, -.58)
    ax.margins(x=.23)
    ax.set_xlabel(xlabel)
    decor(ax, "x")


def benchmark_figures(g):
    section = '評估設計與主結果'
    splits = csv("results/splits.csv")
    fig, (ax,) = g.new('Walk-forward evaluation design', 'Each row represents one fold. Numbers indicate test stock-days.')
    for y, row in enumerate(splits.itertuples()):
        for key, color, name in (("train", "#CBDAE8", 'Training'), ("validation", "#ECA964", 'Validation'),
                                 ("test", TEAL, 'Test')):
            start, end = (mdates.date2num(pd.Timestamp(getattr(row, f"{key}_{v}"))) for v in ("start", "end"))
            ax.barh(y, end - start + 1, left=start, height=.55, color=color, label=name if y == 0 else None)
        ax.text(end + 13, y, f"{row.test_samples:,}", va="center", fontsize=10)
    ax.set_yticks(range(len(splits)), splits.fold)
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y/%m"))
    ax.margins(x=.055)
    decor(ax, "x")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.006), borderaxespad=0, ncols=3, frameon=False, fontsize=8)
    g.save(fig, "walk_forward", section, '每列為一個切分，依序標示訓練期、驗證期及測試期。切分交界保留清除日，右側數字是測試股票日數。',
           "../results/splits.csv")

    price = csv("r38_overnight.csv").query("fold == 'pooled'").set_index("model")
    new = csv("r39_preopen.csv").query("fold == 'pooled'").set_index("model")
    regime = csv("r44_news_salience/pooled.csv").query("segment == 'all' and variant == 'regime'").iloc[0]
    fig, (a, b) = g.new('Pre-open benchmark performance', 'Test metrics across 34,092 historical stock-days.',
                         cols=2)
    bars(a, ['Zero return', 'r38 Night session', 'r38 Full', 'r39 Full regression', 'r44 News regression'],
         [price.iloc[0].zero_mse_x1e4, price.loc["price_tx"].mse_x1e4,
          price.loc["price_tx_nasdaq_stock"].mse_x1e4, new.loc["open_stock_ridge"].mse_x1e4,
          regime.mse_x1e4], 'Test MSE (×10$^4$)', colors=[NAVY]*4+[TEAL])
    bars(b, ['r38 Night session', 'r39 Regression', 'r44 Regression', 'r39 Classifier'],
         [price.loc["price_tx"].da_pct, new.loc["open_stock_ridge"].da_pct,
          regime.da_pct, new.loc["open_compact_logistic"].da_pct],
         'Directional accuracy (%)', colors=[NAVY]*3+[TEAL])
    g.save(fig, "market_benchmarks", section, '兩個分圖分別呈現回歸誤差與方向準確率，涵蓋不同模型。方向最高的 60.80% 來自僅使用行情的分類器。',
           "analysis/r38_overnight.csv", "analysis/r39_preopen.csv", "analysis/r44_news_salience/pooled.csv")

    fig, (a, b) = g.new('Pre-open benchmark performance by fold', 'MSE and directional accuracy across the six historical test folds.', cols=2)
    test = csv("r39_preopen.csv").query("split == 'test' and fold != 'pooled'")
    for name, label, color in [("r38_tx", 'r38 Night session', NAVY), ("open_stock_ridge", 'r39 Pre-open regression', TEAL),
                               ("open_compact_logistic", 'r39 Pre-open classifier', BRICK)]:
        values = test.query("model == @name").set_index("fold").reindex(FOLDS)
        if values.mse_x1e4.notna().any():
            trend(a, values.mse_x1e4, label, color)
        trend(b, values.da_pct, label, color)
    for ax, text in [(a, "MSE (×10$^4$)"), (b, 'Directional accuracy (%)')]:
        ax.set_ylabel(text)
        legend(ax)
        decor(ax)
    g.save(fig, "market_walkforward", section, '比較六段歷史測試的 MSE 與方向準確率。方向指標排除實際零報酬；分類器不輸出預測報酬，因此不計回歸 MSE。',
           "analysis/r39_preopen.csv")

    primary = csv("r42_strong_controls/pooled.csv").query("reference == 'strong_base'").set_index("variant")
    fig, (ax,) = g.new('Incremental value of news under fixed market controls',
                       'r42 return prediction with paired five-session block-bootstrap intervals.')
    order = ["own_finbert", "own_tone", "own_lexical", "activity", "shuffled_tone", "market_tone"]
    forest(ax, primary.loc[order], ['Own-stock headlines + FinBERT', 'Own-stock headlines + tone', 'Own-stock lexical features', 'Headline counts only',
                                  'Permuted stock labels', '0050 ETF headlines'],
           "mse_gain_pct", "mse_ci_lo", "mse_ci_hi", 'Relative MSE reduction vs. no news (%)')
    g.save(fig, "strong_news_ablation", section, '各模型在 34,092 筆歷史股票日共用 r39 完整 Ridge 基準。點為合併測試的相對 MSE 降幅，線為配對五交易日區塊 bootstrap 的 95% 信賴區間。完整 FinBERT 表徵使 MSE 下降 0.230%。',
           "analysis/r42_strong_controls/pooled.csv")

    fin = csv("r40_finbert/pooled.csv")
    fig, (a, b) = g.new('News ablation with cash-market controls', 'The return regression and direction classifier were trained separately.', cols=2)
    for ax, kind, metric, label, digits in ((a,"return","test_mse_x1e4",'Test MSE (×10$^4$)',3),
                                            (b,"direction","test_da_pct",'Directional accuracy (%)',2)):
        d = fin.query("kind == @kind").set_index("variant")
        pairs(ax, ['Prior session, 13:30', 'Target session, 09:00'],
              d.loc[["close_base","open_cash_base"],metric], d.loc[["close_news","open_cash_news"],metric],
              label, digits)
    legend(a, "lower right")
    legend(b, "lower right")
    g.save(fig, "cash_news_pair", section, '各時點的有無新聞模型使用相同的現貨特徵。09:00 版可納入隔夜標題。回歸與方向分類分別訓練。',
           "analysis/r40_finbert/pooled.csv")

    fig, (a, b) = g.new('Cross-sectional ranking performance by fold', 'Each estimator has its own matched no-news control.', cols=2)
    for ax, source, metric, yes, title in [
        (a, "r41_stock_specific/folds.csv", "test_ic", "own_full", 'r41 Relative-return regression'),
        (b, "r50_rank_target/folds.csv", "test_ic", "own_salience", 'r50 Direct rank prediction')]:
        v = csv(source).pivot(index="fold", columns="variant", values=metric).reindex(FOLDS)
        trend(ax, v["base"], 'No news', NAVY)
        trend(ax, v[yes], 'With news', TEAL)
        ax.set_title(title, loc="left")
        ax.set_ylabel("Rank IC")
        ax.set_ylim(.045,.25)
        legend(ax, "upper left")
        decor(ax)
    g.save(fig, "rank_by_fold", section, 'Rank IC 為每天個股預測與實際報酬的 Spearman 相關，再跨日期平均。r41 相對報酬模型六段皆改善，r50 另以排名為訓練目標。',
           "analysis/r41_stock_specific/folds.csv", "analysis/r50_rank_target/folds.csv")

    d = csv("r42_strong_controls/folds.csv").query("split == 'test'").pivot(
        index="variant", columns="fold", values="mse_x1e4").reindex(columns=FOLDS)
    order = ["own_finbert","own_tone","own_lexical","own_tone_0845","own_peer_tone","market_tone","shuffled_tone"]
    gain = 100 * (1 - d.loc[order].div(d.loc["strong_base"], axis=1))
    fig, (ax,) = g.new('Fold-level effect of alternative news inputs', 'Relative test MSE reduction against the same-fold r39 Ridge benchmark.')
    bound = np.max(np.abs(gain.to_numpy()))
    tile = ax.pcolormesh(np.arange(gain.shape[1] + 1) - .5, np.arange(gain.shape[0] + 1) - .5,
                         gain.to_numpy(), cmap="BrBG", norm=TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound))
    ax.invert_yaxis()
    ax.set_xticks(range(len(FOLDS)), FOLDS)
    ax.set_yticks(range(len(order)), ['Own-stock FinBERT','Own-stock tone','Own-stock lexical features','08:45 news cutoff',
                                      'Own and peer tone','0050 ETF tone','Permuted stock tone'])
    for i, j in np.ndindex(gain.shape):
        value = gain.iloc[i,j]
        ax.text(j, i, f"{value:+.2f}", ha="center", va="center",
                color="white" if abs(value) > .65 * bound else INK, fontsize=8)
    colorbar = fig.colorbar(tile, ax=ax, pad=.02, label='MSE reduction (%)')
    colorbar.solids.set_rasterized(False)
    ax.tick_params(length=0)
    g.save(fig, "news_fold_heatmap", section, '每格是相對同段無新聞 Ridge 的 MSE 降幅。正值表示誤差降低，色階中心表示零變化。',
           "analysis/r42_strong_controls/folds.csv")



def robustness_figures(g):
    section = '新聞對照與穩健性'
    d = csv("r41_stock_specific/pooled.csv").set_index("variant")
    order = ["base","news_activity","own_shuffled","own_previous","own_full"]
    fig, (a,b) = g.new('News-input placebo tests', 'All r41 variants use identical market controls and test observations.', cols=2)
    labels = ['No news', 'Headline counts only', 'Same-day permuted stock', 'Previous-session headlines', 'Matched current headlines']
    colors = [NAVY]*4+[TEAL]
    bars(a, labels, d.loc[order].ic, "Rank IC", ".3f", colors)
    bars(b, labels, d.loc[order].mse_gain_pct, 'Relative MSE reduction vs. no news (%)', ".3f", colors)
    g.save(fig,"placebos",section,'r41 各組使用相同的行情基準與歷史測試資料。正確配對的當期標題，其排序增益高於篇數、同日錯配及前一交易日標題。',
           "analysis/r41_stock_specific/pooled.csv")

    d = csv("r54_sector_placebo/pooled.csv").query("scope == 'eligible_to_swap' and variant == 'matched'").set_index("reference")
    order = ["base","same_sector_shuffle","content_only_shuffle"]
    fig,(a,b) = g.new('Within-industry permutation controls', '28,684 eligible stock-days. Both permutation schemes preserve industry and date.',
                       cols=2)
    labels = ['No-news control','Permuted text and counts','Permuted text, counts fixed']
    forest(a,d.loc[order],labels,"mse_gain_pct","mse_ci_lo","mse_ci_hi",'MSE reduction (%)')
    forest(b,d.loc[order],labels,"ic_gain","ic_ci_lo","ic_ci_hi",'Change in Rank IC')
    g.save(fig,"sector_content_control",section,'限定 28,684 筆可交換新聞的股票日。固定日期、產業及各股篇數後，正確配對相對交換文字版使 MSE 下降 0.277%。線為配對區塊 bootstrap 的 95% 信賴區間。',
           "analysis/r54_sector_placebo/pooled.csv")

    d = csv("r51_headline_types/pooled.csv").query("segment == 'all'").set_index("variant")
    c = csv("r51_headline_types/coverage.csv").set_index("variant")
    order = ["r41","ex_recap","fundamental_only","recap_only","ex_forum"]
    labels = ['All headlines','Exclude price recaps','Fundamentals only','Price recaps only','Exclude forums']
    fig,(a,b) = g.new('Headline categories and coverage', 'Each filter defines a distinct news input, compared with the common no-news control.',cols=2)
    forest(a,d.loc[order],labels,"mse_gain_pct","mse_ci_lo","mse_ci_hi",'Relative MSE reduction (%)')
    bars(b,labels,c.loc[order].coverage_pct,'Stock-day coverage (%)',".1f",[NAVY]*5)
    g.save(fig,"headline_types",section,'各類標題以同一無新聞模型為基準。基本面類包括財報、訂單等企業事件。覆蓋率為至少有一則符合條件標題的股票日比例。',
           "analysis/r51_headline_types/pooled.csv","analysis/r51_headline_types/coverage.csv")

    d = csv("r57_news_clock.csv").query("cutoff != 'base'").set_index("cutoff")
    fig,(a,b) = g.new('Sensitivity to the headline cutoff', 'Market features are held fixed across news cutoff times.',cols=2)
    forest(a,d,list(d.index),"mse_gain_pct","ci_lo","ci_hi",'MSE reduction (%)')
    bars(b,list(d.index),d.stock_day_news_coverage_pct,'Stock-day coverage (%)',".1f",[NAVY]*len(d))
    g.save(fig,"headline_cutoff",section,'市場特徵固定，只調整新聞截止時間。線為配對五交易日區塊 bootstrap 的區間。06:00 的降幅仍為正，00:00 的區間跨零。',
           "analysis/r57_news_clock.csv")

    d = csv("r58_outlier_check.csv")
    order = ["all","exclude_top_1pct_volatility","exclude_top_5pct_volatility","remove_10_most_favorable_days"]
    labels = ['All dates','Exclude most volatile 1%','Exclude most volatile 5%','Exclude 10 largest gains']
    fig,(a,b) = g.new('Sensitivity to influential sessions', 'Point estimates after removing the indicated dates from evaluation.',cols=2)
    for ax,model in [(a,"r41"),(b,"r42")]:
        v = d.query("model == @model").set_index("scenario").loc[order]
        bars(ax,labels,v.mse_gain_pct,'MSE reduction (%)',".3f")
        ax.set_title(model,loc="left",fontweight="bold")
    g.save(fig,"outlier_sensitivity",section,'各列依指定規則移除日期，再計算同模型的 MSE 降幅。即使排除對新聞最有利的十天，r42 的 MSE 仍低 0.139%。',"analysis/r58_outlier_check.csv")

    d = csv("r43_news_evidence.csv").query("segment == 'overall'").set_index("comparison")
    keys = ["現貨控制・MSE","最強行情版・個股語氣","最強行情版・打亂對照","最強行情版・篇數對照"]
    fig,(ax,) = g.new('Bootstrap block-length sensitivity', 'Point estimates are fixed and only the resampling block length changes.')
    offsets = [-.24,-.08,.08,.24]
    for block,offset,col in zip((1,5,10,20),offsets,("#547698",TEAL,"#A86648","#625590")):
        center = d.loc[keys,"mse_gain_pct"].to_numpy()
        lo = d.loc[keys,f"mse_ci{block}_lo"].to_numpy()
        hi = d.loc[keys,f"mse_ci{block}_hi"].to_numpy()
        ax.errorbar(center,np.arange(len(keys))+offset,xerr=[center-lo,hi-center],fmt="o",
                    color=col,capsize=3,label="1 session" if block == 1 else f"{block} sessions")
    ax.set_yticks(range(len(keys)),['Cash prices + news','Market controls + tone','Matched vs. permuted','Text vs. counts'])
    ax.invert_yaxis()
    ax.set_xlim(-.025,.75)
    ax.axvline(0,color=NAVY,lw=.9)
    ax.set_xlabel('MSE reduction (%)')
    decor(ax,"x")
    legend(ax)
    g.save(fig,"bootstrap_blocks",section,'點估計與比較對象固定，只改變重抽樣的區塊長度。線為 1、5、10、20 個交易日區塊下的配對 95% 信賴區間。',
           "analysis/r43_news_evidence.csv")

    d = csv("r49_population_check/pooled.csv").set_index("population")
    order = ["historical_all","historical_full_50_days","historical_semiconductors",
             "historical_non_semiconductors","historical_without_tsmc","historical_same_12"]
    fig,(ax,) = g.new('Historical ranking effects across stock groups','Identical r41 forecasts are scored on different subsets of the historical test sample.')
    forest(ax,d.loc[order],['All stocks','Complete 50-stock sessions','Semiconductors','Other industries','Exclude TSMC','Same 12 as holdout'],
           "ic_gain","ic_ci_lo","ic_ci_hi",'Change in Rank IC vs. no news')
    g.save(fig,"historical_population",section,'用相同 r41 預測評估不同股票與日期範圍。非半導體組及排除台積電後，排序增量仍為正。線為配對區塊 bootstrap 信賴區間。',
           "analysis/r49_population_check/pooled.csv")

    d = csv("r44_news_salience/pooled.csv").query("variant == 'r41'").set_index("segment")
    order = ["all","weak_market","large_market"]
    labels = ['All sessions','Futures move ≤ 0.5%','Futures move > 0.5%']
    fig,(a,b) = g.new('News effects by futures-market regime','Groups use the absolute pre-open futures move. Intervals are paired 95% bootstrap intervals.',cols=2)
    forest(a,d.loc[order],labels,"da_gain_pp","da_ci_lo","da_ci_hi",'Accuracy change (pp)')
    forest(b,d.loc[order],labels,"ic_gain","ic_ci_lo","ic_ci_hi",'Change in Rank IC')
    g.save(fig,"market_regimes",section,'以開盤前已知的期貨絕對漲跌分組。開盤變動較小的 282 日中，方向準確率增量為 0.55 個百分點。線為配對 95% 信賴區間。',
           "analysis/r44_news_salience/pooled.csv")

    d = csv("r60_probability_evidence.csv")
    fig,(a,b) = g.new('Probability forecast performance', 'Cash-price and full-market classifiers have separate matched controls.',cols=2)
    order = ["open_cash_news","open_own","open_own_peer","open_own_market"]
    labels = ['Cash + own-stock news','Full + own-stock news','Full + peer news','Full + 0050 news']
    for ax,name,title in [(a,"logloss","Log Loss"),(b,"brier","Brier")]:
        rows = d.query("loss == @name and reference in ['open_cash_base', 'open_base']").set_index("variant")
        forest(ax,rows.loc[order],labels,"gain_pct","ci_lo","ci_hi",'Relative loss reduction (%)')
        ax.set_title(title,loc="left",fontweight="bold")
    g.save(fig,"probability_scores",section,'現貨分類器與完整行情分類器各有配對基準。現貨控制下加新聞後，Log Loss 和 Brier 分數下降；完整行情控制下未見穩定改善。',
           "analysis/r60_probability_evidence.csv")

    variants = ["tone","finbert","tone_near_margin","shuffled"]
    p = csv("r45_direction_offset/pooled.csv").set_index("variant")
    fig,(ax,) = g.new('News adjustment to the fixed market classifier','The original market logits are held fixed. Adjustment strength is chosen on validation data.')
    forest(ax,p.loc[variants],['Own-stock tone','Full FinBERT features','Near-threshold adjustment','Permuted stock labels'],
           "da_gain_pp","da_ci_lo","da_ci_hi",'Accuracy change vs. r39 (pp)')
    g.save(fig,"direction_offsets",section,'原行情模型的方向分數固定，新聞修正強度由驗證期選擇。基準方向準確率為 60.80%，各新聞修正版均未帶來穩定提升。',
           "analysis/r45_direction_offset/pooled.csv")


def horizon_figures(g):
    section = '預測時距與新期間驗證'
    d = csv("r46_gap_diagnostics.csv").set_index("target")
    fig,(ax,) = g.new('Evaluation of the closing-return model by return horizon','r41 predictions are evaluated against three realized returns on 138 sampled sessions.')
    pairs(ax,['Close to close','Overnight gap','Open to close'],d.loc[["y","gap","intraday"]].ic_base,
          d.loc[["y","gap","intraday"]].ic_news,"Rank IC",3)
    legend(ax,"upper right")
    g.save(fig,"realized_horizon_ic",section,'將原本以收盤對收盤報酬訓練的 r41 分數，分別和 138 個抽樣日的三種實際報酬比較。排序相關最高的是隔夜跳空。',"analysis/r46_gap_diagnostics.csv")

    d = csv("r53_intraday_targets/pooled.csv").query("variant == 'news'").set_index("target")
    fig,(a,b) = g.new('Horizon-specific forecast models','Both models use identical pre-open inputs. The actual cash open enters the target only.',cols=2)
    for ax,field,lo,hi,label in [(a,"da_gain_pp","da_ci_lo","da_ci_hi",'Accuracy change (pp)'),
                                  (b,"mse_gain_pct","mse_ci_lo","mse_ci_hi",'MSE reduction (%)')]:
        forest(ax,d.loc[["gap","intraday"]],['Overnight gap','Open to close'],field,lo,hi,label)
    g.save(fig,"retrained_horizons",section,'兩個模型使用相同開盤前特徵，現貨開盤價只用於構造目標值。隔夜跳空方向準確率多 0.37 個百分點，盤中方向未見改善。線為配對 95% 信賴區間。',
           "analysis/r53_intraday_targets/pooled.csv")

    d = csv("r59_holdout_summary/forecast.csv")
    order = ["nov09_nov27","nov30_dec10","all_fresh"]
    names = ["Nov 9-27","Nov 30-Dec 10",'Combined (24 sessions)']
    fig,(a,b) = g.new('Regression and classification on new periods','Fixed training and validation protocol; 12 stocks and 288 stock-days.',cols=2)
    for ax,kind,col,axis,digits in [(a,"return","test_mse_x1e4",'Test MSE (×10$^4$)',3),
                                     (b,"direction","test_da_pct",'Directional accuracy (%)',2)]:
        p = d.query("kind == @kind").pivot(index="window",columns="variant",values=col).loc[order]
        pairs(ax,names,p["base"],p["own"],axis,digits)
    legend(a,"lower right")
    legend(b,"lower right")
    g.save(fig,"fresh_scores",section,'固定原訓練及驗證規則，於同 12 檔評估 288 筆。合計回歸 MSE 下降，改善主要來自第一段，合計方向準確率下滑。',
           "analysis/r59_holdout_summary/forecast.csv")

    latest = csv("r59_holdout_summary/ranking.csv").set_index("window")
    old = csv("r49_population_check/pooled.csv").set_index("population")
    d = pd.concat((old.loc[["historical_same_12"]],latest))
    fig,(ax,) = g.new('Ranking performance on the same 12 stocks', 'Paired Rank IC changes under the same stock universe across time.')
    forest(ax,d,['Historical (686 sessions)','Nov 9-27 (15 sessions)','Nov 30-Dec 10 (9 sessions)','Combined holdout (24 sessions)'],
           "ic_gain","ic_ci_lo","ic_ci_hi",'Change in Rank IC vs. no news')
    g.save(fig,"fresh_rank_intervals",section,'點為加新聞後的平均 Rank IC 變化，線為配對區塊 bootstrap 的 95% 信賴區間。歷史排序增益在合計 24 日的新期間未重現。',
           "analysis/r49_population_check/pooled.csv","analysis/r59_holdout_summary/ranking.csv")

    raw = pd.concat([csv(f"{folder}/paired_predictions.csv")
                     for folder in ("r47_frozen_rank","r59_fresh_rank")],ignore_index=True)
    raw = raw.query("variant in ['base','own']")
    ranks = raw.groupby(["target","variant"])[["prediction","y"]].rank()
    ranks = ranks.assign(target=raw.target,variant=raw.variant)
    ic = ranks.groupby(["target","variant"]).apply(lambda x: x.prediction.corr(x.y),
                                                      include_groups=False).unstack()
    fig,(ax,) = g.new('Daily Rank IC changes in the holdout','Daily Rank IC with news minus Rank IC without news, across the same 12 stocks.')
    delta = ic.own-ic["base"]
    ax.bar(range(len(delta)),delta,color=[TEAL if v>=0 else BRICK for v in delta],width=.72)
    show = range(0,len(delta),3)
    ax.set_xticks(list(show),[delta.index[i][5:] for i in show])
    ax.axhline(0,color=NAVY,lw=.9)
    ax.axvline(14.5,color=MUTED,ls="--",lw=1)
    ax.set_ylabel('Change in Rank IC')
    ax.set_xlabel('Target trading date (2026)')
    decor(ax)
    g.save(fig,"fresh_daily_rank",section,'每日以同 12 檔比較有無新聞的 Rank IC。正值表示有新聞版較好，24 日中有 8 日改善，虛線為兩段新期間的交界。',
           "analysis/r47_frozen_rank/paired_predictions.csv","analysis/r59_fresh_rank/paired_predictions.csv")

    d = csv("r55_news_examples.csv")
    fig,(ax,) = g.new('Selected forecast revisions','Predicted and realized log returns for three favorable and three unfavorable cases.')
    labels = [f"{r.target[5:]} · {r.stock}" for r in d.itertuples()]
    pairs(ax, labels, d.base_pct, d.news_pct, 'Log return (%)',2)
    ax.scatter(d.actual_pct,range(len(d)),marker="D",s=27,color=BRICK,label='Realized return',zorder=4)
    ax.axvline(0,color=MUTED,ls="--",lw=1)
    for i, value in enumerate(d.actual_pct):
        ax.annotate(f"{value:.2f}", (value, i), xytext=(10, 0), textcoords="offset points",
                    color=BRICK, va="center", fontsize=8)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.006), borderaxespad=0, ncols=3, frameon=False, fontsize=8)
    g.save(fig,"case_examples",section,'分別選取向上修正且誤差改善、向下修正但誤差變大的典型案例。圖上配對顯示有無新聞的預測與實際 log 報酬。',
           "analysis/r55_news_examples.csv")


def extension_figures(g):
    section = '替代模型與分組分析'
    choices = [("r41_stock_specific/pooled.csv","own_full"),
               ("r50_rank_target/pooled.csv","own_salience"),
               ("r52_nonlinear_rank/pooled.csv","news")]
    # All source tables store the same increment fields, relative to each model's own baseline.
    d = pd.DataFrame([csv(file).set_index("variant").loc[name] for file,name in choices])
    fig,(ax,) = g.new('Cross-sectional ranking effects by estimator','Each estimator is compared with its corresponding no-news model.')
    forest(ax,d,['r41 Relative-return Ridge','r50 Direct rank regression','r52 Gradient-boosted trees'],
           "ic_gain","ic_ci_lo","ic_ci_hi",'Change in Rank IC')
    g.save(fig,"learner_rank_comparison",section,'比較 r41 相對報酬回歸、r50 直接排名與 r52 梯度提升樹。各方法以同一架構的無新聞模型為基準。',*[f"analysis/{p}" for p,_ in choices])

    d = csv("r48_pca_ablation/pooled.csv").query("segment == 'all' and reference == 'r41'").set_index("variant")
    order = ["pca16","pca64","pca96","pca64_salience"]
    fig,(ax,) = g.new('Training-only PCA versus random projection',
                       'PCA uses 39,395 early training headlines. The reference is the r41 random projection.')
    forest(ax,d.loc[order],['16 components','64 components','96 components','64 components + salience'],
           "ic_gain","ic_ci_lo","ic_ci_hi",'Change in Rank IC vs. random projection', digits=4)
    g.save(fig,"pca_representation",section,'PCA 只用最早訓練期的 39,395 則標題。以 r41 的固定隨機投影為基準，提高 PCA 維度沒有改善個股排序。',"analysis/r48_pca_ablation/pooled.csv")

    d = csv("r56_volatility_sensitivity/pooled.csv").query("segment == 'all' and variant != 'base'").set_index("variant")
    order = ["news","news_salience"]
    fig,(a,b) = g.new('Volatility-normalized residual training','Stock residuals are scaled by trailing 20-session volatility before training.',cols=2)
    for ax,center,lo,hi,title in [(a,"mse_gain_pct","mse_ci_lo","mse_ci_hi",'MSE reduction (%)'),
                                    (b,"ic_gain","ic_ci_lo","ic_ci_hi",'Change in Rank IC')]:
        forest(ax,d.loc[order],['Own-stock headlines','Headlines + salience'],center,lo,hi,title)
    g.save(fig,"volatility_scaled",section,'訓練前以過去 20 個交易日波動率縮放殘差。新聞增量在替代目標下仍可觀察到，整體 MSE 仍高於 r44。',
           "analysis/r56_volatility_sensitivity/pooled.csv")

    d = csv("r43_news_evidence.csv")
    fig,(ax,) = g.new('MSE reductions across historical years','Individual years and the sample excluding the final 2026 fold are scored separately.')
    rows = d.query("comparison == '最強行情版・個股語氣'").set_index("segment")
    order = ["2024","2025","2026","exclude_2026H2"]
    vals = rows.loc[order].mse_gain_pct
    bars(ax,["2024","2025","2026",'Exclude 2026H2'],vals,'MSE reduction (%)',".3f",
         [TEAL if x>=0 else BRICK for x in vals])
    g.save(fig,"year_stability",section,'分年以及排除 2026H2 後，分別計算 r42 個股語氣相對完整行情基準的 MSE 差。圖為事後分組的點估計。',
           "analysis/r43_news_evidence.csv")


def val_pairs(left, right, left_variant="news", right_variant="news"):
    keys = ["backbone","seed","fold"]
    lhs = csv(left).query("variant == @left_variant").set_index(keys)
    rhs = csv(right).query("variant == @right_variant").set_index(keys)
    lhs_ratio = lhs.val_mse / lhs.val_mse_naive
    rhs_ratio = rhs.val_mse / rhs.val_mse_naive
    return (100 * (rhs_ratio - lhs_ratio)).dropna().rename("improvement").reset_index()


def legacy_figures(g):
    section = '早期架構與多隨機種子實驗'
    paths = {label: f"reports/multi_seed/{folder}/{run}/metrics_all.csv"
             for label,folder,run in [("r00","c10_seeds20","r00"),("r10","c10_seeds20","r10"),
                                      ("r21","c22_seeds20","r21"),("r22","c22_seeds20","r22"),
                                      ("r25","c25_seeds20","r25"),("r26","c27_seeds20","r26")]}
    d = val_pairs(paths["r10"],paths["r00"])
    fig,(ax,) = g.new('Repeated-seed validation results for r10',
                       'Each fold and architecture has 20 matched seed comparisons. Positive values favor r10.')
    for j,(arch,color) in enumerate([("lstm",NAVY),("transformer",TEAL)]):
        subset = d.query("backbone == @arch")
        sample = [subset.loc[subset.fold == fold,"improvement"].to_numpy() for fold in FOLDS]
        ax.boxplot(sample,positions=np.arange(len(FOLDS)) + (j-.5)*.31,widths=.25,
                   patch_artist=True,manage_ticks=False,showfliers=False,
                   boxprops={"facecolor":color,"edgecolor":color,"alpha":.65},
                   medianprops={"color":"white","linewidth":1.6},
                   whiskerprops={"color":color},capprops={"color":color})
        ax.plot([],[],lw=7,color=color,label=arch.upper())
    ax.axhline(0,color=MUTED,lw=1)
    ax.set_xticks(range(len(FOLDS)),FOLDS)
    ax.set_ylabel('Validation MSE-ratio reduction (pp)')
    decor(ax)
    legend(ax)
    g.save(fig,"r10_seed_boxplots",section,'每段與每個架構各有 20 組種子配對，正值代表 r10 驗證表現較好。箱體是四分位距，中央線為中位數，圖中省略鬚線外的點。',
           *[name.removeprefix("reports/") for name in (paths["r00"],paths["r10"])])

    fig,(ax,) = g.new('Validation gains across early specifications',
                       'Point estimates are paired means. Bars represent the 25th to 75th percentiles of pairing-level changes.')
    comparisons = [("r10","r00"),("r22","r21"),("r25","r21"),("r26","r10"),("r10","r10")]
    rows = []
    for ours,ref in comparisons:
        a = val_pairs(paths[ours],paths[ref],right_variant="price" if ours==ref else "news").improvement
        rows.append({"mean":a.mean(),"lo":a.quantile(.25),"hi":a.quantile(.75)})
    forest(ax,pd.DataFrame(rows),['r10 vs. r00','r22 vs. r21','r25 vs. r21','r26 vs. r10','r10 news vs. prices only'],
           "mean","lo","hi",'Validation MSE-ratio reduction (pp)')
    g.save(fig,"legacy_validation_pairs",section,'點為成對執行結果的平均，線為第 25 至 75 百分位。每列使用自己的比較基準，橫線呈現執行結果的離散程度。',
           *[file.removeprefix("reports/") for file in paths.values()])

    filename = "reports/multi_seed/c10_seeds20/r10/per_period_delta.csv"
    d = csv(filename)
    fig,(a,b) = g.new('Original r10 test gains by fold','Ensembles average 20 seeds; the reference is the price-only model with the same architecture.',cols=2)
    for name,col in [("lstm",NAVY),("transformer",TEAL)]:
        s = d.query("backbone == @name").set_index("fold").reindex(FOLDS)
        trend(a,-s["ΔMSE %"],name.upper(),col)
        trend(b,s["ΔDA pp"],name.upper(),col)
    for ax,label in [(a,'MSE reduction (%)'),(b,'Accuracy change (pp)')]:
        ax.set_ylabel(label)
        ax.axhline(0,color=MUTED,lw=.9)
        decor(ax)
        legend(ax)
    g.save(fig,"legacy_r10_test",section,'將 20 個隨機種子的預測平均後，與同一架構的純股價模型配對。此組是引入期貨基準前的歷史比較。',filename.removeprefix("reports/"))

    probe = ["probe_w_0.md","probe_w_0.5.md","probe_w_1.md","probe_w_2.md","probe_w_inf.md"]
    labels = ['Within 24 h','0.5 day','1 day','2 days','No decay']
    fig,(a,b) = g.new('Headline weighting in the validation probe','Ridge probes compare average validation R$^2$ across text representations and decay settings.',cols=2)
    for ax,target in [(a,"excess"),(b,"raw")]:
        rows = []
        for file in probe:
            part = (ANALYSIS/file).read_text(encoding="utf-8").split(f"## target: {target}",1)[1].split("## ",1)[0]
            mean = next(line for line in part.splitlines() if line.startswith("| mean |"))
            rows.append([float(x) for x in mean.strip("|").split("|")[1:]])
        vals = pd.DataFrame(rows,columns=["BGE",'Counts',"FinBERT",'Tone'],index=labels)
        for name,color in [("FinBERT",TEAL),("BGE",NAVY),('Tone',BRICK),('Counts',"#8561A2")]:
            trend(ax,vals[name],name,color)
        ax.set_title('Market-adjusted returns' if target=="excess" else 'Raw returns',loc="left",fontweight="bold")
        ax.set_ylabel('Validation R$^2$ (%)')
        ax.axhline(0,color=MUTED,lw=.9)
        decor(ax)
        legend(ax)
    g.save(fig,"legacy_news_decay",section,'Ridge 探針比較不同文字表徵與時間衰減的平均驗證 R²。依序為最後 24 小時、三種半衰期，以及不衰減。',
           *[f"analysis/{x}" for x in probe])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=ROOT / "output/pdf/MarketOracle_Figures.pdf")
    parser.add_argument("--index-only", action="store_true", help="Refresh the Chinese captions without redrawing the figures.")
    args = parser.parse_args()
    setup()
    out = REPORTS / "figures" / "marketoracle"

    def render(pdf):
        gallery = Gallery(out, pdf)
        benchmark_figures(gallery)
        robustness_figures(gallery)
        horizon_figures(gallery)
        extension_figures(gallery)
        legacy_figures(gallery)
        gallery.index(REPORTS / "FIGURES.md")

    if args.index_only:
        render(None)
    else:
        args.pdf.parent.mkdir(parents=True, exist_ok=True)
        with PdfPages(args.pdf, metadata={"Title": "MarketOracle research figures"}) as pdf:
            render(pdf)



if __name__ == "__main__":
    main()
