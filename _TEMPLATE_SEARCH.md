# 模板查重记录（新增/扩展模板前的 rg 证据）

> 规则来源：用户令「缺模板时先查重，再注册」。
> 用途：以后复核「这个模板是不是重复造轮子」时，直接看本文件，不必重跑一遍。
> 记录人 / 时间：2026-11-05（侯彭姣代谢组图集改用模板库时登记）。

## 查重方法

在仓库根目录跑（`rg` 为 ripgrep；`-F` 固定字符串、`-i` 忽略大小写）：

```bash
rg -n -i -F -- "<关键词>" drawing_yh     | wc -l
rg -n -i -F -- "<关键词>" example_gallery | wc -l
```

再用 `rg -n "^def " <候选目录>` 与 `drawing_yh/__init__.py` 的模块清单确认「有目录 ≠ 有可调用 API」。

## 关键词命中数（2026-11-05 实测）

| 关键词 | drawing_yh | example_gallery | 结论 |
|---|---|---|---|
| `box_strip` | 0 | 0 | 无同类，需注册 |
| `boxplot` | 10 | 1 | 只有 `proportion_strip`（fraction-by-age 专用）与 `box_plot/test.py` 脚本，**无可调用 API** |
| `jitter` | 13 | 3 | 同上，散点抖动只出现在脚本/其他模板内部 |
| `stacked` | 2 | 0 | 无分组堆叠柱模板（2 处均为注释/装饰线描述） |
| `histogram` | 5 | 0 | 全是 HMM 草稿里的 `np.histogram`，无直方图模板 |
| `hist(` | 0 | 0 | 无直方图模板 |
| `ellipse` | 103 | 5 | PCA 侧只有 `pca/PCA.py::plot_pca_with_ellipses`（存盘脚本，12–16 pt 硬编码、不返回 fig），无可组合 API |
| `clustermap` | 29 | 0 | 已有 `heatmap.clustermap_annot`（聚类热图），相关热图**复用**即可 |
| `correlation` | 109 | 8 | 已有 `heatmap_tile_style.plot_correlation_heatmap`（组织×基因集语义）/ `plot_tile_heatmap` |
| `dotplot` | 34 | 25 | 已有 `marker_dotplot`（scRNA marker 语义）与 `bubble_plot`（类别×类别） |
| `bubble` | 55 | 23 | `bubble_plot` 已存在，只缺连续色标参数 |

## 结构核对（`drawing_yh/__init__.py` 模块清单）

导出过的图表能力：`volcano / pca.parallel_centroid_guides / heatmap.* / dotplot / bubble /
proportion_strip / lollipop / tile_heatmap / assembly / chord / network / venn / dumbbell /
embedding / report`。
**没有**通用 box / 分组堆叠柱 / 分组横向柱 / 直方图 / 阈值散点。
另实测：`drawing_yh/box_plot/__init__.py`、`drawing_yh/bar/__init__.py`、
`drawing_yh/violin_plot/__init__.py` 原为 **0 字节空文件**（有目录、只有脚本，没有可调用 API）。

## 据此做出的决定

在既有 chart_type 目录内补 API（不新建体系、不重写已有模板）：

| 模块 | 新增/扩展 | 理由 |
|---|---|---|
| `drawing_yh/pca/__init__.py` | 新增 `pca_score_plot`、`_confidence_ellipse` | 只有存盘脚本，无可组合的 ax 级 API |
| `drawing_yh/box_plot/__init__.py`（原 0 字节） | 新增 `box_strip`、`box_stats` | 无通用箱线模板 |
| `drawing_yh/bar/__init__.py`（原 0 字节） | 新增 `grouped_stack_bar`、`grouped_hbar` | 无分组堆叠/分组横向柱模板 |
| `drawing_yh/histogram/`（新建包） | `hist_panel`、`hist_grid` | 全库无直方图模板 |
| `drawing_yh/scatter/threshold_scatter.py` | `threshold_scatter` | 无双连续变量+阈值高亮的散点模板（火山图仅 cover `y=-log10 p`） |
| `drawing_yh/bubble/bubble_plot.py` | 扩展可选参数 `colorbar=`、`xtick_rotation=` | 已有 bubble 模板，只缺连续色标/横排列名；**向后兼容**（默认行为不变） |
| `drawing_yh/heatmap/*` | 不新增 | 相关热图复用 `plot_tile_heatmap`（tile + 发散色标居中 0） |

## 向后兼容核对

- 只新增函数与**可选**关键字参数；未改动任何既有函数签名、默认值或 `__all__` 中已有条目的行为。
- `bubble_plot` 的 `colorbar=None`（默认）与 `xtick_rotation=90`（原硬编码 90）等价。
- 改动后 `python example_gallery/build_gallery.py` 全量重建通过（39 例），既有示例未报错。
