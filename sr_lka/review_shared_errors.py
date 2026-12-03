"""Build one offline contact sheet from the three heads' saved validation misses."""

import argparse
from functools import lru_cache
from html import escape
from pathlib import Path

from data import load_split
from runtime import atomic_file, read_json
from sr_lka.plot_math import raw_captions
from sr_lka.review_val import thumbnail


METHODS = ("math_free_gallery", "math_plane_gallery", "math_adaptive_real")
DATASETS = {"fashioniq": "FashionIQ", "cirr": "CIRR"}
PERCENTILES = (10, 50, 90)
encoded_thumbnail = lru_cache(maxsize=32)(thumbnail)


def select_cases(rows, bench):
    queries = {q.key: q for q in bench.queries}
    galleries = {category: set(ids) for category, ids in bench.galleries.items()}
    ordered, seen, same_top = [], set(), 0
    for row in rows:
        key = row["key"]
        q = queries[key]
        if (key in seen or (row["reference"], row["target"], row["edit"]) != (q.reference, q.target, q.caption)
                or set(row["rankings"]) != set(METHODS)):
            raise ValueError(f"Duplicate or mismatched validation record: {bench.dataset}/{key}")
        seen.add(key)
        gallery = galleries[q.category]
        ranks, predictions = [], set()
        for method in METHODS:
            score = row["rankings"][method]
            rank, subset, top = score["target_rank"], score["subset_rank"], score["top1_image"]
            if (type(rank) is not int or not 1 < rank < len(gallery)
                    or top not in gallery or top in {q.reference, q.target}):
                raise ValueError(f"Invalid gallery rank or prediction: {bench.dataset}/{key}/{method}")
            # The export contains queries missed at both official cutoffs by every head.
            if bench.dataset == "cirr":
                if type(subset) is not int or not 1 < subset < len(q.group) or subset > rank or rank <= 5:
                    raise ValueError(f"Expected a miss at global R@5 and subset R@1: {key}/{method}")
            elif subset is not None or rank <= 50:
                raise ValueError(f"Expected a miss at category R@10 and R@50: {key}/{method}")
            ranks.append(rank)
            predictions.add(top)
        same_top += len(predictions) == 1
        ordered.append((min(ranks), key, row))
    if len(ordered) < 3:
        raise ValueError(f"Need three distinct shared errors for {bench.dataset}, found {len(ordered)}")
    ordered.sort(key=lambda x: (x[0], x[1]))
    examples = []
    for percentile in PERCENTILES:
        position = (percentile * len(ordered) + 99) // 100
        best_rank, _, row = ordered[position - 1]
        examples.append((percentile, position, best_rank, row))
    return examples, same_top


def figure(bench, label, image_id, detail=""):
    encoded = encoded_thumbnail(bench.image_paths[image_id])
    return (f'<figure><figcaption>{escape(label)}</figcaption>'
            f'<img src="data:image/jpeg;base64,{encoded}" alt="{escape(label)} {escape(image_id)}">'
            f'<small>{escape(image_id)}</small><p>{escape(detail)}</p></figure>')


def dataset_section(bench, rows, data_root):
    examples, same_top = select_cases(rows, bench)
    ds = bench.dataset
    captions = raw_captions(data_root, ds, bench, {row["key"] for _, _, _, row in examples})
    cutoff = ("三种方法在对应类别图库中都没有把目标排进前 50 名。"
              if ds == "fashioniq" else "三种方法都没有把目标排进全库前 5 名，也没有把目标排在组内第一。")
    html = [f'<section><h2>{DATASETS[ds]}</h2><p>{cutoff} 这样的查询共有 <b>{len(rows):,}</b> 条，'
            f'其中 <b>{same_top:,}</b> 条的三个全库第一名是同一张图。</p>']
    for percentile, position, best, row in examples:
        key = row["key"]
        html.append(f'<article><h3>{percentile}% 分位 <small>第 {position:,} / {len(rows):,} 条'
                    f' · 查询 {escape(key)} · 最好全库排名 {best}</small></h3>'
                    f'<blockquote lang="en">{escape(captions[key])}</blockquote><div class="images">')
        html.append(figure(bench, "参考图", row["reference"]))
        html.append(figure(bench, "标注目标", row["target"]))
        for method in METHODS:
            score = row["rankings"][method]
            detail = f'标注目标全库第 {score["target_rank"]} 名'
            if ds == "cirr":
                detail += f'，组内第 {score["subset_rank"]} 名'
            html.append(figure(bench, method, score["top1_image"], detail))
        html.append('</div></article>')
    html.append('</section>')
    return ''.join(html), same_top


HEAD = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>验证集共同错例</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#21303a;background:#fff;font:16px/1.5 system-ui,sans-serif}
main{max-width:1250px;margin:auto;padding:1.5rem}h1,h2,h3{line-height:1.25}h2{margin:2rem 0 .25rem}
p{margin:.4rem 0}article{border-top:1px solid #bdc9cb;padding:.8rem 0;break-inside:avoid}
h3{font-size:1.03rem;margin:0}small{font-size:.81rem;color:#445960;overflow-wrap:anywhere}
h3 small{font-weight:400;margin-left:.45rem}blockquote{margin:.7rem 0;padding-left:.7rem;border-left:3px solid #4e787a;white-space:pre-wrap}
.images{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.6rem}
figure{margin:0}figcaption{font-weight:600;font-size:.86rem;overflow-wrap:anywhere}
figure img{display:block;width:100%;height:clamp(125px,16vw,210px);background:#f3f5f4;object-fit:contain}
figure p{font-size:.81rem;margin:.1rem 0}@media(max-width:650px){.images{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style><main><h1>验证集共同错例</h1>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--errors-dir", type=Path, default=Path("../CIR_data/runs/math_exploration_1203/shared_errors"))
    args = parser.parse_args()
    sections, common, total = [], 0, 0
    for ds, title in DATASETS.items():
        rows = read_json(args.errors_dir / f"{ds}.json")
        bench = load_split(args.data_root, ds, "val")
        section, count = dataset_section(bench, rows, args.data_root)
        sections.append(section)
        common += count
        total += len(rows)
        print(f"{title}: {count:,}/{len(rows):,} shared misses chose the same top-1 image.", flush=True)
    intro = (f'<p>两库共 {total:,} 条共同错例，其中 {common:,} 条的三种方法选中了同一张错误的第一名图片。</p>'
             '<p>每库按三种方法中最好的全库目标排名从前到后排序，同名次按查询 ID 的字符串顺序排列。'
             '将错例数分别乘以 10%、50%、90% 并向上取整，取对应位置各一例。</p>'
             '<p>每行后三列展示三个训练头各自的全库第一名，图下标出标注目标的排名。'
             'FashionIQ 的两条原始修改描述以 / 分隔。</p>')
    output = args.errors_dir / "index.html"
    with atomic_file(output, "w") as stream:
        stream.write(HEAD + intro + ''.join(sections) + "</main></html>")
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
