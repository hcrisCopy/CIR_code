"""Build an offline CIRR validation error browser from the evaluator's saved rankings."""

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageOps
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, scope_signature, summarize
from report import CIRR_COUNTS, SR_LKA_LABELS
from runtime import atomic_file, read_json


def review_data(run_dir, data_root):
    config = read_json(run_dir / "config.json")
    context = read_json(run_dir / "report_context.json")
    if (config["dataset"], config["split"]) != ("cirr", "val") or config["mode"] not in SR_LKA_LABELS:
        raise ValueError("Expected an SR-LKA CIRR validation evaluation.")
    bench = load_split(data_root, "cirr", "val", config["limit"])
    family = SR_LKA_LABELS[config["mode"]]
    label = context["method_label"]
    # The evaluator appends the trained architecture to the main SR-LKA display name.
    if label != family and not (config["mode"] == "sr_lka" and isinstance(label, str)
                                and label.startswith(family + " (") and label.endswith(")")):
        raise ValueError("The saved method label does not match the trained mode.")
    expected = {"dataset": "cirr", "split": "val",
                "partial": len(bench.queries) < bench.total_queries, "protocol": PROTOCOL,
                "queries": len(bench.queries), "scope_sha256": scope_signature(bench)}
    if bench.total_queries != CIRR_COUNTS["val"] or any(context[k] != v for k, v in expected.items()):
        raise ValueError("The saved evaluation does not match these CIRR validation annotations.")

    gallery = set(bench.galleries["cirr"])
    records = []
    cases = []
    sorted_shards = list(shards(len(bench.queries), config["batch_size"]))
    for start, end in tqdm(sorted_shards, desc="Read validation rankings", unit="shard"):
        path = shard_file(run_dir / "rankings", start, end, "json")
        part = read_json(path)
        for query, row in zip(bench.queries[start:end], part, strict=True):
            rank, subset = row["global_rank"], row["subset_rank"]
            top = row["global_top1"]
            if ((row["key"], row["category"]) != (query.key, query.category)
                    or type(rank) is not int or type(subset) is not int
                    or not 1 <= rank < len(gallery) or not 1 <= subset < len(query.group)
                    or not 0 <= rank - subset <= len(gallery) - len(query.group)
                    or top not in gallery or top == query.reference
                    or (top == query.target) != (rank == 1)
                    or (top in query.group and top != query.target and subset == 1)):
                raise ValueError(f"Inconsistent rank or image identity for query {query.key} in {path}")
            cases.append(dict(id=query.key, text=query.caption, reference=query.reference,
                              top=top, target=query.target, rank=rank, subset=subset))
        records.extend(part)
    summary = summarize("cirr", records)
    if {**context, **summary} != read_json(run_dir / "metrics.json"):
        raise ValueError("The saved validation metrics disagree with the ranking shards.")
    return bench, {"method": context["method_label"], "partial": context["partial"],
                   "metrics": summary["metrics"], "cases": cases}


def thumbnail(path):
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        image.thumbnail((384, 384), Image.Resampling.LANCZOS)
        output = BytesIO()
        image.save(output, format="JPEG", quality=82)
    return base64.b64encode(output.getvalue()).decode("ascii")


def script_json(value):
    # JSON strings can contain literal HTML end tags. Keep them inside the data element.
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


HTML_HEAD = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CIRR 验证集检索复盘</title>
<style>
*{box-sizing:border-box} body{margin:0;background:#f5f3ed;color:#202b33;font:16px/1.55 system-ui,sans-serif}
main{width:min(1120px,94%);margin:2rem auto 4rem} h1{margin:0;line-height:1.25;font-size:clamp(26px,4vw,42px)}
p{margin:.5rem 0} .muted,figcaption span{color:#536068} .toolbar{display:flex;gap:1rem;flex-wrap:wrap;margin:1.5rem 0}
label span{display:block;font-size:.875rem;font-weight:600} input,select,button{font:inherit;border:1px solid #98a3a5;
border-radius:.35rem;padding:.4rem .6rem;background:white;color:inherit} input{width:min(32ch,88vw)}
nav{display:flex;align-items:center;gap:.6rem;flex-wrap:wrap} button:enabled{cursor:pointer}button:disabled{opacity:.45}
article{background:white;border:1px solid #d6d8d2;border-radius:.55rem;padding:clamp(12px,2vw,24px);margin-top:1rem}
.detail{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:.6rem}
a{color:#006b61} h2{max-width:85ch;font-size:clamp(18px,2.3vw,25px);line-height:1.35;margin:1rem 0 1.3rem}
.images{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem} figure{margin:0}
figure img{width:100%;height:clamp(140px,22vw,310px);display:block;object-fit:contain;background:#f3f4f1}
figcaption{margin:.45rem 0} figcaption span{display:block;font:13px/1.5 ui-monospace,monospace;overflow-wrap:anywhere}
@media(max-width:620px){.images{grid-template-columns:1fr}figure img{height:230px}.toolbar{gap:.6rem}}
</style></head><body><main>
<h1>CIRR 验证集检索复盘</h1><p id="summary"></p>
<p class="muted">每条修改指令有一张标注目标图。排名按这张图计算，其他候选有时也可能符合指令。</p>
<p class="muted">全库排名比较整个验证图库中除参考图外的图片。组内排名只比较该查询官方分组中除参考图外的 5 张候选图。</p>
<div class="toolbar">
<label><span>查询 ID 或英文修改指令</span><input id="search" type="search" placeholder="输入 ID 或英文词组"></label>
<label><span>标注目标的全库排名</span><select id="global">
<option value="miss" selected>全部错例（第 2 名及以后）</option><option value="all">所有查询</option>
<option value="1">第 1 名</option><option value="2">第 2–5 名</option>
<option value="6">第 6–10 名</option><option value="11">第 11–50 名</option><option value="51">第 51 名及以后</option>
</select></label><label><span>标注目标的组内排名</span><select id="group"><option value="all">全部</option>
<option value="first">第 1 名</option><option value="miss">第 2 名及以后</option></select></label>
</div><nav aria-label="翻阅查询"><button type="button" id="previous">上一条</button><button type="button" id="next">下一条</button>
<span id="counter" aria-live="polite"></span></nav>
<article id="card" hidden><div class="detail"><a id="permalink"></a><strong id="ranks"></strong></div>
<h2 id="instruction" lang="en"></h2><div class="images" id="images"></div></article>
</main><script id="review" type="application/json">"""

HTML_END = """</script><script>
const data = JSON.parse(document.getElementById("review").textContent);
const el = id => document.getElementById(id);
const cases = data.cases;
const top1 = cases.filter(row => row.rank === 1).length;
el("summary").textContent = data.method + (data.partial ? " · 抽样验证" : " · 完整验证集") +
    " · " + cases.length + " 条查询 · " + (cases.length - top1) + " 条全库 Top-1 错例" +
    " · 全库 R@1 " + data.metrics["R@1"].toFixed(2) + "% · 组内 R@1 " + data.metrics["Rs@1"].toFixed(2) + "%";
const ranges = {all:[1,Infinity], miss:[2,Infinity], "1":[1,1], "2":[2,5],
                "6":[6,10], "11":[11,50], "51":[51,Infinity]};
let filtered = [], position = 0;

function readFilters() {
    const text = el("search").value.trim().toLowerCase();
    const [low, high] = ranges[el("global").value];
    const group = el("group").value;
    filtered = cases.filter(row => row.rank >= low && row.rank <= high &&
        (group === "all" || (group === "first") === (row.subset === 1)) &&
        (row.id.includes(text) || row.text.toLowerCase().includes(text)));
    position = 0;
}
function render() {
    const row = filtered[position];
    el("counter").textContent = row ? "第 " + (position + 1) + " 条，共 " + filtered.length + " 条" : "没有符合筛选条件的查询";
    el("previous").disabled = position === 0;
    el("next").disabled = position + 1 >= filtered.length;
    el("card").hidden = !row;
    if (!row) return;
    el("permalink").textContent = "查询 " + row.id;
    el("permalink").href = "#query=" + encodeURIComponent(row.id);
    el("permalink").title = "此链接可直接打开这条查询";
    el("ranks").textContent = "标注目标排名　全库第 " + row.rank + " 名　·　组内第 " + row.subset + " 名";
    el("instruction").textContent = row.text;
    el("images").replaceChildren();
    for (const [label, id] of [["参考图", row.reference], ["全库 Top-1", row.top], ["标注目标", row.target]]) {
        const figure = document.createElement("figure");
        const image = document.createElement("img");
        image.alt = label + " " + id;
        image.src = "data:image/jpeg;base64," + data.images[id];
        const caption = document.createElement("figcaption");
        caption.textContent = label;
        const name = document.createElement("span");
        name.textContent = id;
        caption.append(name);
        figure.append(image, caption);
        el("images").append(figure);
    }
}
function followHash() {
    const id = new URLSearchParams(location.hash.slice(1)).get("query");
    if (id && cases.some(row => row.id === id)) {
        if (!filtered.some(row => row.id === id)) {
            el("search").value = ""; el("global").value = "all"; el("group").value = "all";
            readFilters();
        }
        position = filtered.findIndex(row => row.id === id);
    }
    render();
}
for (const [id, event] of [["search","input"], ["global","change"], ["group","change"]]) {
    el(id).addEventListener(event, () => {readFilters(); render();});
}
el("previous").addEventListener("click", () => {position--; render();});
el("next").addEventListener("click", () => {position++; render();});
window.addEventListener("hashchange", followHash);
readFilters();
followHash();
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Existing SR-LKA CIRR val result directory.")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    args = parser.parse_args()
    bench, data = review_data(args.run_dir, args.data_root)
    output = args.run_dir / "error_review/index.html"
    with atomic_file(output, "w") as handle:
        handle.write(HTML_HEAD)
        # Stream each unique image into the JSON dictionary once, even if many queries use it.
        handle.write(script_json(data)[:-1] + ',"images":{')
        for i, (name, path) in enumerate(tqdm(bench.image_paths.items(), desc="Embed thumbnails", unit="img")):
            if i:
                handle.write(",")
            handle.write(script_json(name) + ':"' + thumbnail(path) + '"')
        handle.write("}}" + HTML_END)
    print(f"Saved {len(bench.queries):,} queries to {output}", flush=True)


if __name__ == "__main__":
    main()
