"""Ghi lại CHUỖI VẤN ĐỀ của dự án: mỗi stage có
   Vấn đề -> Cách tiếp cận -> Phát hiện -> Vấn đề mới nảy sinh.
   Ghi ra outputs/story/story_log.json và docs/PROBLEM_FLOW.md (tự sinh, số liệu lấy từ code)."""
import json
from config import STORY, DOCS

LOG = STORY / "story_log.json"


def _read():
    return json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else {}


def reset():
    STORY.mkdir(parents=True, exist_ok=True)
    LOG.write_text("{}", encoding="utf-8")


def add(stage, title, problem, approach, finding, new_problem, evidence):
    STORY.mkdir(parents=True, exist_ok=True)
    d = _read()
    d[f"{stage:02d}"] = dict(stage=stage, title=title, problem=problem, approach=approach,
                             finding=finding, new_problem=new_problem, evidence=evidence)
    LOG.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[S{stage:02d}] {title}\n  PROBLEM : {problem}\n  FINDING : {finding}\n  NEXT    : {new_problem}")


def write_markdown():
    d = _read()
    L = ["# Problem flow: từ câu hỏi đến kết luận", "",
         "File này TỰ SINH bởi `run_all.py` (số liệu lấy trực tiếp từ kết quả chạy).", "",
         "## Chuỗi vấn đề", "",
         "| # | Vấn đề | Phát hiện | Vấn đề mới nảy sinh |", "|---|---|---|---|"]
    for k in sorted(d):
        s = d[k]
        L.append(f"| S{s['stage']:02d} | {s['problem']} | {s['finding']} | {s['new_problem']} |")
    L += ["", "## Chi tiết từng bước", ""]
    for k in sorted(d):
        s = d[k]
        L += [f"### S{s['stage']:02d}. {s['title']}", "",
              f"- **Vấn đề:** {s['problem']}", f"- **Cách tiếp cận:** {s['approach']}",
              f"- **Phát hiện:** {s['finding']}", f"- **Vấn đề mới:** {s['new_problem']}",
              f"- **Bằng chứng:** {', '.join(s['evidence'])}", ""]
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "PROBLEM_FLOW.md").write_text("\n".join(L), encoding="utf-8")
