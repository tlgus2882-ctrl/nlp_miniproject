"""현장 시연용 Gradio 앱: 같은 리뷰를 Before(극성 분류)와 After(감정 분류)에 함께 넣어 보여준다.

실행 (로컬, CPU로도 충분히 빠름):
    pip install torch transformers gradio pandas
    python demo/app.py --model-dir <최종 모델 폴더> --nsmc-dir <NSMC 극성 모델 폴더>

Colab에서는 notebooks/05_live_demo.ipynb 가 Drive 경로를 넣어 이 파일을 실행한다.
최종 모델 폴더 = Drive MyDrive/miniproject/kote-runs/two_stage-seed44/model (thresholds.json 포함, 04가 저장)
NSMC 극성 모델 폴더 = Drive MyDrive/miniproject/nsmc-polarity (01이 저장). 없으면 Before 칸만 빠진다.
"""
import argparse
import html
import json
import os
import random

import numpy as np
import pandas as pd

CATEGORIES = ["기쁨", "슬픔", "분노", "공포", "놀람", "혐오", "지루함", "중립"]
NEUTRAL = CATEGORIES.index("중립")
MAX_LEN = 128
# 04가 val에서 고른 값 (outputs/results/final_thresholds.csv). 모델 폴더에 thresholds.json이 있으면 그걸 쓴다
DEFAULT_THRESHOLDS = [0.40, 0.40, 0.45, 0.30, 0.30, 0.25, 0.55, 0.30]
COLORS = {"기쁨": "#e8a33d", "슬픔": "#4a7bd0", "분노": "#d64545", "공포": "#7a52b3",
          "놀람": "#2aa39a", "혐오": "#6b8e23", "지루함": "#8a8a8a", "중립": "#b0a58f"}

HERE = os.path.dirname(os.path.abspath(__file__))
NSMC_URL = "https://raw.githubusercontent.com/e9t/nsmc/master/ratings_test.txt"


# ---------- 예측 (04 노트북과 같은 규칙) ----------

def apply_exclusive(pred):
    """배타 규칙: 다른 범주가 하나라도 켜지면 중립을 끈다. (예측, 규칙으로 꺼졌는지) 반환"""
    pred = pred.copy()
    killed = bool(pred[NEUTRAL] and np.delete(pred, NEUTRAL).any())
    if killed:
        pred[NEUTRAL] = 0
    return pred, killed


def resolve_dir(path):
    """로컬 폴더면 그대로, 아니면 Hugging Face Hub 저장소 id(예: tlgus2882/kote-emotion-final)로 보고 내려받는다."""
    if os.path.exists(path):
        return path
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(path)   # 비공개 저장소면 HF_TOKEN 환경변수가 필요하다
    except Exception as e:
        print(f"[경고] {path} 를 찾지 못했습니다: {e}")
        return path


class Predictor:
    def __init__(self, model_dir, nsmc_dir=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_dir = resolve_dir(model_dir)
        nsmc_dir = resolve_dir(nsmc_dir) if nsmc_dir else None

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        th_path = os.path.join(model_dir, "thresholds.json")
        if os.path.exists(th_path):
            th = json.load(open(th_path, encoding="utf-8"))
            self.thresholds = np.array([th[c] for c in CATEGORIES])
        else:
            self.thresholds = np.array(DEFAULT_THRESHOLDS)

        self.nsmc = None
        if nsmc_dir and os.path.exists(nsmc_dir):
            self.nsmc_tok = AutoTokenizer.from_pretrained(nsmc_dir)
            self.nsmc = AutoModelForSequenceClassification.from_pretrained(nsmc_dir).to(self.device).eval()

    def _run(self, tok, model, text):
        enc = tok([text], truncation=True, max_length=MAX_LEN, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            return model(**enc).logits[0].float().cpu().numpy()

    def emotion(self, text):
        probs = 1 / (1 + np.exp(-self._run(self.tok, self.model, text)))   # sigmoid: 범주마다 따로
        raw = (probs > self.thresholds).astype(int)
        pred, killed = apply_exclusive(raw)
        return probs, pred, killed

    def polarity(self, text):
        if self.nsmc is None:
            return None
        logits = self._run(self.nsmc_tok, self.nsmc, text)
        p = np.exp(logits - logits.max())
        p /= p.sum()                                                      # softmax: 둘 중 하나
        return {"부정": float(p[0]), "긍정": float(p[1])}


class CachedPredictor:
    """백업 모드: 모델 없이 demo_cache.csv(리허설 때 저장한 예측)로만 보여준다. 캐시에 없는 문장은 못 돌린다."""

    def __init__(self, cache_path):
        df = pd.read_csv(cache_path)
        self.rows = {r["text"]: r for _, r in df.iterrows()}
        self.thresholds = np.array([df[f"th_{c}"].iloc[0] for c in CATEGORIES])
        self.nsmc = "polarity_pos" in df.columns

    def emotion(self, text):
        r = self.rows.get(text)
        if r is None:
            return None
        probs = np.array([r[f"p_{c}"] for c in CATEGORIES])
        return (probs, *apply_exclusive((probs > self.thresholds).astype(int)))

    def polarity(self, text):
        r = self.rows.get(text)
        if r is None or not self.nsmc:
            return None
        return {"부정": 1 - r["polarity_pos"], "긍정": r["polarity_pos"]}


# ---------- 화면 (HTML 막대: 한글 폰트 문제 없이 Colab·로컬 어디서나 같게 보인다) ----------

def polarity_html(pol):
    if pol is None:
        return "<div style='color:#888'>NSMC 극성 모델이 없어 Before는 생략</div>"
    label = max(pol, key=pol.get)
    color = "#2f8f4e" if label == "긍정" else "#c0392b"
    return (f"<div style='font-size:15px;color:#555'>긍정/부정 중 <b>하나만</b> 고른다 (softmax)</div>"
            f"<div style='font-size:40px;font-weight:700;color:{color};margin:8px 0'>{label}</div>"
            f"<div style='font-size:16px'>긍정 {pol['긍정']:.2f} · 부정 {pol['부정']:.2f}</div>")


def emotion_html(probs, pred, killed, thresholds):
    rows = []
    for j, c in enumerate(CATEGORIES):
        on = bool(pred[j])
        p, t = float(probs[j]), float(thresholds[j])
        bar_color = COLORS[c] if on else "#d9d9d9"
        note = ""
        if j == NEUTRAL and killed:
            note = " <span style='color:#c0392b;font-size:12px'>배타 규칙으로 꺼짐</span>"
        rows.append(
            f"<div style='display:flex;align-items:center;margin:5px 0;font-size:16px'>"
            f"<div style='width:62px;font-weight:{700 if on else 400};color:{'#111' if on else '#999'}'>{c}</div>"
            f"<div style='position:relative;flex:1;height:22px;background:#f2f2f2;border-radius:4px'>"
            f"<div style='width:{p * 100:.1f}%;height:100%;background:{bar_color};border-radius:4px'></div>"
            f"<div title='threshold {t:.2f}' style='position:absolute;left:{t * 100:.1f}%;top:-3px;bottom:-3px;"
            f"border-left:2px dashed #333'></div></div>"
            f"<div style='width:150px;padding-left:10px'>{p:.2f}{' ✔' if on else ''}{note}</div></div>")
    on_list = [CATEGORIES[j] for j in np.flatnonzero(pred)]
    if on_list:
        head = " + ".join(f"<span style='color:{COLORS[c]}'>{c}</span>" for c in on_list)
    else:
        j = int(np.argmax(probs))
        head = f"<span style='color:#999'>판정 없음 → {CATEGORIES[j]} (약함)</span>"
    return (f"<div style='font-size:15px;color:#555'>8개 범주를 <b>각각</b> 판단 (sigmoid) · 점선 = 범주별 threshold</div>"
            f"<div style='font-size:32px;font-weight:700;margin:8px 0'>{head}</div>" + "".join(rows))


def build_app(predictor, examples_path):
    import gradio as gr

    ex = pd.read_csv(examples_path)
    nsmc_df = {}

    def analyze(text):
        text = (text or "").strip()
        if not text:
            return "", "<div style='color:#888'>리뷰를 입력하세요</div>"
        out = predictor.emotion(text)
        if out is None:
            msg = "<div style='color:#c0392b'>백업 모드: 미리 저장한 예시 문장만 볼 수 있습니다</div>"
            return msg, msg
        return polarity_html(predictor.polarity(text)), emotion_html(*out, predictor.thresholds)

    def random_nsmc():
        if "df" not in nsmc_df:
            try:
                nsmc_df["df"] = pd.read_csv(NSMC_URL, sep="\t", quoting=3).dropna(subset=["document"])
            except Exception:
                return "", "", "", "(인터넷 연결이 없어 NSMC를 못 불러왔습니다)"
        r = nsmc_df["df"].sample(1, random_state=random.randrange(10**9)).iloc[0]
        gold = f"**NSMC 정답 극성: {'긍정' if r['label'] == 1 else '부정'}** (사람이 매긴 평점 기준)"
        return (r["document"], *analyze(r["document"]), gold)

    with gr.Blocks(title="영화 리뷰 극성 분류 → 감정 분류") as app:
        gr.Markdown("## 영화 리뷰 극성 분류 → 감정 분류\n같은 리뷰를 **Before(긍정/부정)** 와 **After(8개 감정 범주, 다중 라벨)** 에 넣어 비교합니다.")
        with gr.Row():
            box = gr.Textbox(label="리뷰", placeholder="아무 영화 리뷰나 입력해 보세요", lines=2, scale=5)
            with gr.Column(scale=1, min_width=160):
                btn = gr.Button("분석", variant="primary")
                rnd = gr.Button("NSMC 실제 리뷰 랜덤")
        gold = gr.Markdown()
        with gr.Row():
            with gr.Column(scale=2):
                gr.Markdown("### Before · 극성 분류")
                before = gr.HTML()
            with gr.Column(scale=5):
                gr.Markdown("### After · 감정 분류")
                after = gr.HTML()

        for scene, group in ex.groupby("scene", sort=False):
            gr.Examples(examples=group["text"].tolist(), inputs=box, label=scene,
                        outputs=[before, after], fn=analyze, run_on_click=True, cache_examples=False)

        btn.click(analyze, box, [before, after])
        box.submit(analyze, box, [before, after])
        rnd.click(random_nsmc, None, [box, before, after, gold])
        box.input(lambda: "", None, gold)
    return app


def write_cache(predictor, examples_path, cache_path):
    """리허설 때 한 번: 예시 문장 예측을 저장해 두면, 현장에서 모델이 안 뜰 때 --cache 로 시연할 수 있다."""
    rows = []
    for text in pd.read_csv(examples_path)["text"]:
        probs, _, _ = predictor.emotion(text)
        row = {"text": text, **{f"p_{c}": float(p) for c, p in zip(CATEGORIES, probs)},
               **{f"th_{c}": float(t) for c, t in zip(CATEGORIES, predictor.thresholds)}}
        pol = predictor.polarity(text)
        if pol is not None:
            row["polarity_pos"] = pol["긍정"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(cache_path, index=False)
    print(f"저장: {cache_path} ({len(rows)}문장)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", help="최종 모델 폴더 (two_stage-seed44/model) 또는 Hub id (tlgus2882/kote-emotion-final)")
    ap.add_argument("--nsmc-dir", help="NSMC 극성 모델 폴더 또는 Hub id (tlgus2882/nsmc-polarity). 없으면 Before 생략")
    ap.add_argument("--examples", default=os.path.join(HERE, "demo_examples.csv"))
    ap.add_argument("--cache", default=os.path.join(HERE, "demo_cache.csv"))
    ap.add_argument("--write-cache", action="store_true", help="예시 예측을 --cache 에 저장하고 끝낸다")
    ap.add_argument("--use-cache", action="store_true", help="모델 없이 캐시로만 시연 (백업)")
    ap.add_argument("--share", action="store_true", help="공개 링크 생성 (Colab에서 필요)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    if args.use_cache:
        pred = CachedPredictor(args.cache)
    else:
        if not args.model_dir:
            ap.error("--model-dir 가 필요합니다 (모델 없이 하려면 --use-cache)")
        pred = Predictor(args.model_dir, args.nsmc_dir)
        print(f"모델 로드 완료 ({pred.device}), threshold = {dict(zip(CATEGORIES, pred.thresholds.round(2).tolist()))}")
    if args.write_cache:
        write_cache(pred, args.examples, args.cache)
    else:
        build_app(pred, args.examples).launch(share=args.share, server_port=args.port)
