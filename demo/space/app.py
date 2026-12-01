# Hugging Face Space 진입점. 05 노트북의 배포 셀이 demo/app.py를 demo_app.py로 함께 올린다.
import os

from demo_app import Predictor, build_app

MODEL_REPO = os.environ.get("MODEL_REPO", "tlgus2882/kote-emotion-final")   # 최종 모델 (2단계 학습 seed 44 + thresholds.json)
NSMC_REPO = os.environ.get("NSMC_REPO", "tlgus2882/nsmc-polarity")          # Before: NSMC 극성 분류 모델

build_app(Predictor(MODEL_REPO, NSMC_REPO), "demo_examples.csv").launch()
