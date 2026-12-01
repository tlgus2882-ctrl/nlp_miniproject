---
title: Movie Review Polarity to Emotion
emoji: 🎬
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: {GRADIO_VERSION}
app_file: app.py
pinned: false
---

# 영화 리뷰 극성 분류 → 감정 분류

같은 리뷰를 Before(NSMC 극성 분류, 긍정/부정)와 After(KOTE 8개 감정 범주, 다중 라벨)에 넣어 비교하는 데모.

- 코드·결과: https://github.com/tlgus2882-ctrl/nlp_miniproject
- 모델: `monologg/koelectra-base-v3-discriminator` → NSMC → KOTE (2단계 학습), 범주별 threshold 튜닝
