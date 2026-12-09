---
title: stemsep
colorFrom: indigo
colorTo: pink
sdk: gradio
# sdk_version is filled in from the resolved requirements by .github/workflows/space.yml
sdk_version: "GRADIO_VERSION"
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Split songs into vocals, drums, bass, guitar, piano
tags:
  - audio
  - music
  - source-separation
  - demucs
  - roformer
---

# stemsep demo

Hosted demo of [stemsep](https://github.com/dario-loi/stemsep). Upload a song and get the
separated stems back.

YouTube blocks many cloud servers, so links may fail here. Uploads always work. For links,
run stemsep locally or with Docker; see the GitHub README.
