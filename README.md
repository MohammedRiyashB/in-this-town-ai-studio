---
title: In This Town AI Studio
emoji: 🎬
colorFrom: red
colorTo: purple
sdk: gradio
python_version: "3.12"
app_file: app.py
pinned: false
---

# In This Town AI Studio

**One town rule → one finished vertical Roblox-style story video.**

Enter an idea such as “In this town, nobody can lie after sunset.” The studio uses the Qwen3-1.7B open model to write the narration and scene plan, then runs the real Blender-based Town Story Engine to create the MP4 with narration, timed word captions, sound effects and a music bed.

## Automatic pipeline

1. Generate an original 45–60 second story and a scene-by-scene staging plan.
2. Build the characters and locations using the engine's included Roblox-style cast and sets.
3. Create free Microsoft Edge narration and align the spoken words.
4. Run the scene checks and render the 3D animation in Blender.
5. Mix narration, captions, effects and music, then export an MP4.

The target export is **1080×1920, 24 fps, vertical MP4**.

## Runtime

This Space uses the Gradio ZeroGPU runtime for the Qwen3 story/scene generation step. Blender renders the actual 3D footage on CPU, so long videos can take a while and may exceed free Space runtime limits. The app reports a failure rather than pretending a video was created.

The model weights are downloaded from the public Qwen repository; no paid hosted inference API is used. Microsoft Edge TTS is online and free to use, subject to Microsoft's service availability.

## Deploy from GitHub

The GitHub repository automatically syncs this Space when the main branch is updated. Add a GitHub Actions repository secret named **HF_TOKEN** with a Hugging Face write token that can push to Earthaioa/aivideogen.

GitHub repository: https://github.com/MohammedRiyashB/in-this-town-ai-studio

## Upstream engine and attribution

3D animation/rendering is based on [CocajolaOffical/town-story-engine](https://github.com/CocajolaOffical/town-story-engine), pinned in app.py. Its source code is MIT-licensed. The upstream project documents separate terms for bundled Roblox avatar assets, sound effects, textures and fonts; those terms remain applicable. This Studio is an independent project and is not affiliated with Roblox.

## Local development

Install the Python packages in requirements.txt, system packages in packages.txt, Blender 4.5.3, and run app.py.
