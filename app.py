import json
import os
import queue
import re
import signal
import time
import shutil
import subprocess
import tarfile
import threading
import traceback
import uuid
import urllib.request
from pathlib import Path

GRADIO_TEMP_DIR = Path(os.environ.get("GRADIO_TEMP_DIR", "/tmp/gradio"))
GRADIO_TEMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["GRADIO_TEMP_DIR"] = str(GRADIO_TEMP_DIR)
# Avoid Xet transfers that can stall with a misleading 0/0 B progress display.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

import gradio as gr
import spaces
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer


ENGINE_REPO = "https://github.com/CocajolaOffical/town-story-engine.git"
ENGINE_COMMIT = "709befbdfc002d8065014fffa1e86fe174f5b930"
ENGINE_DIR = Path("/tmp/in-this-town-engine")
MODEL_ID = "Qwen/Qwen3-1.7B"
MODEL_PATH = None
BLENDER_VERSION = "4.5.3"
BLENDER_URL = (
    "https://download.blender.org/release/Blender4.5/"
    f"blender-{BLENDER_VERSION}-linux-x64.tar.xz"
)
BLENDER_ROOT = Path("/tmp/in-this-town-blender")
MODEL_LOCK = threading.Lock()
MODEL = None
TOKENIZER = None

ALLOWED_SETS = {
    "school_front", "school_hall", "cafeteria", "bedroom", "driveway",
    "park", "playground", "dining_room", "doctor_office", "north_pole",
    "baseplate",
}
ALLOWED_VERBS = {
    "run", "walk", "fall", "face", "wave", "point", "jump", "get_up",
    "shock", "nod", "turn", "sit", "sleep", "hide", "show",
}
DEFAULT_PLACES = {
    "leo": [-3.5, 0.5, -12],
    "mia": [3.5, 0.5, 12],
}


def run_checked(command, cwd=None, timeout=1800):
    result = subprocess.run(
        command, cwd=str(cwd) if cwd else None, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        timeout=timeout, check=False,
    )
    if result.returncode != 0:
        tail = (result.stdout or "")[-7000:]
        raise RuntimeError(
            f"Command failed (exit {result.returncode}): {' '.join(map(str, command))}\n{tail}"
        )
    return result.stdout or ""


def ensure_engine():
    if (ENGINE_DIR / "make_video.py").is_file():
        return
    if ENGINE_DIR.exists():
        shutil.rmtree(ENGINE_DIR, ignore_errors=True)
    ENGINE_DIR.parent.mkdir(parents=True, exist_ok=True)
    run_checked(["git", "init", str(ENGINE_DIR)], timeout=60)
    run_checked(["git", "-C", str(ENGINE_DIR), "remote", "add", "origin", ENGINE_REPO], timeout=60)
    run_checked([
        "git", "-C", str(ENGINE_DIR), "fetch", "--depth", "1", "origin", ENGINE_COMMIT
    ], timeout=900)
    run_checked([
        "git", "-C", str(ENGINE_DIR), "checkout", "--detach", "FETCH_HEAD"
    ], timeout=120)
    if not (ENGINE_DIR / "make_video.py").is_file():
        raise RuntimeError("The pinned Town Story Engine checkout did not contain make_video.py.")


def ensure_blender():
    existing = shutil.which("blender")
    if existing:
        blender = Path(existing).resolve()
    else:
        BLENDER_ROOT.mkdir(parents=True, exist_ok=True)
        archive_path = BLENDER_ROOT / f"blender-{BLENDER_VERSION}-linux-x64.tar.xz"
        if not archive_path.exists() or archive_path.stat().st_size < 100_000_000:
            print("Downloading Blender 4.5.3...")
            urllib.request.urlretrieve(BLENDER_URL, archive_path)
        if archive_path.stat().st_size < 100_000_000:
            raise RuntimeError("Blender download is incomplete; refusing to run a broken renderer.")
        with tarfile.open(archive_path, "r:xz") as archive:
            archive.extractall(BLENDER_ROOT, filter="data")
        matches = list(BLENDER_ROOT.glob(f"blender-{BLENDER_VERSION}-linux-x64/blender"))
        if not matches:
            matches = list(BLENDER_ROOT.glob("blender-*-linux-x64/blender"))
        if not matches:
            raise RuntimeError("The Blender archive was extracted, but its executable was not found.")
        blender = matches[0].resolve()

    os.environ["BLENDER"] = str(blender)
    os.environ["PATH"] = str(blender.parent) + os.pathsep + os.environ.get("PATH", "")
    version = run_checked([
        str(blender), "-b", "--factory-startup", "--python-expr",
        "import bpy; print('BLENDER_VERSION=' + bpy.app.version_string)"
    ], timeout=180)
    if "BLENDER_VERSION=4." not in version and "BLENDER_VERSION=5." not in version:
        raise RuntimeError("Blender started, but the engine requires Blender 4.x or newer.\n" + version[-2000:])
    return str(blender)


def ensure_runtime():
    ensure_engine()
    blender = ensure_blender()
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg is missing. Check packages.txt in the Space build.")
    settings = {
        "voice": {
            "provider": "edge",
            "speed": 1.08,
            "edge_voice": "en-US-AndrewNeural",
            "kokoro_voice": "am_puck",
            "elevenlabs_voice": "TX3LPaxmHKxFdv7VOQHJ",
        },
        "blender": blender,
        "render_jobs": 1,
    }
    (ENGINE_DIR / "settings.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8"
    )
    print("Town Story Engine and Blender are ready.")


def ensure_model_cache():
    """Download model files before requesting a ZeroGPU allocation."""
    global MODEL_PATH
    if MODEL_PATH is None:
        MODEL_PATH = snapshot_download(
            repo_id=MODEL_ID,
            max_workers=2,
        )
        print(f"Qwen3 model files ready: {MODEL_PATH}")
    return MODEL_PATH


def load_model():
    global MODEL, TOKENIZER
    if MODEL is not None and TOKENIZER is not None:
        return MODEL, TOKENIZER
    with MODEL_LOCK:
        if MODEL is None or TOKENIZER is None:
            model_path = MODEL_PATH or ensure_model_cache()
            TOKENIZER = AutoTokenizer.from_pretrained(
                model_path, local_files_only=True
            )
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            MODEL = AutoModelForCausalLM.from_pretrained(
                model_path,
                dtype=dtype,
                device_map="auto",
                low_cpu_mem_usage=True,
                local_files_only=True,
            )
            MODEL.eval()
    return MODEL, TOKENIZER


def extract_json(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    fence = chr(96) * 3
    text = text.replace(fence + "json", "").replace(fence, "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("The story model did not return a JSON scene plan. Please try the prompt again.")
    return json.loads(text[start:end + 1])


def _generate_story_plan_impl(rule, duration, main_name, second_name):
    model, tokenizer = load_model()
    system = (
        "You are a professional Roblox-style vertical short-film writer and 3D scene director. "
        "Create a complete, renderable plan for the Town Story Engine. Return ONLY valid JSON. "
        "Never invent unsupported sets, characters, actions, props, or keys."
    )
    user = f"""
Create a fast, original, high-retention “In This Town...” story video.

TOWN RULE / IDEA: {rule}
MAIN CHARACTER NAME: {main_name}
SECOND CHARACTER NAME: {second_name}
TARGET LENGTH: {duration} seconds.

Output exactly this JSON shape:
{{
  "title": "short catchy title",
  "beats": [
    {{
      "text": "One narration beat, with final punctuation.",
      "set": "school_front",
      "place": {{
        "leo": [-3.5, 0.5, -12],
        "mia": [3.5, 0.5, 12]
      }},
      "do": [
        {{"who": "leo", "do": "run", "to": [0, 0.5], "at": "w0"}},
        {{"who": "mia", "do": "shock", "at": "w2"}}
      ],
      "life": [2, 1]
    }}
  ]
}}

STRICT STORY AND RENDER RULES:
- Make 10–14 beats and about {max(105, int(duration * 2.35))}–{min(165, int(duration * 2.65) + 10)} spoken words total.
- Use the user's town rule as the central story mechanic. Show the rule immediately, escalate it, add a twist, and finish with a funny or surprising payoff.
- First narration beat must start with “In this town...” and show the rule happening right away.
- Keep every beat short, clear and visual. Narration text must be the exact spoken line for that beat.
- The only character role keys are leo and mia. leo is the main character named {main_name}; mia is the second character named {second_name}. Use the supplied names naturally in the narration and use these exact keys in place and in each action's who field.
- Supported locations only: school_front, school_hall, cafeteria, bedroom, driveway, park, playground, dining_room, doctor_office, north_pole, baseplate.
- Supported action verbs only: run, walk, fall, face, wave, point, jump, get_up, shock, nod, turn, sit, sleep, hide, show.
- Every beat must include both leo and mia positions as [x, y, yaw] numeric arrays.
- Every beat must have at least one action. Use simple supported actions and word timing like "w0", "w3", or "w6". For run/walk include "to":[x,y]. For face include a short face value such as happy, worried, angry, shock, confused, smug or sad.
- The first beat must include a strong visible hook action for leo (run or fall) at w0.
- Use varied supported locations to match the narration. Use no arbitrary props or custom locations.
- Return only JSON, with no markdown, no explanation, and no extra fields.
"""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=True,
    )
    device = next(model.parameters()).device
    encoded = encoded.to(device)
    with torch.inference_mode():
        output = model.generate(
            **encoded,
            max_new_tokens=2600,
            do_sample=True,
            temperature=0.7,
            top_p=0.82,
            top_k=20,
            repetition_penalty=1.08,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0][encoded["input_ids"].shape[1]:]
    raw = tokenizer.decode(generated, skip_special_tokens=True)
    data = extract_json(raw)
    beats = data.get("beats")
    if not isinstance(beats, list) or len(beats) < 7:
        raise ValueError("The AI returned too few scene beats. Please try again with a clearer town rule.")

    clean_beats = []
    for beat in beats[:14]:
        if not isinstance(beat, dict):
            continue
        line = re.sub(r"\s+", " ", str(beat.get("text", "")).strip())
        if not line:
            continue
        set_name = str(beat.get("set", "school_front")).strip()
        if set_name not in ALLOWED_SETS:
            set_name = "school_front"
        source_places = beat.get("place") if isinstance(beat.get("place"), dict) else {}
        places = {}
        for role, default in DEFAULT_PLACES.items():
            pos = source_places.get(role, default)
            if not isinstance(pos, list) or len(pos) != 3:
                pos = default
            try:
                places[role] = [float(pos[0]), float(pos[1]), float(pos[2])]
            except (TypeError, ValueError):
                places[role] = default

        actions = []
        source_actions = beat.get("do") if isinstance(beat.get("do"), list) else []
        for action in source_actions[:5]:
            if not isinstance(action, dict):
                continue
            verb = str(action.get("do", "")).lower().strip()
            if verb not in ALLOWED_VERBS:
                continue
            who = action.get("who", "leo")
            if who not in ("leo", "mia"):
                who = "leo"
            item = {"who": who, "do": verb, "at": action.get("at", "w0")}
            if verb in ("run", "walk"):
                to = action.get("to", [0, 0.5])
                if not isinstance(to, list) or len(to) != 2:
                    to = [0, 0.5]
                item["to"] = [float(to[0]), float(to[1])]
            if verb == "face":
                face = str(action.get("face", "confused")).lower()
                item["face"] = face if face in {
                    "happy", "worried", "angry", "shock", "confused", "smug", "sad", "love", "joy"
                } else "confused"
            if verb == "point":
                xy = action.get("xy", [0, 0])
                item["xy"] = xy if isinstance(xy, list) and len(xy) == 2 else [0, 0]
            if verb == "turn":
                # The engine's plan_story.py reads the key "yaw", not "turn".
                item["yaw"] = float(action.get("yaw", action.get("turn", 20)))
            if verb == "sit":
                # Avoid guessing furniture names from an untrusted model response.
                item["on"] = "floor"
            if verb == "sleep" and set_name == "bedroom":
                item["on"] = "bed"
            if verb == "jump":
                item["dx"] = float(action.get("dx", 0))
                item["dy"] = float(action.get("dy", 0))
                item["height"] = float(action.get("height", 2))
            actions.append(item)

        if not actions:
            actions = [{"who": "leo", "do": "face", "face": "worried", "at": "w0"}]
        if not clean_beats and not any(
            a["who"] == "leo" and a["do"] in ("run", "fall") for a in actions
        ):
            actions.insert(0, {"who": "leo", "do": "run", "to": [0, 0.5], "at": "w0"})

        life = beat.get("life", [2, 1])
        if not isinstance(life, list) or len(life) != 2:
            life = [2, 1]
        life = [max(0, min(5, int(x))) if isinstance(x, (int, float)) else 2 for x in life]

        clean_beats.append({
            "text": line,
            "set": set_name,
            "place": places,
            "do": actions,
            "life": life,
        })

    if len(clean_beats) < 7:
        raise ValueError("The generated scene plan was incomplete. Please retry.")
    word_count = sum(len(b["text"].split()) for b in clean_beats)
    if word_count < 75 or word_count > 180:
        raise ValueError(
            f"The AI wrote {word_count} words, which is outside the safe render range. Please generate again."
        )

    title = re.sub(r"\s+", " ", str(data.get("title", "In This Town")).strip())[:90]
    return {"title": title or "In This Town", "beats": clean_beats}


def normalize_story_plan(plan):
    """Convert the model's draft into collision-safe, camera-readable engine staging."""
    beats = plan.get("beats") or []
    for index, beat in enumerate(beats):
        line = str(beat.get("text", ""))
        lowered = line.lower()
        needs_sleep = bool(
            re.search(r"\b(asleep|sleep|sleeps|sleeping|slept)\b", lowered)
            or any(isinstance(a, dict) and a.get("do") == "sleep" for a in (beat.get("do") or []))
        )
        set_name = str(beat.get("set", "school_front"))
        if needs_sleep or re.search(r"\b(bed|bedroom)\\b", lowered):
            set_name = "bedroom"
        elif re.search(r"\b(hallway|hallways|school hall)\\b", lowered):
            set_name = "school_hall"
        elif re.search(r"\bcafeteria\\b", lowered):
            set_name = "cafeteria"
        elif re.search(r"\bpark\\b", lowered):
            set_name = "park"
        elif re.search(r"\bdriveway\\b", lowered):
            set_name = "driveway"
        if set_name not in ALLOWED_SETS:
            set_name = "school_front"
        beat["set"] = set_name

        # Bedroom sleep is a fixed engine staging point; keep Mia well clear of the bed.
        if set_name == "bedroom" and needs_sleep:
            beat["place"] = {
                "leo": [-8.6, -3.6, 0.0],
                "mia": [3.5, 0.5, 0.0],
            }
        else:
            spread = 4.0 if set_name == "bedroom" else (5.0 if set_name == "cafeteria" else 6.0)
            beat["place"] = {
                "leo": [-spread, 0.5, 0.0],
                "mia": [spread, 0.5, 0.0],
            }

        # Extras are intentionally disabled: the engine's default crowd can collide with itself.
        beat["life"] = [0, 0]

        safe_actions = []
        for action in beat.get("do") or []:
            if not isinstance(action, dict):
                continue
            verb = str(action.get("do", "")).lower()
            if verb in ("run", "walk", "turn"):
                # Horizontal travel and arbitrary turns were causing cast overlaps and back-of-head shots.
                continue
            if verb == "jump":
                action["dx"] = 0.0
                action["dy"] = 0.0
            if verb == "sleep":
                action["who"] = "leo"
                action["on"] = "bed"
                action["at"] = "w1" if index == 0 else "w0"
            safe_actions.append(action)

        if needs_sleep:
            beat["set"] = "bedroom"
            beat["place"] = {
                "leo": [-8.6, -3.6, 0.0],
                "mia": [3.5, 0.5, 0.0],
            }
            if not any(a.get("do") == "sleep" for a in safe_actions):
                safe_actions.append({
                    "who": "leo", "do": "sleep", "on": "bed",
                    "at": "w1" if index == 0 else "w0",
                })

        if index == 0:
            # The opening must contain a genuinely visible hook action; use the engine's fall animation.
            safe_actions = [a for a in safe_actions if not (a.get("who") == "leo" and a.get("do") == "fall")]
            safe_actions.insert(0, {"who": "leo", "do": "fall", "at": "w0"})
        if not safe_actions:
            safe_actions = [{"who": "leo", "do": "face", "face": "confused", "at": "w0"}]
        beat["do"] = safe_actions

        # Fixed world-front cameras avoid automatic orbit angles that hide Roblox face decals.
        words = line.split()
        beat["shots"] = [
            {
                "on": "leo" if (word_index // 6) % 2 == 0 else "mia",
                "at": f"w{word_index}",
                "size": "medium",
                "height": "chest",
                "az": 0,
                "world_az": True,
                "move": "push",
                "amount": 0.12,
            }
            for word_index in range(0, max(1, len(words)), 6)
        ]
    return plan


@spaces.GPU(duration=120)
def generate_story_plan(rule, duration, main_name, second_name):
    # Catch inside the ZeroGPU worker so its wrapper cannot hide the real exception.
    try:
        return _generate_story_plan_impl(rule, duration, main_name, second_name)
    except Exception:
        return {"_worker_traceback": traceback.format_exc()}


def stream_command(command, cwd, progress, label, timeout_seconds=5400):
    process = subprocess.Popen(
        command,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=dict(os.environ, PYTHONUNBUFFERED="1"),
        start_new_session=(os.name == "posix"),
    )
    line_queue = queue.Queue()

    def read_output():
        try:
            if process.stdout is not None:
                for line in process.stdout:
                    line_queue.put(line)
        finally:
            line_queue.put(None)

    reader = threading.Thread(target=read_output, name=f"{label}-output", daemon=True)
    reader.start()
    lines = []
    finished_reading = False
    deadline = time.monotonic() + timeout_seconds

    def stop_process_tree():
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            except ProcessLookupError:
                pass
            process.wait()

    while not finished_reading:
        if time.monotonic() >= deadline:
            stop_process_tree()
            reader.join(timeout=5)
            output = "\n".join(lines)
            raise RuntimeError(
                f"{label} exceeded its {timeout_seconds}-second timeout. "
                f"The render process was stopped. Last output:\\n{output[-6000:]}"
            )
        try:
            item = line_queue.get(timeout=0.25)
        except queue.Empty:
            continue
        if item is None:
            finished_reading = True
            continue
        clean = item.rstrip()
        if clean:
            lines.append(clean)
            if len(lines) > 120:
                lines.pop(0)
            progress(0, desc=f"{label}: {clean[:110]}")

    code = process.wait(timeout=30)
    reader.join(timeout=5)
    output = "\n".join(lines)
    if code != 0:
        raise RuntimeError(f"{label} failed (exit {code}).\\n{output[-6000:]}")
    return output


def create_video(rule, duration, main_name, second_name, progress=gr.Progress(track_tqdm=True)):
    if not rule or len(rule.strip()) < 8:
        yield "Please enter a town rule or story idea (at least 8 characters).", "", None, ""
        return
    main_name = (main_name or "Leo").strip()[:30] or "Leo"
    second_name = (second_name or "Mia").strip()[:30] or "Mia"
    duration = int(duration)
    logs = []
    try:
        progress(0.02, desc="Preparing the Qwen3 story model files...")
        ensure_model_cache()
        progress(0.06, desc="Writing the story and staging the scenes with Qwen3...")
        plan = generate_story_plan(rule.strip(), duration, main_name, second_name)
        if isinstance(plan, dict) and plan.get("_worker_traceback"):
            logs.append("QWEN GPU WORKER TRACEBACK:\n" + plan["_worker_traceback"])
            raise RuntimeError("Qwen story generation failed inside the GPU worker; see full worker traceback below.")
        plan = normalize_story_plan(plan)
        beats = plan["beats"]
        script = " ".join(beat["text"] for beat in beats)
        progress(0.15, desc="Preparing the 3D engine and Blender...")
        ensure_runtime()

        slug = "town_" + uuid.uuid4().hex[:10]
        progress(0.22, desc="Creating the video project...")
        new_out = run_checked([
            "python", "make_video.py", "new", slug, "--text", script
        ], cwd=ENGINE_DIR, timeout=120)
        logs.append(new_out)
        clip_dir = ENGINE_DIR / "bounce" / "clips" / slug
        (clip_dir / "plan.json").write_text(
            json.dumps({"cast": {"leo": "red", "mia": "mia"}, "beats": beats}, indent=2),
            encoding="utf-8",
        )

        progress(0.30, desc="Making the narrator voice and aligning every word...")
        voice_out = stream_command(
            ["python", "make_video.py", "voice", slug, "--target", str(duration)],
            ENGINE_DIR, progress, "Narration", timeout_seconds=900,
        )
        logs.append(voice_out)

        progress(0.43, desc="Checking every scene before rendering...")
        check_out = run_checked(
            ["python", "make_video.py", "check", slug],
            cwd=ENGINE_DIR, timeout=900,
        )
        logs.append(check_out)
        problem_match = re.search(r"(\d+) problem\(s\)", check_out)
        if problem_match and int(problem_match.group(1)) > 0:
            raise RuntimeError(
                "The scene checker found " + problem_match.group(1) +
                " staging problem(s). The app stopped before rendering so it will not present a broken video.\n" +
                check_out[-5000:]
            )

        progress(0.55, desc="Rendering the 3D scenes in Blender at 1080×1920...")
        render_out = stream_command(
            ["python", "make_video.py", "final", slug, "--jobs", "1"],
            ENGINE_DIR, progress, "Blender render", timeout_seconds=5400,
        )
        logs.append(render_out)

        output_video = clip_dir / "out.mp4"
        if not output_video.is_file() or output_video.stat().st_size < 100_000:
            raise RuntimeError("The renderer exited but did not create a valid MP4 file.")
        probe = run_checked([
            "ffprobe", "-v", "error", "-show_entries",
            "stream=codec_type,width,height,r_frame_rate,avg_frame_rate",
            "-show_entries", "format=duration",
            "-of", "json", str(output_video),
        ], timeout=60)
        details = json.loads(probe)
        video_stream = next(
            (s for s in details.get("streams", []) if s.get("codec_type") == "video"), None
        )
        if not video_stream:
            raise RuntimeError("The output file has no video stream.")
        audio_stream = next(
            (s for s in details.get("streams", []) if s.get("codec_type") == "audio"), None
        )
        if not audio_stream:
            raise RuntimeError("The MP4 has no audio stream; narration/music was not muxed.")
        if (video_stream.get("width"), video_stream.get("height")) != (1080, 1920):
            raise RuntimeError(
                f"MP4 dimensions were {video_stream.get('width')}×{video_stream.get('height')}, "
                "not the requested 1080×1920."
            )
        rate = video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "0/1"
        try:
            numerator, denominator = rate.split("/", 1)
            actual_fps = float(numerator) / max(1.0, float(denominator))
        except (TypeError, ValueError, ZeroDivisionError):
            actual_fps = 0.0
        if abs(actual_fps - 24.0) > 0.05:
            raise RuntimeError(f"MP4 frame rate was {rate}, not 24 fps.")
        seconds = float(details.get("format", {}).get("duration", 0) or 0)
        if seconds <= 0:
            raise RuntimeError("The MP4 duration could not be verified.")
        size_mb = output_video.stat().st_size / (1024 * 1024)
        final_status = (
            f"✅ **MP4 rendered and verified.** {seconds:.1f}s · "
            f"1080×1920 · 24 fps target · {size_mb:.1f} MB"
        )
        logs.append(f"Verified output: {output_video} ({size_mb:.1f} MB)")
        served_video = GRADIO_TEMP_DIR / f"{slug}.mp4"
        shutil.copy2(output_video, served_video)
        progress(1.0, desc="Finished — verified MP4 ready.")
        yield final_status, f"{plan['title']}\n\n{script}", str(served_video), "\n\n".join(logs)[-12000:]
    except Exception as exc:
        message = str(exc)
        diagnostic = traceback.format_exc()
        logs.append(f"ERROR: {message}")
        logs.append("FULL TRACEBACK:\n" + diagnostic[-9000:])
        print("VIDEO_GENERATION_FAILED:", diagnostic, flush=True)
        yield (
            f"⚠️ **Video generation stopped:** {message[:1800]}",
            "",
            None,
            "\n\n".join(logs)[-12000:],
        )


CUSTOM_CSS = """
.gradio-container {max-width: 1180px !important; margin: auto !important;}
#hero {padding: 18px 0 8px 0;}
#hero h1 {font-size: clamp(2rem, 4vw, 3.3rem); letter-spacing: -0.04em;}
#hero p {font-size: 1.05rem; opacity: .82;}
#make {min-height: 54px; font-weight: 700; font-size: 1.05rem;}
"""

with gr.Blocks(
    title="In This Town AI Video Studio",
    theme=gr.themes.Soft(),
    css=CUSTOM_CSS,
) as demo:
    gr.Markdown(
        "# 🎬 IN THIS TOWN AI VIDEO STUDIO\n"
        "### One town rule. One fully rendered Roblox-style story video.\n"
        "AI story • scene staging • 3D Blender animation • narrator • word captions • sound mix",
        elem_id="hero",
    )
    with gr.Row():
        with gr.Column(scale=3):
            rule = gr.Textbox(
                label="Town rule / story idea",
                placeholder="In this town, nobody can lie after sunset...",
                lines=3,
            )
            duration = gr.Slider(
                minimum=45, maximum=60, step=5, value=45,
                label="Target video length (seconds)",
            )
            with gr.Accordion("Character names", open=False):
                main_name = gr.Textbox(label="Main character", value="Leo")
                second_name = gr.Textbox(label="Second character", value="Mia")
            make = gr.Button("✨ GENERATE COMPLETE VIDEO", variant="primary", elem_id="make")
        with gr.Column(scale=2):
            status = gr.Markdown("Enter one town rule and press Generate.")
            script_output = gr.Textbox(label="Generated narration", lines=14, interactive=False)
    video_output = gr.Video(label="Finished vertical MP4", height=520)
    with gr.Accordion("Generation log", open=False):
        log_output = gr.Textbox(label="Engine log", lines=12, interactive=False)

    make.click(
        fn=create_video,
        inputs=[rule, duration, main_name, second_name],
        outputs=[status, script_output, video_output, log_output],
        concurrency_limit=1,
    )

demo.queue(max_size=2, default_concurrency_limit=1).launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", "7860")),
    show_error=True,
)
