#!/usr/bin/env python3
"""
Build the 'Aggie Pride!' + dog-bark audio file the robot plays when the
Bark button is pressed in the dashboard.

Output: backend/audio/aggie_bark_v3.mp3 + .wav
Requires: edge-tts (preferred) or gTTS, plus ffmpeg on PATH.
"""
import asyncio
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE     = Path(__file__).parent
BARK_SRC = HERE / "dog-barking.wav"
OUT_MP3  = HERE / "aggie_bark_v3.mp3"
OUT_WAV  = HERE / "aggie_bark_v3.wav"

FFMPEG = shutil.which("ffmpeg") or "/snap/bin/ffmpeg"

# Microsoft Neural voice — natural younger-sounding male, like a college student.
VOICE = "en-US-DavisNeural"
PHRASE = "Aggie Pride!"


def run(cmd):
    print("  $", " ".join(cmd))
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


async def _synth_edge(out_path: Path) -> bool:
    """Try Microsoft's edge-tts neural voice. Returns True on success."""
    try:
        import edge_tts
    except ImportError:
        return False
    try:
        tts = edge_tts.Communicate(PHRASE, voice=VOICE)
        await tts.save(str(out_path))
        if out_path.stat().st_size > 0:
            return True
    except Exception as e:
        print(f"  edge-tts failed ({e.__class__.__name__}); falling back to gTTS")
    return False


def _synth_gtts(out_path: Path) -> None:
    from gtts import gTTS
    gTTS(text=PHRASE, lang="en", tld="com", slow=True).save(str(out_path))


def synth_tts(out_path: Path) -> None:
    if asyncio.run(_synth_edge(out_path)):
        print("  used edge-tts (neural voice)")
    else:
        _synth_gtts(out_path)
        print("  used gTTS (fallback)")


def main():
    if not BARK_SRC.exists():
        sys.exit(f"missing source bark sample: {BARK_SRC}")

    # Snap's ffmpeg cannot access /tmp; use a tempdir under the project tree.
    with tempfile.TemporaryDirectory(dir=str(HERE)) as td:
        td = Path(td)
        voice_mp3 = td / "voice.mp3"
        list_txt  = td / "concat.txt"

        # 1. Synthesize "Aggie Pride!" — prefer edge-tts neural voice;
        #    fall back to gTTS if Microsoft's endpoint rate-limits us.
        print("synthesizing TTS ...")
        synth_tts(voice_mp3)

        # 2. Re-encode both inputs to a uniform 44.1 kHz stereo MP3 and
        #    apply loudness normalization + a strong gain boost so the
        #    robot's speaker (which is quiet) is audible.
        #    For the bark, trim to JUST the first bark (~0.25–0.85 s of
        #    the source) so we only get one woof, not the whole sequence.
        voice_norm = td / "voice_n.mp3"
        bark_norm  = td / "bark_n.mp3"
        # Loudness chain pushed to the practical max:
        #   loudnorm -> compressor (lifts average level) -> alimiter
        #   (prevents harsh clipping near 0 dBFS).
        loud_chain = (
            "loudnorm=I=-6:LRA=4:TP=-0.3,"
            "acompressor=threshold=-18dB:ratio=4:attack=5:release=80,"
            "volume=8dB,"
            "alimiter=limit=0.97"
        )
        run([FFMPEG, "-y", "-i", str(voice_mp3),
             "-ar", "44100", "-ac", "2", "-b:a", "192k",
             "-af", f"atempo=0.75,{loud_chain}",
             str(voice_norm)])
        run([FFMPEG, "-y", "-ss", "0.25", "-to", "0.85", "-i", str(BARK_SRC),
             "-ar", "44100", "-ac", "2", "-b:a", "192k",
             "-af", loud_chain,
             str(bark_norm)])

        # 3. Concat: short silence between voice and bark.
        silence = td / "silence.mp3"
        run([FFMPEG, "-y", "-f", "lavfi",
             "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
             "-t", "0.2", "-b:a", "192k", str(silence)])

        list_txt.write_text(
            f"file '{voice_norm}'\nfile '{silence}'\nfile '{bark_norm}'\n"
        )
        run([FFMPEG, "-y", "-f", "concat", "-safe", "0",
             "-i", str(list_txt), "-c", "copy", str(OUT_MP3)])

        # Also write a 44.1kHz 16-bit PCM WAV — the Go2 AudioHub expects WAV
        # and we want to avoid pydub's mp3->wav conversion (snap-ffmpeg
        # has filesystem sandbox issues with pydub's tempfiles).
        run([FFMPEG, "-y", "-i", str(OUT_MP3),
             "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(OUT_WAV)])

    print(f"\nwrote {OUT_MP3} ({OUT_MP3.stat().st_size // 1024} KB)")
    print(f"wrote {OUT_WAV} ({OUT_WAV.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
