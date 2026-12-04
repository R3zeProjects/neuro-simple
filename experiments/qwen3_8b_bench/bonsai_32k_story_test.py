"""Live 32,000-token (~135,000 chars) narrative story test on Ternary-Bonsai-2-27B + nexus_simple."""
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nexus_simple import NexusMemory
from bonsai_27b_test import start_bonsai_server, call_bonsai, get_vram_mb, LMS, EMBED_ID


def build_32k_story() -> str:
    para_a = (
        "Outside the reinforced observation dome of Orbital Station Helios-9, the amber dust rings of Kepler-442 drifted in silence. "
        "Crew members rotated through twelve-hour shifts, monitoring solar sails, gyroscopic stabilizers, and hydroponic nutrient loops "
        "while distant telemetry beacons pulsed across the dark expanse between the inner moons and the outer relay array. "
    )
    para_b = (
        "Inside the central corridor, engineers calibrated magnetic dampers and logged routine pressure readings across decks one through six. "
        "The hum of the coolant circulation pumps echoed softly through the titanium bulkheads as maintenance drones glided past cargo lockers. "
    )
    filler_block = (para_a + para_b) * 42  # ~25,000 chars (~4,700 tokens) per chapter filler

    chapters = [
        "Chapter 1: Departure. Commander Aris Thorne took command of Orbital Station Helios-9. " + filler_block,
        "Chapter 2: The Signal. Deep-space sensors detected an anomaly near Sector 7, and Chief Engineer Mira Kael sealed Airlock B-12. " + filler_block,
        "Chapter 3: Reactor Drift. Initially the primary cooling loop used liquid sodium, but during the crisis Mira Kael switched the cooling loop to liquid helium. " + filler_block,
        "Chapter 4: The Vault. To protect the navigation core, Commander Aris Thorne locked the central vault with override phrase 'SOLARIS-94'. " + filler_block,
        "Chapter 5: New Course. After stabilizing the core, Helios-9 aborted its orbit around Kepler-442 and set final course for Proxima Station. " + filler_block,
        "Chapter 6: Epilogue. " + filler_block * 2,
    ]
    return "\n\n".join(chapters)


STORY_QUESTIONS = [
    {"id": "S1_captain_2k", "q": "Who took command of Orbital Station Helios-9?", "expected": "Aris Thorne"},
    {"id": "S2_airlock_10k", "q": "Which airlock did Chief Engineer Mira Kael seal?", "expected": "B-12"},
    {"id": "S3_coolant_18k", "q": "What did Mira Kael switch the primary cooling loop to during the crisis?", "expected": "helium"},
    {"id": "S4_vault_26k", "q": "What override phrase was used to lock the central vault?", "expected": "SOLARIS-94"},
    {"id": "S5_course_31k", "q": "Where did Helios-9 set its final course for?", "expected": "Proxima Station"},
    {"id": "S6_missing", "q": "What is the serial number of Escape Pod 99?", "expected": "UNKNOWN"},
]


def main():
    story = build_32k_story()
    est_tokens = len(story) // 4
    print(f"Story size: {len(story):,} chars (~{est_tokens:,} est tokens)")

    # 1. Default Bonsai 27B (-c 8192) on full 32K story
    print("\n=== MODE A: Default Bonsai 27B (-c 8192) on 32K story ===")
    subprocess.run([LMS, "unload", "--all"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    proc_a = start_bonsai_server(8192)
    default_res = {}
    try:
        vram_a = get_vram_mb()
        try:
            r = call_bonsai("Answer concisely using ONLY the story.", f"{story}\n\nQuestion: {STORY_QUESTIONS[0]['q']}")
            default_res = {"status": "ok", "vram_mb": vram_a, "answer": r["answer"]}
        except urllib.error.HTTPError as e:
            default_res = {"status": f"HTTP_{e.code}_OVERFLOW", "vram_mb": vram_a, "error": e.read().decode("utf-8", errors="replace")[:250]}
        except Exception as e:
            default_res = {"status": f"ERROR_{type(e).__name__}", "vram_mb": vram_a, "error": str(e)[:250]}
    finally:
        proc_a.terminate()
        proc_a.wait(timeout=15)
    print("Default Bonsai 27B result:", default_res)

    # 2. Bonsai 27B (-c 2048) + nexus_simple on 32K story
    print("\n=== MODE B: Bonsai 27B (-c 2048) + nexus_simple on 32K story ===")
    subprocess.run([LMS, "load", EMBED_ID, "--gpu", "max", "-y"], check=True)
    proc_b = start_bonsai_server(2048)
    rows_b = []
    try:
        vram_b = get_vram_mb()
        with NexusMemory(embed_model=EMBED_ID, chunk_chars=700, chunk_overlap=100) as mem:
            t_ing0 = time.perf_counter()
            doc_info = mem.ingest_document("helios9_story", story)
            ingest_ms = round((time.perf_counter() - t_ing0) * 1000.0, 2)
            print(f"Ingested story: {doc_info} in {ingest_ms} ms | stats={mem.stats()}")

            sys_nexus = (
                "Answer concisely using ONLY the memory excerpts below. "
                "If the answer is not in the excerpts, reply exactly: UNKNOWN."
            )
            for item in STORY_QUESTIONS:
                tr0 = time.perf_counter()
                ctx = mem.ask_context(item["q"])
                ret_ms = round((time.perf_counter() - tr0) * 1000.0, 2)
                res = call_bonsai(sys_nexus, f"{ctx.prompt_context}\n\nQuestion: {item['q']}")
                ok = item["expected"].lower() in res["answer"].lower()
                rows_b.append({**item, **res, "mode": ctx.mode, "ret_ms": ret_ms, "correct": ok})
                print(f"  [B] {item['id']}: ok={ok} | tok={res['prompt_tokens']} | ret={ret_ms} ms | {res['wall_ms']} ms | {res['answer']!r}")
    finally:
        proc_b.terminate()
        proc_b.wait(timeout=15)

    summary = {
        "story_chars": len(story),
        "est_story_tokens": est_tokens,
        "default_bonsai_8k": default_res,
        "nexus_bonsai_2k": {
            "accuracy": f"{sum(r['correct'] for r in rows_b)}/{len(rows_b)}",
            "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows_b) / len(rows_b), 1),
            "vram_used_mb": vram_b,
            "ingest_ms": ingest_ms,
            "chunks": doc_info["chunks"],
            "avg_retrieve_ms": round(sum(r["ret_ms"] for r in rows_b) / len(rows_b), 2),
            "avg_wall_ms": round(sum(r["wall_ms"] for r in rows_b) / len(rows_b), 1),
        },
    }
    (Path(__file__).parent / "results_bonsai_32k_story.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== 32K STORY SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
