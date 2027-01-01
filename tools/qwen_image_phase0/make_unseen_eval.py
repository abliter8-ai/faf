#!/usr/bin/env python3
"""Generate a strictly disjoint 60-prompt unseen-string evaluation set for Track 2.

Verifies programmatically that ZERO quoted strings overlap (exact, lowercased, or
diacritic-stripped) with prompts_1200.jsonl or probe_vis_27.jsonl.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", s.strip().lower())


def main() -> None:
    root = Path(__file__).parent
    banned_exact: set[str] = set()
    banned_norm: set[str] = set()
    for fn in ("prompts_1200.jsonl", "probe_vis_27.jsonl"):
        for line in (root / fn).read_text().splitlines():
            if not line.strip():
                continue
            p = json.loads(line)["prompt"]
            for q in re.findall(r'"([^"]+)"', p):
                banned_exact.add(q.strip().lower())
                banned_norm.add(norm(q))

    specs = [
        ("unseen_en_typo", [
            ("en_01", 'Sunlit brick bakery wall painted with the sign "MORNING LOAF" in cream serif lettering.'),
            ("en_02", 'Weathered tin garage plaque reading "KELP & ANCHOR" hanging beside coiled rope.'),
            ("en_03", 'Minimalist gallery poster on linen paper displaying "SILENT ORBIT" in thin black sans-serif.'),
            ("en_04", 'Vintage railway station board showing "MEADOW JUNCTION" under warm dusk lamps.'),
            ("en_05", 'Chalkboard easel outside a bookshop reading "RARE ATLASES" in tidy white script.'),
            ("en_06", 'Brass nameplate on an oak door engraved with "ARCHIVIST DESK" in soft hallway light.'),
            ("en_07", 'Hand-painted ferry pier sign announcing "NORTH BREAKWATER" against grey sea fog.'),
            ("en_08", 'Retro motel marquee illuminated at twilight reading "CEDAR PINES" in amber bulbs.'),
            ("en_09", 'Botanical conservatory glass etched with "FERN PAVILION" in classic gold leaf.'),
            ("en_10", 'Canvas tote bag lying on gravel printed with "SALT MARSH PRESS" in navy ink.'),
            ("en_11", 'Wooden crate stamped with dark stencil ink reading "HARVEST RESERVE" inside a barn.'),
            ("en_12", 'Stone lintel above a courtyard arch carved with "CLOCKWORK COURT" in shallow relief.'),
        ]),
        ("unseen_irish", [
            ("ga_01", 'Granite coastal milestone under overcast sky carved with "Baile Átha Luain" beside wild heather.'),
            ("ga_02", 'Cast-iron harbour plaque on wet stone reading "Inis Meáin" in raised white lettering.'),
            ("ga_03", 'Painted wooden cottage sign beside hydrangeas reading "Súil Eile" in warm evening light.'),
            ("ga_04", 'Weathered blue rural signpost along a mossy lane displaying "Tír Chonaill".'),
            ("ga_05", 'Slate doorstep plaque framed by sea thrift reading "Cionn tSáile" in crisp cream paint.'),
            ("ga_06", 'Vintage brass street plate mounted on limestone reading "Muileann gCearr".'),
            ("ga_07", 'Hand-lettered pub fascia above a green door showing "Loch Garman" in gold serif type.'),
            ("ga_08", 'Enamel coastal trail marker bolted to timber reading "Dún Garbhán" in bright daylight.'),
            ("ga_09", 'Carved oak lintel over a craft workshop reading "Gort an Choirce" in natural shadow.'),
            ("ga_10", 'Ceramic house number plaque glazed in cobalt reading "Cluain Meala" on whitewash.'),
            ("ga_11", 'Wooden jetty post holding a small directional arrow painted with "Acaill".'),
            ("ga_12", 'Painted boat hull resting on shingle labelled "Cuan Dor" in tidy white capitals.'),
        ]),
        ("unseen_eu_diacritics", [
            ("eu_01", 'Enamel tram stop sign in soft morning fog reading "Łódź Fabryczna" in navy lettering.'),
            ("eu_02", 'Old town tourist board on cobblestones displaying "Český Krumlov" in warm sunlight.'),
            ("eu_03", 'Gold-leaf window decal on a corner bakery reading "Boulangerie Étoile" at dawn.'),
            ("eu_04", 'Cast street sign above brick arches printed with "Straße der Freiheit" cleanly.'),
            ("eu_05", 'Harbour kiosk awning in crisp coastal air lettered "København Kaj" in white sans-serif.'),
            ("eu_06", 'Painted ferry terminal sign against steel clouds reading "Göteborg Hamn".'),
            ("eu_07", 'Ceramic tile wall plaque in dappled shade showing "Sérgio & Filhos" in cobalt glaze.'),
            ("eu_08", 'Wooden library entrance sign framed by ivy reading "Niños Curiosos" in cream paint.'),
            ("eu_09", 'Vintage maritime crate stencilled cleanly with "Gdańsk Shipyard" on timber planks.'),
            ("eu_10", 'Illuminated station timetable header reading "Zürich Enge" in crisp Swiss typography.'),
            ("eu_11", 'Canvas cafe umbrella printed in dark ink reading "Pâtisserie Rêve" on a terrace.'),
            ("eu_12", 'Weathered ski trail marker bolted to pine reading "Östersund Spår" in bright snow.'),
        ]),
        ("unseen_cjk_cyrillic", [
            ("cj_01", 'Warm wooden counter sign inside a quiet cafe reading "珈琲時間" in white brushwork.'),
            ("cj_02", 'Cedar entrance plaque beside stone steps reading "山の温泉" under gentle mist.'),
            ("cj_03", 'Indigo fabric noren hanging over a doorway printed with "海辺の書店" in sharp ink.'),
            ("cj_04", 'Modern backlit transit sign inside a clean hall reading "東京駅" in high contrast.'),
            ("cj_05", 'Paper tea tin sitting on bamboo mat printed with "清晨茶庄" in dark serif characters.'),
            ("cj_06", 'Hanging wooden sign outside a courtyard reading "山间书屋" in warm lantern glow.'),
            ("cj_07", 'Minimalist glass door decal in soft sunlight reading "오후의 찻집" in neat lettering.'),
            ("cj_08", 'Canvas banner beside a harbour railing printed with "푸른 바다" in crisp white.'),
            ("cy_01", 'Vintage green enamel wall sign on plaster reading "МУЗЕЙ" in bold serif capitals.'),
            ("cy_02", 'Cloth awning above a narrow storefront reading "КНИЖНЫЙ" in pale yellow lettering.'),
            ("cy_03", 'Painted wooden bakery board in morning light reading "ПЕКАРНЯ" on dark walnut.'),
            ("cy_04", 'Stone portico inscription above oak doors reading "БИБЛИОТЕКА" in crisp relief.'),
        ]),
        ("unseen_codes_numbers", [
            ("cd_01", 'Brushed aluminum hotel door plate engraved with "ROOM 417B" in sharp black type.'),
            ("cd_02", 'Departure board panel in an airport concourse displaying "FLIGHT EI-904" cleanly.'),
            ("cd_03", 'Cast bronze foundation plaque on red brick reading "EST. 1887" in raised relief.'),
            ("cd_04", 'Vinyl lettering on a corner shop window stating "OPEN 06:30" in neat white type.'),
            ("cd_05", 'Small chalk price tag perched beside sourdough reading "€14.90" in crisp handwriting.'),
            ("cd_06", 'Overhead steel platform banner at a quiet station reading "TRACK 12" in high contrast.'),
            ("cd_07", 'Paper shipping label taped to a parcel printed with "LOT #739" in clean monospace.'),
            ("cd_08", 'White stencil painted across a wooden dock crate reading "NO. 205-A" sharply.'),
            ("cd_09", 'Neon blue sign hanging inside a laundromat window glowing "24/7" clearly.'),
            ("cd_10", 'Overhead directional airport lightbox showing "GATE C-18" in crisp sans-serif.'),
            ("cd_11", 'Minimalist digital wall clock above a desk displaying "19:45" in amber LEDs.'),
            ("cd_12", 'Warning label affixed to a grey steel locker printed with "CODE 82-FX" sharply.'),
        ]),
    ]

    records = []
    seen_new_exact: set[str] = set()
    seen_new_norm: set[str] = set()
    for cat, items in specs:
        for pid, prompt in items:
            qs = re.findall(r'"([^"]+)"', prompt)
            assert len(qs) == 1, f"{pid} expected 1 quoted string, got {qs}"
            q = qs[0]
            qe, qn = q.strip().lower(), norm(q)
            assert qe not in banned_exact, f"LEAK (exact) in {pid}: {q!r}"
            assert qn not in banned_norm, f"LEAK (norm) in {pid}: {q!r}"
            assert qe not in seen_new_exact, f"DUP (exact) in {pid}: {q!r}"
            assert qn not in seen_new_norm, f"DUP (norm) in {pid}: {q!r}"
            seen_new_exact.add(qe)
            seen_new_norm.add(qn)
            records.append({
                "id": f"unseen_{pid}",
                "category": cat,
                "split": "unseen_eval",
                "target_string": q,
                "prompt": prompt,
            })

    out_path = root / "unseen_strings_eval.jsonl"
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n")
    print(f"Wrote {len(records)} strictly disjoint unseen-string prompts -> {out_path} (0 exact/norm leaks vs {len(banned_exact)} banned strings)")


if __name__ == "__main__":
    main()
