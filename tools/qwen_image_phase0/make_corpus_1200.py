#!/usr/bin/env python3
"""Generate a balanced, deterministic 1,200-prompt paired corpus (1,000 train / 200 heldout)
for resident Qwen4-35B-A3B -> Qwen3-VL-8B conditioning-adapter experiments.

Strictly disjoint from tools/qwen_image_validation/visual_prompts.json.
Covers:
  - photorealism, portraits/anatomy, spatial/counting, complex compositions, product/transparency
  - typography (quoted English signage, mixed-case, numbers/dates/prices, invented brand words)
  - multilingual text (Irish fadas, EU diacritics, Japanese, Chinese, Korean, Cyrillic)
"""
from __future__ import annotations

import json
import random
import string
from pathlib import Path

RNG = random.Random(20270101)

SCENES = [
    "sunlit stone cottage", "rainy coastal pier", "busy Tokyo alley", "minimalist Scandinavian kitchen",
    "foggy pine forest trail", "vintage bookshop interior", "neon-lit subway platform", "modern glass atrium",
    "botanical conservatory", "alpine lake reflection", "warm artisan bakery", "industrial brick loft",
    "cobblestone European square", "quiet desert highway", "harbour lighthouse at dusk", "wooden mountain cabin",
]
LIGHTING = [
    "soft morning sunlight", "dramatic overcast daylight", "warm golden hour glow", "cool twilight ambience",
    "crisp studio softbox lighting", "dappled afternoon sun", "moody cinema rim light", "diffused northern window light",
]
LENSES = ["35mm film photograph", "50mm editorial photograph", "85mm portrait photograph", "overhead flat-lay photograph", "wide architectural photograph"]
COLORS = ["navy blue", "forest green", "burnt sienna", "matte black", "cream white", "crimson red", "cobalt blue", "amber gold", "slate grey", "sage green"]
MATERIALS = ["brushed brass", "weathered oak", "glazed stoneware", "frosted glass", "hammered copper", "raw linen", "anodized aluminum", "painted enamel"]
OBJECTS = ["coffee mug", "pocket watch", "ceramic vase", "hardcover book", "fountain pen", "glass carafe", "leather satchel", "compass", "lantern", "camera lens", "tea bowl", "hourglass"]
SUBJECTS = [
    "an elderly ceramicist", "a young violinist", "a carpenter", "a marine biologist", "a baker", "a florist",
    "a watchmaker", "a street cyclist", "a chef plating herbs", "a painter holding a palette",
]
ACTIONS = [
    "holding a mug with both hands", "writing notes in an open sketchbook", "pouring tea into a small cup",
    "adjusting a brass telescope", "slicing sourdough bread", "tying canvas apron strings",
    "examining a leaf through a magnifying glass", "lifting a heavy woven basket",
]
WORDS_EN = [
    "HARBOR", "SIGNAL", "NORTH", "TIMBER", "BEACON", "COASTAL", "QUARRY", "FERMENT", "ANCHOR", "KETTLE",
    "ARCHIVE", "MEADOW", "COBALT", "FOUNDRY", "LANTERN", "ORCHARD", "GRANITE", "STATION", "MARKET", "GARDEN",
    "OPEN DAILY", "FRESH COFFEE", "TICKETS HERE", "PRIVATE DOCK", "EST. 1894", "PLATFORM 4", "EXIT LEFT",
    "NO PARKING", "CLOSED SUNDAY", "SEAFOOD GRILL", "BOOK EXCHANGE", "WATCH REPAIR", "COLD BREW", "BAKERY",
]
IRISH_TEXTS = [
    "Dún Laoghaire", "Gaillimh", "Baile Átha Cliath", "Cill Airne", "Port Láirge", "Sligeach",
    "Corcaigh", "Luimneach", "Inis Oírr", "An Daingean", "Teach an Ché", "Bóthar na Trá",
    "Oifig an Phoist", "Leabharlann", "Caifé na Mara", "Siopa Leabhar", "Fáilte Isteach", "Uisce Beatha",
    "Áras an Uachtaráin", "Cúirt an Mheán Oíche", "Caisleán na hÉireann", "Trá Lí", "Béal Feirste", "Dún na nGall",
]
DIACRITIC_TEXTS = [
    "Boulangerie Saint-Père", "Café Zürich", "Straße der Einheit", "Müller & Söhne", "São Paulo Espresso",
    "Łódź Księgarnia", "Česká Pošta", "Björk Studio", "Hôtel de la Côte", "Piñata Mercado",
    "Crème Brûlée", "Rêve d'Été", "Österreich Bahn", "Smörgåsbord", "Tío José", "Açaí Bar",
]
CJK_CYR_TEXTS = [
    "静かな茶屋", "珈琲専門店", "古書と喫茶", "月夜の港", "山間の温泉", "手打ち蕎麦", "夜間営業中", "北口案内所",
    "青空書房", "海边灯塔", "早点铺", "老街茶馆", "书店入口", "서울 커피", "조용한 서점", "부산 해변",
    "ВОКЗАЛ", "КНИЖНЫЙ МАГАЗИН", "СЕВЕРНЫЙ ПОРТ", "ОТКРЫТО", "АПТЕКА", "ТЕАТР ОПЕРЫ", "КАФЕ У МОРЯ", "МУЗЕЙ ИСКУССТВ",
]
SIGN_SURFACES = [
    "weathered enamel street sign", "carved wooden shop plaque", "neon window tube sign",
    "printed ceramic coffee tin label", "linen tote bag", "heavy brass plaque",
    "chalkboard cafe menu", "vintage railway destination board", "matte poster taped to brick",
]


def rand_brand() -> str:
    cons = "BCDFGHKLMNPRSTVWXZ"
    vows = "AEIOU"
    n = RNG.choice([5, 6, 7, 8, 9])
    s = "".join(RNG.choice(cons if i % 2 == 0 else vows) for i in range(n))
    if RNG.random() < 0.25:
        s = s.title()
    return s


def make_prompt(cat: str) -> str:
    if cat == "photorealism":
        return f"{RNG.choice(LENSES)} of a {RNG.choice(SCENES)} with {RNG.choice(COLORS)} {RNG.choice(MATERIALS)} accents, {RNG.choice(LIGHTING)}, rich natural textures, subtle film grain."
    if cat == "human_anatomy":
        return f"{RNG.choice(LENSES)} of {RNG.choice(SUBJECTS)} {RNG.choice(ACTIONS)}, natural skin texture, relaxed posture, anatomically accurate five fingers on each hand, {RNG.choice(LIGHTING)}."
    if cat == "spatial_counting":
        n1 = RNG.choice([2, 3, 4, 5])
        o1, o2, o3 = RNG.sample(OBJECTS, 3)
        c1, c2 = RNG.sample(COLORS, 2)
        pos = RNG.choice(["to the left of", "to the right of", "behind", "in front of", "above"])
        return f"Clean overhead photograph on a pale oak table: exactly {n1} {c1} {o1}s lined up on the left, a single {c2} {o2} placed {pos} them, and a {RNG.choice(MATERIALS)} {o3} resting diagonally in the corner."
    if cat == "complex_composition":
        s = RNG.choice(SCENES)
        o1, o2, o3 = RNG.sample(OBJECTS, 3)
        c1, c2 = RNG.sample(COLORS, 2)
        return f"Detailed wide interior photograph of a {s}: {c1} hexagonal floor tiles, a {o1} on a round marble table, a {c2} {o2} beside the arched window overlooking rain-slick cobblestones, and a {o3} on a wall shelf, {RNG.choice(LIGHTING)}."
    if cat == "transparency":
        shape = RNG.choice(["circular badge", "hexagonal emblem", "shield icon", "cutout botanical sprig", "minimalist geometric logo", "glassmorphic pill button", "vintage wax seal", "paper sticker"])
        c1, c2 = RNG.sample(COLORS, 2)
        return f"Isolated {c1} {shape} with {c2} accent details and crisp anti-aliased edges, centered on a completely transparent background with zero drop shadow box."
    if cat == "typo_english":
        txt = RNG.choice(WORDS_EN) if RNG.random() < 0.55 else f"{RNG.choice(WORDS_EN)} {RNG.randint(10, 99)}"
        if RNG.random() < 0.3:
            txt = f"${RNG.randint(2, 48)}.{RNG.choice(['00','50','95'])}"
        return f"Close-up editorial photograph of a {RNG.choice(SIGN_SURFACES)} reading \"{txt}\" in crisp lettering, {RNG.choice(LIGHTING)}."
    if cat == "typo_brands":
        b1 = rand_brand()
        extra = f" - {rand_brand()}" if RNG.random() < 0.3 else ""
        return f"Product studio photograph of a {RNG.choice(COLORS)} {RNG.choice(MATERIALS)} bottle and box stamped with the brand name \"{b1}{extra}\" in clean sans-serif type, {RNG.choice(LIGHTING)}."
    if cat == "typo_multichar_mixed":
        code = "".join(RNG.choices(string.ascii_uppercase + string.digits, k=RNG.randint(4, 7)))
        sep = RNG.choice(["-", "/", " "])
        txt = f"{code[:3]}{sep}{code[3:]}"
        return f"Macro photograph of a stamped aluminum serial plate reading \"{txt}\" with sharp embossed characters and subtle scratches, {RNG.choice(LIGHTING)}."
    if cat == "multilingual_irish":
        txt = RNG.choice(IRISH_TEXTS)
        return f"Documentary photograph of a {RNG.choice(COLORS)} {RNG.choice(SIGN_SURFACES)} in Ireland reading \"{txt}\" in clear painted lettering, {RNG.choice(LIGHTING)}."
    if cat == "multilingual_eu":
        txt = RNG.choice(DIACRITIC_TEXTS)
        return f"Street-level photograph of a {RNG.choice(SIGN_SURFACES)} displaying \"{txt}\" in crisp serif typography, {RNG.choice(LIGHTING)}."
    if cat == "multilingual_cjk_cyr":
        txt = RNG.choice(CJK_CYR_TEXTS)
        return f"Natural evening photograph of a {RNG.choice(SIGN_SURFACES)} printed with \"{txt}\" in sharp high-contrast lettering, {RNG.choice(LIGHTING)}."
    raise ValueError(cat)


def main() -> None:
    vis_path = Path(__file__).resolve().parent.parent / "qwen_image_validation" / "visual_prompts.json"
    forbidden = {x["prompt"] for x in json.loads(vis_path.read_text())} if vis_path.exists() else set()
    p224 = Path(__file__).resolve().parent / "prompts_224.jsonl"
    if p224.exists():
        for line in p224.read_text().splitlines():
            if line.strip():
                forbidden.add(json.loads(line)["prompt"])

    # 1,000 train + 200 heldout across 11 categories (heavy typography + multilingual emphasis!)
    quotas = [
        ("photorealism", 80, 16),
        ("human_anatomy", 80, 16),
        ("spatial_counting", 90, 18),
        ("complex_composition", 80, 16),
        ("transparency", 60, 12),
        ("typo_english", 130, 26),
        ("typo_brands", 130, 26),
        ("typo_multichar_mixed", 90, 18),
        ("multilingual_irish", 90, 18),
        ("multilingual_eu", 70, 14),
        ("multilingual_cjk_cyr", 100, 20),
    ]
    rows = []
    seen = set(forbidden)
    for cat, n_tr, n_ho in quotas:
        for split, n in [("train", n_tr), ("heldout", n_ho)]:
            made = 0
            while made < n:
                p = make_prompt(cat)
                if p in seen:
                    continue
                seen.add(p)
                rows.append({"id": f"{split}_{cat}_{made:03d}", "category": cat, "split": split, "prompt": p})
                made += 1

    out_path = Path(__file__).resolve().parent / "prompts_1200.jsonl"
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    n_tr = sum(1 for r in rows if r["split"] == "train")
    n_ho = sum(1 for r in rows if r["split"] == "heldout")
    print(f"Wrote {len(rows)} unique prompts ({n_tr} train, {n_ho} heldout) -> {out_path}")


if __name__ == "__main__":
    main()
