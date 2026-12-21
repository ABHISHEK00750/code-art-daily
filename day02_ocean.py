"""Day 02: an open ocean at sunset, ray traced one pixel at a time.

Every pixel shoots a ray from a gently bobbing boat. Rays that go up see a sunset sky with
clouds lit from below; rays that go down hit the sea, a sum of twelve sharp-crested sine waves.
The wave normals give Fresnel reflections of that sky, the sun's glitter path, turquoise light
through the crests, a little foam and haze at the horizon. Waves too small for a pixel are not
dropped: their slope is handed to the specular roughness, which is what spreads the sun into
a long glittering road. Everything is driven by time, so any frame can be rendered alone.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day02_ocean.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""

# Single-file version: everything this scene needs is in this one file.
# Needs: pip install pygame numpy   (imageio + imageio-ffmpeg only for --export)
from __future__ import annotations


# ======================================================================
# love_common (shared helpers)
# ======================================================================

import argparse
import keyword
import re
import sys
import ctypes
import math
import os
import unicodedata
from pathlib import Path

import numpy as np
import pygame


FPS = 60
CAPTION_SECONDS = 1.6
VIDEO_FOLDER = "video"
USERNAME = "abhi"
CAPTION_COLOR, CAPTION_DIM = (255, 214, 226), (178, 160, 172)
HUD_COLOR, HUD_DIM = (190, 190, 190), (130, 130, 130)
DUST_COLOR = (255, 206, 140)
TAU = math.tau


# ---------------------------------------------------------------- languages
LANGUAGES = (
    ("English", "I love you"), ("Spanish", "Te amo"), ("French", "Je t'aime"),
    ("German", "Ich liebe dich"), ("Italian", "Ti amo"), ("Portuguese", "Eu te amo"),
    ("Dutch", "Ik hou van jou"), ("Swedish", "Jag älskar dig"), ("Norwegian", "Jeg elsker deg"),
    ("Danish", "Jeg elsker dig"), ("Icelandic", "Ég elska þig"), ("Faroese", "Eg elski teg"),
    ("Finnish", "Minä rakastan sinua"), ("Estonian", "Ma armastan sind"), ("Hungarian", "Szeretlek"),
    ("Polish", "Kocham cię"), ("Czech", "Miluji tě"), ("Slovak", "Ľúbim ťa"),
    ("Slovenian", "Ljubim te"), ("Croatian", "Volim te"), ("Serbian", "Волим те"),
    ("Bosnian", "Volim te"), ("Macedonian", "Те сакам"), ("Bulgarian", "Обичам те"),
    ("Russian", "Я тебя люблю"), ("Ukrainian", "Я тебе кохаю"), ("Belarusian", "Я цябе кахаю"),
    ("Lithuanian", "Aš tave myliu"), ("Latvian", "Es tevi mīlu"), ("Romanian", "Te iubesc"),
    ("Albanian", "Të dua"), ("Greek", "Σ' αγαπώ"), ("Turkish", "Seni seviyorum"),
    ("Azerbaijani", "Səni sevirəm"), ("Kazakh", "Мен сені сүйемін"), ("Uzbek", "Men seni sevaman"),
    ("Kyrgyz", "Мен сени сүйөм"), ("Turkmen", "Men seni söýýärin"), ("Tatar", "Мин сине яратам"),
    ("Bashkir", "Мин һине яратам"), ("Chuvash", "Эпĕ сана юрататăп"), ("Mongolian", "Би чамд хайртай"),
    ("Georgian", "მიყვარხარ"), ("Armenian", "Ես քեզ սիրում եմ"), ("Arabic", "أحبك"),
    ("Persian", "دوستت دارم"), ("Urdu", "میں تم سے محبت کرتا ہوں"), ("Pashto", "زه تا سره مینه لرم"),
    ("Kurdish (Sorani)", "خۆشم دەوێیت"), ("Kurdish (Kurmanji)", "Ez ji te hez dikim"),
    ("Hebrew", "אני אוהב אותך"), ("Yiddish", "איך האב דיך ליב"),
    ("Hindi", "मैं तुमसे प्यार करता हूँ"), ("Bengali", "আমি তোমাকে ভালোবাসি"),
    ("Punjabi", "ਮੈਂ ਤੈਨੂੰ ਪਿਆਰ ਕਰਦਾ ਹਾਂ"), ("Gujarati", "હું તને પ્રેમ કરું છું"),
    ("Marathi", "मी तुझ्यावर प्रेम करतो"), ("Tamil", "நான் உன்னை காதலிக்கிறேன்"),
    ("Telugu", "నేను నిన్ను ప్రేమిస్తున్నాను"), ("Kannada", "ನಾನು ನಿನ್ನನ್ನು ಪ್ರೀತಿಸುತ್ತೇನೆ"),
    ("Malayalam", "ഞാൻ നിന്നെ സ്നേഹിക്കുന്നു"), ("Odia", "ମୁଁ ତୁମକୁ ଭଲ ପାଏ"),
    ("Assamese", "মই তোমাক ভাল পাওঁ"), ("Nepali", "म तिमीलाई माया गर्छु"), ("Sinhala", "මම ඔයාට ආදරෙයි"),
    ("Sanskrit", "त्वयि स्निह्यामि"), ("Konkani", "हांव तुजेर मोग करता"),
    ("Maithili", "हम अहाँसँ प्रेम करैत छी"), ("Bhojpuri", "हम तोहसे प्यार करेलीं"),
    ("Manipuri", "ঐ নংবু নুংশি"), ("Sindhi", "مان توسان پيار ڪريان ٿو"),
    ("Chinese (Mandarin)", "我爱你"), ("Cantonese", "我愛你"), ("Japanese", "愛してる"),
    ("Korean", "사랑해"), ("Vietnamese", "Anh yêu em"), ("Thai", "ฉันรักคุณ"),
    ("Lao", "ຂ້ອຍຮັກເຈົ້າ"), ("Khmer", "ខ្ញុំស្រលាញ់អ្នក"), ("Burmese", "ချစ်တယ်"),
    ("Tibetan", "ང་ཁྱེད་རང་ལ་དགའ་པོ་ཡོད།"), ("Indonesian", "Aku cinta kamu"),
    ("Malay", "Saya cintakan awak"), ("Tagalog", "Mahal kita"), ("Cebuano", "Gihigugma tika"),
    ("Ilocano", "Ay-ayaten ka"), ("Hiligaynon", "Palangga ta ka"), ("Javanese", "Aku tresna marang kowe"),
    ("Sundanese", "Abdi bogoh ka anjeun"), ("Waray", "Hinigugma ta ikaw"),
    ("Kapampangan", "Kaluguran daka"), ("Bikol", "Namumutan ta ka"), ("Pangasinan", "Inaro taka"),
    ("Tetum", "Hau hadomi o"), ("Malagasy", "Tiako ianao"), ("Hawaiian", "Aloha au iā ʻoe"),
    ("Māori", "Kei te aroha au ki a koe"), ("Samoan", "Ou te alofa ia te oe"), ("Tongan", "ʻOfa atu"),
    ("Fijian", "Au domoni iko"), ("Tahitian", "Ua here au ia oe"), ("Chamorro", "Hu guaiya hao"),
    ("Kiribati", "I tangiriko"), ("Swahili", "Nakupenda"), ("Amharic", "እወድሃለሁ"),
    ("Somali", "Waan ku jeclahay"), ("Oromo", "Sin jaalladha"), ("Yoruba", "Mo nífẹ̀ẹ́ rẹ"),
    ("Igbo", "A hụrụ m gị n'anya"), ("Hausa", "Ina son ki"), ("Zulu", "Ngiyakuthanda"),
    ("Xhosa", "Ndiyakuthanda"), ("Afrikaans", "Ek is lief vir jou"), ("Sesotho", "Ke a o rata"),
    ("Setswana", "Ke a go rata"), ("Shona", "Ndinokuda"), ("Kinyarwanda", "Ndagukunda"),
    ("Kirundi", "Ndagukunda"), ("Luganda", "Nkwagala"), ("Lingala", "Nalingi yo"),
    ("Wolof", "Dama la nob"), ("Twi", "Me dɔ wo"), ("Ewe", "Melɔ̃ wò"), ("Fula", "Mi yidi ma"),
    ("Chichewa", "Ndimakukonda"), ("Bemba", "Ndakutemwa"), ("Tsonga", "Ndza ku rhandza"),
    ("Venda", "Ndi a ni funa"), ("Swati", "Ngiyakutsandza"), ("Ndebele", "Ngiyakuthanda"),
    ("Kikuyu", "Nĩngwendete"), ("Luo", "Aheri"), ("Sango", "Mbi yé mo"), ("Kongo", "Mono ke zola nge"),
    ("Bambara", "N b'i fɛ"), ("Fon", "Un yí wan nú we"), ("Northern Sotho", "Ke a go rata"),
    ("Haitian Creole", "Mwen renmen ou"), ("Jamaican Patois", "Mi love yuh"),
    ("Tok Pisin", "Mi laikim yu"), ("Bislama", "Mi lavem yu"), ("Esperanto", "Mi amas vin"),
    ("Latin", "Te amo"), ("Irish", "Tá grá agam duit"), ("Scottish Gaelic", "Tha gaol agam ort"),
    ("Welsh", "Rwy'n dy garu di"), ("Breton", "Da garout a ran"), ("Cornish", "My a'th kar"),
    ("Manx", "Ta graih aym ort"), ("Basque", "Maite zaitut"), ("Catalan", "T'estimo"),
    ("Galician", "Quérote"), ("Occitan", "T'aimi"), ("Corsican", "Ti tengu caru"),
    ("Sardinian", "Deo t'amo"), ("Sicilian", "Ti vogghiu beni"), ("Neapolitan", "Te voglio bene"),
    ("Venetian", "Te vojo ben"), ("Friulian", "Ti vuei ben"), ("Romansh", "Jau t'amel"),
    ("Luxembourgish", "Ech hunn dech gär"), ("West Frisian", "Ik hâld fan dy"),
    ("Alsatian", "Ich hab di gära"), ("Swiss German", "Ich liebä di"), ("Bavarian", "I mog di"),
    ("Low German", "Ik heff di leev"), ("Limburgish", "Ich hoa dich leef"), ("Walloon", "Dji t'inme"),
    ("Asturian", "Quiérote"), ("Aragonese", "T'aimo"), ("Ladino", "Te kero"), ("Maltese", "Inħobbok"),
    ("Upper Sorbian", "Lubuju će"), ("Kashubian", "Kòchóm cë"), ("Rusyn", "Я тя люблю"),
    ("Northern Sámi", "Mun ráhkistan du"), ("Greenlandic", "Asavakkit"), ("Inuktitut", "ᓇᒡᓕᒋᕙᒋᑦ"),
    ("Cherokee", "ᎬᎨᏳᎢ"), ("Navajo", "Ayóó ánííníshní"), ("Lakota", "Tečhíȟila"),
    ("Ojibwe", "Gizaagi'in"), ("Cree", "Kisâkihitin"), ("Mohawk", "Konnorónhkwa"),
    ("Quechua", "Munakuyki"), ("Aymara", "Munsmawa"), ("Guaraní", "Rohayhu"),
    ("Nahuatl", "Nimitztlazohtla"), ("Yucatec Maya", "In k'áat ech"), ("Papiamento", "Mi ta stimabo"),
    ("Sranan Tongo", "Mi lobi yu"), ("Cape Verdean Creole", "N ta amabu"),
    ("Mauritian Creole", "Mo kontan twa"), ("Seychellois Creole", "Mon kontan ou"),
    ("Hmong", "Kuv hlub koj"), ("Uyghur", "مەن سىزنى ياخشى كۆرىمەن"), ("Tajik", "Ман туро дӯст медорам"),
    ("Ossetian", "Æз дæ уарзын"), ("Chechen", "Со хьо еза"), ("Sakha", "Мин эйигин таптыыбын"),
    ("Buryat", "Би шамда дуратайб"), ("Karakalpak", "Men seni súyemen"),
    ("Crimean Tatar", "Men seni sevem"), ("Gagauz", "Seni severim"), ("Udmurt", "Мон тонэ яратӥсько"),
    ("Mari", "Мый тыйым йӧратем"), ("Komi", "Ме радейта тэнӧ"), ("Erzya", "Мон вечкан тонь"),
    ("Karelian", "Minä suvaičen sinuu"), ("Scots", "A loue ye"), ("Old English", "Ic lufie þē"),
    ("Taiwanese Hokkien", "Guá ài lí"), ("Zhuang", "Gou gyaez mwngz"), ("Romani", "Me kamav tut"),
    ("Mizo", "Ka hmangaih che"), ("Khasi", "Nga ieit ia phi"), ("Interlingua", "Io te ama"),
    ("Ido", "Me amas tu"), ("Lojban", "mi do prami"), ("Toki Pona", "mi olin e sina"),
    ("Sindarin (Elvish)", "Gerich veleth nín"), ("Klingon", "qamuSHa'"),
)


# ---------------------------------------------------------------- multilingual text
SCRIPT_PREFIXES = (
    ("DEVANAGARI", "Deva"), ("BENGALI", "Beng"), ("GURMUKHI", "Guru"), ("GUJARATI", "Gujr"),
    ("ORIYA", "Orya"), ("TAMIL", "Taml"), ("TELUGU", "Telu"), ("KANNADA", "Knda"),
    ("MALAYALAM", "Mlym"), ("SINHALA", "Sinh"), ("THAI", "Thai"), ("LAO", "Laoo"),
    ("KHMER", "Khmr"), ("MYANMAR", "Mymr"), ("TIBETAN", "Tibt"), ("HIRAGANA", "Hira"),
    ("KATAKANA", "Hira"), ("CJK", "Hani"), ("HANGUL", "Hang"), ("GEORGIAN", "Geor"),
    ("ARMENIAN", "Armn"), ("ETHIOPIC", "Ethi"), ("CHEROKEE", "Cher"), ("CANADIAN", "Cans"),
    ("ARABIC", "Arab"), ("HEBREW", "Hebr"), ("CYRILLIC", "Cyrl"), ("GREEK", "Grek"),
)
LATIN_FONTS = ("seguisb.ttf", "segoeui.ttf", "arial.ttf")
SCRIPT_FONTS = {
    "Deva": ("Nirmala.ttc",), "Beng": ("Nirmala.ttc",), "Guru": ("Nirmala.ttc",),
    "Gujr": ("Nirmala.ttc",), "Orya": ("Nirmala.ttc",), "Taml": ("Nirmala.ttc",),
    "Telu": ("Nirmala.ttc",), "Knda": ("Nirmala.ttc",), "Mlym": ("Nirmala.ttc",),
    "Sinh": ("Nirmala.ttc",), "Thai": ("LeelawUI.ttf",), "Laoo": ("LeelawUI.ttf",),
    "Khmr": ("LeelawUI.ttf",), "Mymr": ("mmrtext.ttf",), "Tibt": ("himalaya.ttf",),
    "Hira": ("YuGothM.ttc", "msgothic.ttc"), "Hani": ("msyh.ttc", "simsun.ttc"),
    "Hang": ("malgun.ttf",), "Geor": ("seguisb.ttf", "sylfaen.ttf"), "Armn": ("seguisb.ttf", "sylfaen.ttf"),
    "Ethi": ("ebrima.ttf",), "Cher": ("gadugi.ttf",), "Cans": ("gadugi.ttf",),
    "Arab": ("segoeui.ttf", "arial.ttf"), "Hebr": ("seguisb.ttf", "segoeui.ttf", "arial.ttf"),
}
RTL_SCRIPTS = {"Arab", "Hebr"}
FONT_DIR = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"


def detect_script(text: str) -> str:
    found = "Latn"
    for ch in text:
        if not unicodedata.category(ch).startswith("L"):
            continue
        name = unicodedata.name(ch, "")
        for prefix, tag in SCRIPT_PREFIXES:
            if name.startswith(prefix):
                if tag == "Hira":
                    return tag              # kana decides Japanese even with kanji around
                found = tag
                break
    return found


class TextMaker:
    """Renders any of the phrases with a font that has its glyphs, shaped and in the right direction."""

    def __init__(self):
        self.fonts: dict = {}
        self.ttf = None
        try:
            lib = ctypes.CDLL(str(Path(pygame.__file__).parent / "SDL2_ttf.dll"))
            lib.TTF_SetDirection.argtypes = [ctypes.c_int]
            self.ttf = lib
        except (OSError, AttributeError):
            pass

    def _direction(self, rtl: bool) -> None:
        if self.ttf is not None:
            self.ttf.TTF_SetDirection(5 if rtl else 4)   # HB_DIRECTION_RTL / LTR

    def font(self, file: str, size: int, script: str) -> pygame.font.Font | None:
        key = (file, size, script)
        if key not in self.fonts:
            path = FONT_DIR / file
            if path.exists():
                self._direction(script in RTL_SCRIPTS)
                f = pygame.font.Font(str(path), size)
                if hasattr(f, "set_script"):
                    f.set_script(script if script != "Hira" else "Hira")
                self._direction(False)
            else:
                f = None
            self.fonts[key] = f
        return self.fonts[key]

    def pick(self, text: str) -> tuple[str, str] | None:
        """(font file, script) that covers every letter of text, or None."""
        script = detect_script(text)
        if script in RTL_SCRIPTS and self.ttf is None:
            return None
        letters = "".join(ch for ch in text if unicodedata.category(ch)[0] in "LN")
        for file in SCRIPT_FONTS.get(script, LATIN_FONTS):
            f = self.font(file, 24, script)
            if f is not None and all(m is not None for m in f.metrics(letters)):
                return file, script
        return None

    def render(self, text: str, spec: tuple[str, str], size: int, color) -> pygame.Surface:
        file, script = spec
        f = self.font(file, max(6, size), script)
        self._direction(script in RTL_SCRIPTS)
        surf = f.render(text, True, color)
        self._direction(False)
        return surf.convert_alpha()

    def latin(self, size: int, file: str = "seguisb.ttf") -> pygame.font.Font:
        f = self.font(file, size, "Latn")
        return f if f is not None else pygame.font.Font(None, size)


# ---------------------------------------------------------------- math helpers
def smoothstep(lo, hi, x):
    x = np.clip((np.asarray(x, dtype=np.float64) - lo) / (hi - lo), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def normalize(v):
    v = np.asarray(v, np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# ---------------------------------------------------------------- letter grid


# ---------------------------------------------------------------- camera


# ---------------------------------------------------------------- stage
class Stage:
    """Base for a scene: canvas, multilingual text, caption, HUD, glow and drifting dust."""

    INTRO_SECONDS = 8.0
    LOOP_SECONDS = 14.0
    TITLE = "I love you"
    BACKGROUND = (7, 5, 9)

    def __init__(self, width: int, height: int, portrait: bool = False):
        self.size = (width, height)
        self.portrait = portrait
        self.k = min(width, height) / 1080
        self.canvas = pygame.Surface(self.size, 0, 32)
        self.text = TextMaker()
        self.langs = []
        for name, phrase in LANGUAGES:
            spec = self.text.pick(phrase)
            if spec is None:
                print(f"skipped (no font): {name}")
            else:
                self.langs.append((name, phrase, spec))
        self.hud_font = pygame.font.Font(pygame.font.match_font("consolas,couriernew,monospace"),
                                         max(11, round(21 * self.k)))
        self.captions: dict[int, tuple] = {}
        title_size = round((40 if portrait else 24) * self.k)
        self.title = self.text.latin(title_size, "segoeuil.ttf").render(
            f"{self.TITLE}  ·  in {len(self.langs)} languages", True, (214, 182, 194)).convert_alpha()
        self.dust = np.random.default_rng(99).random((70, 4))
        self.dust_sprites = []
        r = max(2, round(4 * self.k))
        for level in (0.35, 0.6, 1.0):
            s = pygame.Surface((2 * r + 1, 2 * r + 1))
            for i in range(r, 0, -1):
                c = [int(v * level * (1 - i / (r + 1)) ** 1.5) for v in DUST_COLOR]
                pygame.draw.circle(s, c, (r, r), i)
            self.dust_sprites.append(s)

    def timing(self, seconds: float) -> tuple[float, float]:
        phase = TAU * (seconds - self.INTRO_SECONDS) / self.LOOP_SECONDS
        t = min(1.0, seconds / self.INTRO_SECONDS) if self.INTRO_SECONDS > 0 else 1.0
        return phase, t

    def draw(self, seconds: float) -> pygame.Surface:
        raise NotImplementedError

    def phrase(self, lang: int, size: int, color) -> pygame.Surface:
        _, phrase, spec = self.langs[lang % len(self.langs)]
        return self.text.render(phrase, spec, max(6, int(size)), tuple(int(c) for c in np.clip(color, 0, 255)))

    def caption_state(self, seconds: float, t: float) -> tuple[int, float]:
        slot = max(0.0, seconds - 0.55 * self.INTRO_SECONDS) / CAPTION_SECONDS
        idx = int(slot) % len(self.langs)
        f = slot % 1.0
        alpha = float(smoothstep(0.0, 0.14, f) * (1 - smoothstep(0.84, 1.0, f)))
        return idx, alpha * float(smoothstep(0.5, 0.7, t))

    SHOW_CAPTION = False   # the "I love you · in N languages" title and the big phrase + language name

    def draw_caption(self, idx: int, alpha: float, y_frac: float | None = None) -> None:
        if not self.SHOW_CAPTION:
            return
        w, h = self.size
        self.canvas.blit(self.title, self.title.get_rect(center=(w / 2, h * (0.10 if self.portrait else 0.045))))
        if alpha <= 0.01:
            return
        if idx not in self.captions:
            name, phrase, spec = self.langs[idx]
            big = self.text.render(phrase, spec, round((54 if self.portrait else 44) * self.k), CAPTION_COLOR)
            small = self.text.latin(round((26 if self.portrait else 20) * self.k), "segoeui.ttf").render(
                f"{name}   ·   {idx + 1} / {len(self.langs)}", True, CAPTION_DIM).convert_alpha()
            self.captions[idx] = (big, small)
        big, small = self.captions[idx]
        y = h * (y_frac if y_frac is not None else (0.84 if self.portrait else 0.885))
        lift = (1 - alpha) * 8 * self.k
        big.set_alpha(int(255 * alpha))
        small.set_alpha(int(255 * alpha))
        self.canvas.blit(big, big.get_rect(center=(w / 2, y + lift)))
        self.canvas.blit(small, small.get_rect(center=(w / 2, y + big.get_height() * 0.5 + 22 * self.k + lift)))

    def draw_hud(self, lines: list[str]) -> None:
        font, margin = self.hud_font, round(44 * self.k)
        line = round(font.get_linesize() * 1.25)
        rows = [(USERNAME, HUD_COLOR)] + [(s, HUD_DIM) for s in lines]
        top = self.size[1] - margin - line * len(rows)
        for i, (s, color) in enumerate(rows):
            self.canvas.blit(font.render(s, True, color), (margin, top + i * line))

    def draw_glow(self, strength: int = 100) -> None:
        w, h = self.size
        small = pygame.transform.smoothscale(self.canvas, (max(1, w // 6), max(1, h // 6)))
        small = pygame.transform.smoothscale(small, (max(1, w // 14), max(1, h // 14)))
        small.fill((strength, strength, strength), special_flags=pygame.BLEND_RGB_MULT)
        self.canvas.blit(pygame.transform.smoothscale(small, self.size), (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    def draw_dust(self, phase: float, t: float) -> None:
        turn = phase / TAU
        w, h = self.size
        for x, y, offset, glow in self.dust:
            at = (y + turn * (1 + int(glow * 2))) % 1.0
            px = (x + 0.02 * math.sin(phase + TAU * offset)) * w
            py = (1 - at) * h
            shine = (0.5 + 0.5 * math.sin(3 * phase + TAU * glow)) ** 2 * math.sin(math.pi * at)
            level = int(shine * smoothstep(0.3, 1.0, t) * 3.2)
            if level > 0:
                sprite = self.dust_sprites[min(level, 3) - 1]
                self.canvas.blit(sprite, sprite.get_rect(center=(px, py)), special_flags=pygame.BLEND_RGB_ADD)


# ---------------------------------------------------------------- video export
class Exporter:
    MODES = {
        "lossless": ("libx264rgb", "rgb24", ["-qp", "0", "-preset", "veryfast"]),
        "social": ("libx264", "yuv420p",
                   ["-crf", "14", "-preset", "medium", "-tune", "animation", "-profile:v", "high",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-movflags", "+faststart"]),
    }

    def __init__(self, mode: str, name: str, seconds: float, portrait: bool):
        import imageio.v2 as imageio
        codec, pixfmt, params = self.MODES[mode]
        self.total = round(seconds * FPS)
        self.index = 0
        sub = "daily" if name.startswith("day") or name in ("xmas_name_tree", "solstice_2026") else "flowers"
        folder = Path(__file__).resolve().parent.parent / VIDEO_FOLDER / sub
        folder.mkdir(parents=True, exist_ok=True)
        suffix = ("" if mode == "social" else f"_{mode}") + ("_reel" if portrait else "")
        self.path = folder / f"{name}{suffix}.mp4"
        self.temp = self.path.with_suffix(".part.mp4")
        self.writer = imageio.get_writer(str(self.temp), fps=FPS, codec=codec, quality=None,
                                         pixelformat=pixfmt, macro_block_size=2, ffmpeg_params=params)

    def step(self, stage: Stage) -> bool:
        canvas = stage.draw(self.index / FPS)
        self.writer.append_data(pygame.surfarray.array3d(canvas).swapaxes(0, 1).copy())
        self.index += 1
        if self.index < self.total:
            return False
        self.writer.close()
        self.temp.replace(self.path)
        return True

    def cancel(self) -> None:
        self.writer.close()
        self.temp.unlink(missing_ok=True)


# ---------------------------------------------------------------- window loop
def _open_window(width: int, height: int, fullscreen: bool) -> pygame.Surface:
    if fullscreen:
        return pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
    fit = min(1.0, desk_w * 0.95 / width, desk_h * 0.88 / height)
    return pygame.display.set_mode((round(width * fit), round(height * fit)), pygame.RESIZABLE)


def _fit(window: pygame.Surface, width: int, height: int) -> tuple[int, int]:
    w, h = window.get_size()
    fit = min(w / width, h / height)
    return max(240, round(width * fit)), max(240, round(height * fit))


def _present(window: pygame.Surface, canvas: pygame.Surface, size, background) -> None:
    if canvas.get_size() != size:
        canvas = pygame.transform.smoothscale(canvas, size)
    w, h = window.get_size()
    window.fill(background)
    window.blit(canvas, ((w - size[0]) // 2, (h - size[1]) // 2))
    pygame.display.flip()


# ---------------------------------------------------------------- 9:16 reel with scrolling code
REEL_SIZE = (1080, 1920)
REEL_SECONDS = 25.0
CODE_SHARE = 0.30
CODE_FONT = 19
CODE_BG, CODE_BAR, CODE_CURSOR = (13, 13, 18), (24, 24, 32), (30, 30, 42)
CODE_COLORS = {"kw": (198, 120, 221), "str": (152, 195, 121), "com": (110, 118, 129),
               "num": (209, 154, 102), "def": (97, 175, 239), "txt": (210, 214, 222), "ln": (80, 86, 98)}
CODE_TOKENS = re.compile(r"(#.*$)|(\"[^\"]*\"|'[^']*')|(\b\d+\.?\d*\b)|([A-Za-z_]\w*)|(\s+|.)")


def _code_font(size: int) -> pygame.font.Font:
    return pygame.font.Font(pygame.font.match_font("consolas,jetbrainsmono,couriernew,monospace"), size)


class CodeReel:
    """9:16 reel: the scene on top, its own source code scrolling in an editor panel below."""

    def __init__(self, stage_cls: type[Stage], width: int, height: int, source: Path):
        self.size = (width, height)
        self.code_h = round(height * CODE_SHARE)
        self.art = stage_cls(width, height - self.code_h, True)
        self.canvas = pygame.Surface(self.size, 0, 32)
        k = width / REEL_SIZE[0]
        self.pad, self.header = round(26 * k), round(58 * k)
        lines = source.read_text(encoding="utf-8").splitlines()
        widest = "0" * (min(max(map(len, lines)), 110) + 7)
        size = max(8, round(CODE_FONT * k))
        while size > 8 and _code_font(size).size(widest)[0] > width - 2 * self.pad:
            size -= 1
        self.font = _code_font(size)
        self.line_h = round(self.font.get_linesize() * 1.15)
        self.lines = [self._render(line) for line in lines]
        self.numbers = [self.font.render(f"{i + 1:>4}", True, CODE_COLORS["ln"]) for i in range(len(lines))]
        self.gutter = self.font.size("0000  ")[0]
        self.title = _code_font(max(10, round(22 * k))).render(source.name, True, CODE_COLORS["txt"])
        fade_h = round(70 * k)
        self.fade = pygame.Surface((width, fade_h), pygame.SRCALPHA)
        for y in range(fade_h):
            self.fade.fill((*CODE_BG, round(255 * (y / fade_h) ** 1.5)), (0, y, width, 1))

    def _render(self, line: str) -> pygame.Surface:
        surf = pygame.Surface((max(1, self.font.size(line)[0]), self.line_h), pygame.SRCALPHA)
        x, last = 0, ""
        for m in CODE_TOKENS.finditer(line):
            com, text, num, word, _ = m.groups()
            kind = "com" if com else "str" if text else "num" if num else "txt"
            if word:
                kind = "kw" if keyword.iskeyword(word) else "def" if last in ("def", "class") else \
                       "num" if word.isupper() and len(word) > 1 else "txt"
                last = word
            glyph = self.font.render(m.group(0), True, CODE_COLORS[kind])
            surf.blit(glyph, (x, 0))
            x += glyph.get_width()
        return surf

    def draw(self, seconds: float) -> pygame.Surface:
        width, height = self.size
        canvas = self.canvas
        top = height - self.code_h
        canvas.fill(CODE_BG)
        canvas.blit(self.art.draw(seconds), (0, 0))
        body = top + self.header
        view_h = height - body
        travel = max(0, len(self.lines) * self.line_h - view_h)
        scroll = min(1.0, seconds / REEL_SECONDS) * travel
        first = int(scroll // self.line_h)
        y = body - scroll % self.line_h
        canvas.set_clip((0, body, width, view_h))
        canvas.fill(CODE_CURSOR, (0, body + view_h // 2, width, self.line_h))
        for i in range(first, min(len(self.lines), first + view_h // self.line_h + 2)):
            row = round(y + (i - first) * self.line_h)
            canvas.blit(self.numbers[i], (self.pad, row))
            canvas.blit(self.lines[i], (self.pad + self.gutter, row))
        canvas.set_clip(None)
        canvas.fill(CODE_BAR, (0, top, width, self.header))
        r = max(4, self.header // 8)
        for j, dot in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
            pygame.draw.circle(canvas, dot, (self.pad + r + j * 3 * r, top + self.header // 2), r)
        canvas.blit(self.title, self.title.get_rect(center=(width // 2, top + self.header // 2)))
        canvas.blit(self.fade, (0, top - self.fade.get_height()))
        return canvas


# ---------------------------------------------------------------- command line + window
def run(stage_cls: type[Stage], name: str, description: str) -> None:
    """Default: 9:16 Instagram reel (scene on top, code scrolling below, 25 s).
    --landscape gives a plain 16:9 scene without the code panel.

    Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
    """
    for stream in (sys.stdout, sys.stderr):     # consoles that can't show every script: don't crash
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--scale", type=float, default=4 / 3, help="canvas scale (default 4/3 = 2K 1440x2560)")
    parser.add_argument("--export", choices=tuple(Exporter.MODES), help="record the video and exit")
    parser.add_argument("--landscape", action="store_true", help="16:9 scene only, no code panel")
    args = parser.parse_args()
    if not 0.2 <= args.scale <= 4.0:
        parser.error("--scale must be between 0.2 and 4")
    reel = not args.landscape
    base = REEL_SIZE if reel else (1920, 1080)
    width, height = (2 * round(v * args.scale / 2) for v in base)
    source = Path(sys.modules[stage_cls.__module__].__file__).resolve()
    seconds = REEL_SECONDS if reel else stage_cls.INTRO_SECONDS + stage_cls.LOOP_SECONDS

    def make(w: int, h: int):
        return CodeReel(stage_cls, w, h, source) if reel else stage_cls(w, h, False)

    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    pygame.init()
    try:
        if args.export:
            pygame.display.set_mode((1, 1), pygame.HIDDEN)
            exporter = Exporter(args.export, name, seconds, reel)
            try:
                scene = make(width, height)
                while not exporter.step(scene):
                    print(f"\rframe {exporter.index}/{exporter.total}", end="", flush=True)
            except BaseException:
                exporter.cancel()
                raise
            print(f"\nSaved: {exporter.path}")
            return
        _interactive(make, name, width, height, reel, seconds, stage_cls.BACKGROUND)
    finally:
        pygame.quit()


def _interactive(make, name, width, height, reel, seconds_total, background) -> None:
    fullscreen = False
    window = _open_window(width, height, fullscreen)
    title = f"{name}.py"
    pygame.display.set_caption(title)
    scene = make(*_fit(window, width, height))
    export_scene = None
    exporter = None
    clock = pygame.time.Clock()
    seconds, paused = 0.0, False
    while True:
        for event in pygame.event.get():
            escape = event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            if event.type == pygame.QUIT or (escape and exporter is None):
                if exporter:
                    exporter.cancel()
                return
            if event.type != pygame.KEYDOWN:
                continue
            if escape:
                exporter.cancel()
                exporter = None
                pygame.display.set_caption(f"{title} - recording cancelled")
            elif exporter is None:
                if event.key in (pygame.K_F11, pygame.K_f):
                    fullscreen = not fullscreen
                    window = _open_window(width, height, fullscreen)
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    seconds = 0.0
                elif event.key == pygame.K_s:
                    try:
                        mode = "social" if event.mod & pygame.KMOD_SHIFT else "lossless"
                        exporter = Exporter(mode, name, seconds_total, reel)
                    except (ImportError, OSError, RuntimeError) as err:
                        print(f"Could not start recording: {err}")
        size = _fit(window, width, height)
        if exporter:
            export_scene = export_scene or make(width, height)
            done = exporter.step(export_scene)
            pygame.display.set_caption(f"{title} - recording {exporter.index}/{exporter.total}")
            if done:
                print(f"Saved: {exporter.path}")
                pygame.display.set_caption(f"{title} - saved {exporter.path.name}")
                exporter = None
            _present(window, export_scene.canvas, size, background)
            clock.tick()
            continue
        dt = min(clock.tick(FPS) / 1000.0, 0.1)
        if not paused:
            seconds += dt
            if reel and seconds > seconds_total:
                seconds = 0.0                                   # replay the reel like Instagram does
        if scene.size != size:
            scene = make(*size)
        _present(window, scene.draw(seconds), size, background)


# ======================================================================
# daily_common (shared helpers)
# ======================================================================

import math

import numpy as np
import pygame


TITLE_COLOR = (226, 222, 232)
LINE_COLOR = (255, 244, 232)
DAILY_HUD_COLOR, DAILY_HUD_DIM = (232, 226, 236), (150, 144, 160)


class Scene:
    """Canvas, timing, title, fading lines of text, HUD, glow and vignette."""

    INTRO_SECONDS = 4.0          # the build-up at the start
    LOOP_SECONDS = 21.0          # 4 + 21 = 25 s reel
    TITLE = ""
    DAY = 0
    TAG = ""                     # shown instead of "day NN" when set, e.g. "christmas eve"
    LINES: tuple[str, ...] = ()
    LINE_START = 3.0             # when the first line appears
    LINE_SECONDS = 5.5           # how long each line stays
    TEXT_Y = 0.86                # where the lines sit (fraction of height)
    BACKGROUND = (0, 0, 0)
    SHOW_CAPTION = False         # the title and the fading lines of text (the HUD stays)

    def __init__(self, width: int, height: int, portrait: bool = False):
        self.size = (width, height)
        self.portrait = portrait
        self.k = min(width, height) / 1080
        self.canvas = pygame.Surface(self.size, 0, 32)
        self.text = TextMaker()
        self.hud_font = pygame.font.Font(pygame.font.match_font("consolas,couriernew,monospace"),
                                         max(11, round(21 * self.k)))
        size = round((40 if portrait else 26) * self.k)
        self.title = self.text.latin(size, "segoeuil.ttf").render(self.TITLE, True, TITLE_COLOR).convert_alpha()
        line_font = self.text.latin(round((50 if portrait else 40) * self.k), "segoeuisl.ttf")
        self.lines = [line_font.render(s, True, LINE_COLOR).convert_alpha() for s in self.LINES]
        self._vignette = None

    def timing(self, seconds: float) -> tuple[float, float]:
        """phase: 0..TAU over the loop (negative during the intro); t: 0..1 over the intro."""
        phase = TAU * (seconds - self.INTRO_SECONDS) / self.LOOP_SECONDS
        t = min(1.0, seconds / self.INTRO_SECONDS) if self.INTRO_SECONDS > 0 else 1.0
        return phase, t

    def draw(self, seconds: float) -> pygame.Surface:
        raise NotImplementedError

    # ------------------------------------------------------------ overlays
    def draw_text(self, seconds: float, hud: list[str] | None = None) -> None:
        w, h = self.size
        if not self.SHOW_CAPTION:
            self.draw_hud(hud or [])
            return
        a = float(smoothstep(0.3, 1.6, seconds))
        self.title.set_alpha(int(255 * a))
        self.canvas.blit(self.title, self.title.get_rect(center=(w / 2, h * (0.085 if self.portrait else 0.06))))
        if self.lines:
            slot = (seconds - self.LINE_START) / self.LINE_SECONDS
            if slot >= 0:
                i = min(int(slot), len(self.lines) - 1)
                f = slot - i
                last = i == len(self.lines) - 1
                alpha = float(smoothstep(0.0, 0.15, f) * (1.0 if last else 1 - smoothstep(0.85, 1.0, f)))
                if alpha > 0.01:
                    line = self.lines[i]
                    line.set_alpha(int(255 * alpha))
                    lift = (1 - alpha) * 10 * self.k
                    self.canvas.blit(line, line.get_rect(center=(w / 2, h * self.TEXT_Y + lift)))
        self.draw_hud(hud or [])

    def draw_hud(self, lines: list[str]) -> None:
        font, margin = self.hud_font, round(40 * self.k)
        step = round(font.get_linesize() * 1.25)
        rows = [(USERNAME, DAILY_HUD_COLOR), (self.TAG or f"day {self.DAY:02d}", DAILY_HUD_DIM)] + [(s, DAILY_HUD_DIM) for s in lines]
        top = round(38 * self.k)
        for i, (s, color) in enumerate(rows):
            surf = font.render(s, True, color)
            self.canvas.blit(surf, (self.size[0] - margin - surf.get_width(), top + i * step + round(60 * self.k)))

    def draw_glow(self, strength: int = 100) -> None:
        w, h = self.size
        small = pygame.transform.smoothscale(self.canvas, (max(1, w // 6), max(1, h // 6)))
        small = pygame.transform.smoothscale(small, (max(1, w // 14), max(1, h // 14)))
        small.fill((strength, strength, strength), special_flags=pygame.BLEND_RGB_MULT)
        self.canvas.blit(pygame.transform.smoothscale(small, self.size), (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    def draw_vignette(self, strength: float = 0.55) -> None:
        if self._vignette is None:
            w, h = self.size
            y, x = np.mgrid[0:h // 4, 0:w // 4]
            d = np.hypot((x / (w / 4) - 0.5) * 1.6, (y / (h / 4) - 0.5) * 1.2)
            v = (1 - strength * smoothstep(0.35, 1.0, d)) * 255
            small = pygame.surfarray.make_surface(np.repeat(v.T[..., None], 3, 2).astype(np.uint8))
            self._vignette = pygame.transform.smoothscale(small, self.size)
        self.canvas.blit(self._vignette, (0, 0), special_flags=pygame.BLEND_RGB_MULT)


def to_surface(rgb: np.ndarray, size: tuple[int, int] | None = None) -> pygame.Surface:
    """(h, w, 3) float 0..255 image -> Surface, optionally smooth-scaled to size."""
    surf = pygame.surfarray.make_surface(np.clip(rgb, 0, 255).astype(np.uint8).swapaxes(0, 1))
    return pygame.transform.smoothscale(surf, size) if size and size != surf.get_size() else surf


# ======================================================================
# the scene
# ======================================================================
import math

import numpy as np
import pygame
import pygame.gfxdraw


SEED = 2
RES = 1 / 3                   # internal render scale, smooth-scaled up to the canvas
FOCAL = 1.05                 # focal length in canvas widths (about 51 degrees across)
HORIZON_Y = 0.45             # where the horizon sits on screen
EYE_HEIGHT = 3.0             # metres above the water
WAVE_COUNT = 12
WIND = math.radians(-18)     # main wave direction, swell rolls towards the camera
FOG_DISTANCE = 2600.0        # metres until the haze has eaten ~63 % of the sea
CLOUD_HEIGHT = 1400.0
SUN_RADIUS = math.radians(0.95)
SUN_AZIMUTH = math.radians(5)
SUN_ELEVATION = (math.radians(5.5), math.radians(0.6))   # over the 25 s reel


def lin(rgb):
    """sRGB 0..255 -> linear light, so the mixing happens like real light does."""
    return (np.asarray(rgb, np.float32) / 255) ** 2.2


ZENITH, HORIZON = lin((30, 42, 96)), lin((250, 128, 70))
BAND, HALO = lin((255, 84, 28)), lin((255, 170, 90))
SUN_LOW, SUN_HIGH = lin((255, 96, 36)), lin((255, 214, 150))
CLOUD_SHADOW, CLOUD_LIT = lin((70, 52, 88)), lin((255, 140, 90))
DEEP = lin((3, 14, 24))
TURQUOISE = lin((40, 190, 170))
FOAM = lin((236, 224, 220))


def ease(lo, hi, x):
    """smoothstep that stays in float32 (the shared one promotes to float64, twice as slow)."""
    x = np.clip((x - lo) * (1.0 / (hi - lo)), 0, 1)
    return x * x * (3 - 2 * x)


def aces(x):
    """Filmic tone curve: bright sun rolls off softly instead of clipping."""
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


class Ocean(Scene):
    TITLE = "the sea, in twelve sine waves"
    DAY = 2
    LINES = ("the tide doesn't hurry, neither should you",
             "every wave is the sea practising letting go",
             "the light leaves slowly, so you can watch it",
             "rest now. the water keeps the rhythm")
    BACKGROUND = (10, 8, 18)
    INTRO_SECONDS = 3.0
    LOOP_SECONDS = 22.0

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        rng = np.random.default_rng(SEED)
        self.iw, self.ih = round(width * RES), round(height * RES)
        self.focal = FOCAL * self.iw
        self.cx, self.cy = self.iw / 2, self.ih * HORIZON_Y
        # one ray per pixel in camera space (x right, y up, z forward), rotated each frame
        py, px = np.mgrid[0:self.ih, 0:self.iw].astype(np.float32) + 0.5
        rays = np.stack([(px - self.cx) / self.focal, (self.cy - py) / self.focal, np.ones_like(px)], -1)
        self.local = normalize(rays).astype(np.float32)
        self.waves = self._make_waves(rng)
        self.noise = self._make_noise(rng, 128)
        self.haze_x = np.linspace(-0.8, 0.8, 128).astype(np.float32)
        self.gulls = [dict(az=rng.uniform(-0.45, 0.1), el=rng.uniform(0.07, 0.2), speed=rng.uniform(0.006, 0.014),
                           span=rng.uniform(7, 13) * self.k, rate=rng.uniform(1.6, 2.4), phase=rng.uniform(0, TAU))
                      for _ in range(4)]

    # ------------------------------------------------------------ building blocks
    def _make_waves(self, rng):
        """Wavelengths from a 70 m swell down to 0.5 m ripples, each with deep-water speed."""
        waves = []
        for i, length in enumerate(np.geomspace(70.0, 0.5, WAVE_COUNT)):
            angle = WIND + rng.normal(0, 0.35 + 0.05 * i)        # short waves wander more
            k = TAU / length
            amp = 0.018 * length ** 0.8 * rng.uniform(0.8, 1.2)  # short waves relatively steeper
            omega = math.sqrt(9.81 * k)                           # dispersion: long waves travel faster
            waves.append((k * math.sin(angle), -k * math.cos(angle), k, omega, amp, rng.uniform(0, TAU)))
        return waves

    @staticmethod
    def _make_noise(rng, n):
        """Tileable fractal noise (white noise shaped by 1/f in Fourier space), values 0..1."""
        f = np.fft.fftfreq(n)
        k = np.hypot(f[:, None], f[None, :])
        k[0, 0] = 1.0
        spectrum = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / k ** 1.7
        spectrum[0, 0] = 0
        field = np.real(np.fft.ifft2(spectrum))
        field = (field - field.min()) / (field.max() - field.min())
        return field.astype(np.float32)

    def sample(self, u, v):
        """Bilinear lookup in the wrapping noise tile (its size is a power of two)."""
        n = self.noise.shape[0]
        u, v = u * n, v * n
        u0, v0 = np.floor(u), np.floor(v)
        fu, fv = u - u0, v - v0
        i, j = u0.astype(np.int32) & (n - 1), v0.astype(np.int32) & (n - 1)
        flat, i1, j1 = self.noise.ravel(), (i + 1) & (n - 1), ((j + 1) & (n - 1)) * n
        j = j * n
        a = flat[j + i] + (flat[j + i1] - flat[j + i]) * fu
        b = flat[j1 + i] + (flat[j1 + i1] - flat[j1 + i]) * fu
        return a + (b - a) * fv

    def pose(self, seconds):
        """The boat: slow heave, pitch and roll from a few out-of-step sines."""
        s = seconds
        heave = 0.22 * math.sin(0.9 * s) + 0.08 * math.sin(1.7 * s + 1.0)
        pitch = -0.035 + 0.010 * math.sin(0.9 * s + 0.8) + 0.004 * math.sin(2.1 * s)
        roll = 0.018 * math.sin(0.7 * s + 2.0) + 0.006 * math.sin(1.9 * s)
        yaw = 0.025 * math.sin(0.23 * s)
        cy, sy, cp, sp, cr, sr = (math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch),
                                  math.cos(roll), math.sin(roll))
        turn = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        tilt = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        lean = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
        return (0.0, EYE_HEIGHT + heave, 0.0), (turn @ tilt @ lean).astype(np.float32)

    def sun(self, seconds):
        """Sun direction and colour: it sinks over the reel and reddens near the horizon."""
        elev = SUN_ELEVATION[0] + (SUN_ELEVATION[1] - SUN_ELEVATION[0]) * float(smoothstep(0, 25, seconds))
        d = np.array([math.sin(SUN_AZIMUTH) * math.cos(elev), math.sin(elev),
                      math.cos(SUN_AZIMUTH) * math.cos(elev)], np.float32)
        warm = float(smoothstep(0.0, math.radians(6), elev))
        return d, SUN_LOW + (SUN_HIGH - SUN_LOW) * warm, elev

    # ------------------------------------------------------------ sky
    def sky(self, d, sun, sun_rgb, eye, disc=True, clouds=True):
        """Radiance seen along unit directions d (n, 3): gradient, sun glow, clouds, sun disc.
        Work is done on one number per ray where possible; colours are mixed in at the end."""
        y = np.clip(d[:, 1], 0, 1)
        mu = np.clip(d @ sun, -1, 1)
        toward = ((1 + mu) * 0.5) ** 5                                # 1 facing the sun, 0 behind
        up_mix = np.sqrt(ease(0, 0.55, y))
        bright = 0.35 + 0.8 * toward
        band = np.exp(y * -20) * (0.25 + 1.4 * toward)                # hot band along the horizon
        halo = 0.35 * np.exp((mu - 1) * 60) + 1.6 * np.exp((mu - 1) * 1500)
        col = (np.outer(bright * (1 - up_mix), HORIZON) + np.outer(bright * up_mix, ZENITH)
               + np.outer(band, BAND) + np.outer(halo, HALO))

        # clouds: thin stratus on a flat layer, drifting, lit from below by the low sun
        if clouds:
            up = np.flatnonzero(d[:, 1] > 0.004)
            du = d[up]
            t = CLOUD_HEIGHT / du[:, 1]
            x, z = eye[0] + du[:, 0] * t, eye[2] + du[:, 2] * t
            n = self.sample(x / 9000 + self.drift, z / 2600) * 0.7 + self.sample(x / 2500, z / 900 + self.drift) * 0.3
            dens = ease(0.50, 0.78, n) * np.exp(-t / 30000) * ease(0.004, 0.05, du[:, 1])
            m = mu[up]
            if disc:                                                  # the sun, where clouds let it through
                edge = ease(math.cos(SUN_RADIUS * 1.04), math.cos(SUN_RADIUS * 0.96), m) * (1 - 0.92 * dens)
                col[up] += np.outer(edge, sun_rgb * 14 + 2)
            cloudy = dens > 0
            up, dens, m = up[cloudy], dens[cloudy], m[cloudy]
            lit = ((1 + m) * 0.5) ** 3 * (1 - 0.45 * dens)
            lining = 6 * np.exp((m - 1) * 120) * (1 - dens)           # silver lining near the sun
            cloud = (np.outer(1 - lit, CLOUD_SHADOW) + np.outer(lit, CLOUD_LIT * (0.6 + 0.6 * sun_rgb / SUN_HIGH))
                     + np.outer(lining, sun_rgb))
            a = (0.92 * dens)[:, None]
            col[up] = col[up] * (1 - a) + cloud * a
        return col

    # ------------------------------------------------------------ sea
    def heights(self, x, z, seconds, foot, slopes=True, count=WAVE_COUNT):
        """Sum of sharp-crested waves e^(sin - 1). Waves smaller than the pixel footprint fade
        out, and their lost slope variance is returned so the shading can stay rough.
        Pixels arrive sorted by footprint, so each wave only touches the first n that see it."""
        h = np.zeros_like(x)
        hx, hz = np.zeros_like(x), np.zeros_like(x)
        lost = np.zeros_like(x)
        ks = np.array([w[2] for w in self.waves[:count]], np.float32) * 0.4
        ends = np.searchsorted(foot, 2.2 / ks)                    # beyond these, keep < 1 %
        sharps = np.searchsorted(foot, 0.08 / ks)                 # before these, keep > 99 %
        for (kx, kz, k, omega, amp, phase), n, sharp in zip(self.waves[:count], ends, sharps):
            if slopes:
                lost[n:] += 0.3 * (amp * k) ** 2                  # fully lost: all slope to roughness
            if n == 0:
                continue
            keep = np.ones(n, np.float32)
            keep[sharp:] = np.exp(-(foot[sharp:n] * (k * 0.4)) ** 2)
            theta = kx * x[:n] + kz * z[:n] + (phase - omega * seconds)
            e = np.exp(np.sin(theta) - 1)                        # 1 on the crest, e^-2 in the trough
            a = amp * keep * e
            h[:n] += a - amp * keep * 0.466                # minus its mean: sea level stays 0
            if slopes:
                c = a * np.cos(theta)
                hx[:n] += c * kx
                hz[:n] += c * kz
                lost[:n] += 0.3 * (amp * k) ** 2 * (1 - keep * keep)
        return h, hx, hz, lost

    def sea(self, d, eye, seconds, sun, sun_rgb):
        dy = -d[:, 1]
        t = eye[1] / dy                                              # hit the flat plane y = 0 ...
        foot = 0.9 * t / (self.focal * np.maximum(dy, 0.004))        # pixel length on the sea, in metres
        order = np.argsort(foot)                                     # near (sharp) pixels first
        d, dy, t, foot = d[order], dy[order], t[order], foot[order]
        h, _, _, _ = self.heights(eye[0] + d[:, 0] * t, eye[2] + d[:, 2] * t, seconds, foot, False, 7)
        t = np.maximum((eye[1] - h) / dy, 0.1)                       # ... then once more on the waves
        x, z = eye[0] + d[:, 0] * t, eye[2] + d[:, 2] * t
        h, hx, hz, lost = self.heights(x, z, seconds, foot)
        n = np.stack([-hx, np.ones_like(hx), -hz], 1)
        n /= np.sqrt(np.sum(n * n, 1, keepdims=True))

        v = -d
        nv = np.clip(np.sum(n * v, 1), 1e-3, 1)
        fres = (0.02 + 0.98 * (1 - nv) ** 5)[:, None]                # Schlick, water F0 = 0.02
        r = d + 2 * nv[:, None] * n
        r[:, 1] = np.abs(r[:, 1])                                    # rays bent into the sea look up
        reflection = self.sky(r, sun, sun_rgb, eye, disc=False)

        # the sun's glitter path: microfacet highlight, roughness grows with what pixels can't hold
        half = sun + v
        half /= np.sqrt(np.sum(half * half, 1, keepdims=True))
        nh = np.clip(np.sum(n * half, 1), 1e-3, 1)
        m2 = 0.006 + lost
        beck = np.exp(-(1 - nh * nh) / (nh * nh * m2)) / (math.pi * m2 * nh ** 4)
        lit = beck > 0.3                                             # glitter only where the sun is seen
        beck[lit] *= 0.4 + 3.0 * ease(0.62, 0.9, self.sample(x[lit] / 5 + 0.04 * seconds, z[lit] / 3 - 0.06 * seconds))
        spec = (beck * 0.04 / (4 * nv + 0.15))[:, None] * sun_rgb * 1.6

        # light through the water: turquoise in crests between us and the sun
        crest = np.clip(h / 0.45, 0, 1) ** 2
        facing = np.clip(np.sum(d[:, [0, 2]] * sun[[0, 2]], 1), 0, 1) ** 3
        steep = np.hypot(hx, hz)
        body = DEEP + TURQUOISE * (crest * facing * 0.35)[:, None] * sun_rgb

        # soft foam on the steepest crests, broken up by noise
        foam = ease(0.17, 0.32, steep) * crest
        some = foam > 0
        foam[some] *= ease(0.35, 0.75, self.sample(x[some] / 7, z[some] / 7 + 0.1 * seconds))
        lightfoam = FOAM * (0.18 + 0.5 * sun_rgb / SUN_HIGH)

        col = reflection * fres + body * (1 - fres) + spec
        col = col + (lightfoam - col) * (foam * 0.8)[:, None]

        # haze: far sea melts into the colour of the sky just above the horizon
        side = d[:, 0] / np.hypot(d[:, 0], d[:, 2])                  # sideways angle of each ray
        haze = np.stack([np.interp(side, self.haze_x, c) for c in self.horizon_sky(sun, sun_rgb, eye).T], 1)
        fog = (1 - np.exp(-t / FOG_DISTANCE))[:, None]
        out = np.empty_like(col)
        out[order] = col + (haze - col) * fog                       # back to screen order
        return out

    def horizon_sky(self, sun, sun_rgb, eye):
        """Sky colour just above the horizon, as a small table over the sideways angle."""
        x = self.haze_x
        flat = np.stack([x, np.full_like(x, 0.01), np.sqrt(1 - x * x)], 1).astype(np.float32)
        return self.sky(flat, sun, sun_rgb, eye, disc=False, clouds=False)

    # ------------------------------------------------------------ frame
    def render(self, seconds):
        eye, rot = self.pose(seconds)
        sun, sun_rgb, elev = self.sun(seconds)
        self.drift = seconds * 0.0016
        d = (self.local @ rot.T).reshape(-1, 3).astype(np.float32)
        water = d[:, 1] < -1e-4
        img = np.empty_like(d)
        img[~water] = self.sky(d[~water], sun, sun_rgb, eye)
        img[water] = self.sea(d[water], eye, seconds, sun, sun_rgb)
        exposure = 0.55 * (0.03 + 0.97 * float(smoothstep(0.0, 3.2, seconds)))
        rgb = aces(img * exposure) ** (1 / 2.2) * 255
        return rgb.reshape(self.ih, self.iw, 3), rot, elev

    def draw_gulls(self, seconds, rot):
        """Tiny silhouettes gliding along the horizon, wings flapping now and then."""
        for g in self.gulls:
            az = g["az"] + g["speed"] * seconds
            el = g["el"] + 0.01 * math.sin(0.5 * seconds + g["phase"])
            world = np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
            cam = rot.T @ world
            if cam[2] <= 0:
                continue
            x = (self.cx + self.focal * cam[0] / cam[2]) / RES
            y = (self.cy - self.focal * cam[1] / cam[2]) / RES
            beat = math.sin(TAU * g["rate"] * seconds + g["phase"])
            flap = beat if math.sin(0.6 * seconds + g["phase"]) > -0.2 else 0.25   # glide between bursts
            s = g["span"]
            tip, elbow = s * (0.12 + 0.45 * flap), s * (0.30 + 0.08 * flap)
            top = [(x - s, y - tip), (x - 0.42 * s, y - elbow), (x, y - 0.06 * s),
                   (x + 0.42 * s, y - elbow), (x + s, y - tip)]
            under = [(x + 0.42 * s, y - elbow + 0.16 * s), (x, y + 0.1 * s), (x - 0.42 * s, y - elbow + 0.16 * s)]
            wings = top + under
            pygame.gfxdraw.filled_polygon(self.canvas, wings, (38, 24, 34))
            pygame.gfxdraw.aapolygon(self.canvas, wings, (38, 24, 34))

    def draw(self, seconds):
        rgb, rot, elev = self.render(seconds)
        self.canvas.blit(to_surface(rgb, self.size), (0, 0))
        self.draw_gulls(seconds, rot)
        self.draw_glow(70)
        self.draw_vignette(0.45)
        self.draw_text(seconds, hud=[f"waves {WAVE_COUNT}   sun {math.degrees(elev):4.1f} deg",
                                     f"fresnel F0 0.02   rays {self.iw * self.ih:,}"])
        return self.canvas


if __name__ == "__main__":
    run(Ocean, "day02_ocean", "An open ocean at sunset, ray traced from a sum of sine waves")
